using System.Drawing;
using System.Drawing.Imaging;
using System.Text.Json;
using System.Threading.Channels;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAIUpscaler;

public sealed class OnnxDirectMlUpscaler : IDisposable
{
    private InferenceSession? _session;
    private string _inputName = "input";
    private string _outputName = "output";
    private DeviceEnumerator.DeviceInfo? _currentDevice;
    private ModelTensorSpec _modelSpec = new();
    private string? _loadedModelPath;
    private string _preferredBackend = "TensorRT";
    private int _nanRecoveryStage; // 0 = normal DML, 1 = DML no-metacommands, 2 = CPU fallback
    private int? _runtimeMaxTileCap;
    private bool _runtimeDisableBatching;
    private (int TileSize, int TilePad)? _lockedVideoTileConfig;
    private (int TileSize, int TilePad)? _lockedImageTileConfig;
    private List<PinnedRingSlot>? _cachedRingSlots;
    private (int BatchSize, int AlignedW, int AlignedH, int ModelScale, int RingDepth, bool UseFp16, string ModelName) _cachedRingKey;

    public bool IsLoaded => _session != null;
    public DeviceEnumerator.DeviceInfo? CurrentDevice => _currentDevice;
    public ModelTensorSpec CurrentSpec => _modelSpec;
    public bool IsMattingModel => _modelSpec.TaskKind == ModelTaskKind.AlphaMatting;
    public string ActiveBackendName { get; private set; } = "None";

    public ModelInfo? GetModelInfo()
    {
        if (_session == null)
            return null;

        var inputMeta = _session.InputMetadata.First();
        var outputMeta = _session.OutputMetadata.First();

        return new ModelInfo
        {
            InputName = inputMeta.Key,
            OutputName = outputMeta.Key,
            InputDimensions = inputMeta.Value.Dimensions.Select(d => (long)d).ToArray(),
            OutputDimensions = outputMeta.Value.Dimensions.Select(d => (long)d).ToArray(),
            InputCount = _session.InputMetadata.Count,
            OutputCount = _session.OutputMetadata.Count
        };
    }

    /// <summary>
    /// Loads the ONNX model on the selected backend (DirectML / OpenVINO / CPU) and device.
    /// </summary>
    public void LoadModel(DeviceEnumerator.DeviceInfo device, string modelPath, string preferredBackend = "TensorRT")
    {
        AppLogger.Section("Model Yükleme");
        DisposeSession();
        _currentDevice = device;
        _loadedModelPath = modelPath;
        _preferredBackend = preferredBackend;
        _nanRecoveryStage = 0;
        _runtimeMaxTileCap = null;
        _runtimeDisableBatching = false;
        _lockedVideoTileConfig = null;
        _lockedImageTileConfig = null;

        var sw = AppLogger.StartTimer("Model yükleme");

        if (string.Equals(preferredBackend, "CPU", StringComparison.OrdinalIgnoreCase) ||
            (device.DeviceType == DeviceEnumerator.DeviceType.CPU &&
             !string.Equals(preferredBackend, "OpenVINO", StringComparison.OrdinalIgnoreCase)))
        {
            LoadOnCpu(modelPath);
        }
        else if (string.Equals(preferredBackend, "TensorRT", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithTensorRt(device, modelPath);
        }
        else if (string.Equals(preferredBackend, "CUDA", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithCuda(device, modelPath);
        }
        else if (string.Equals(preferredBackend, "OpenVINO", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithOpenVino(device, modelPath);
        }
        else if (string.Equals(preferredBackend, "ROCm", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithRocm(device, modelPath);
        }
        else if (string.Equals(preferredBackend, "QNN", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithQnn(device, modelPath);
        }
        else if (device.DeviceType == DeviceEnumerator.DeviceType.NPU)
        {
            LoadOnNpu(device, modelPath);
        }
        else
        {
            LoadOnGpu(device, modelPath);
        }

        _modelSpec = ModelEngine.ResolveSpec(modelPath, _session);
        _inputName = _modelSpec.InputName;
        _outputName = _modelSpec.OutputName;
        AppLogger.StopTimer(sw, "Model yükleme");
        AppLogger.Info("Model giriş: '{0}', çıkış: '{1}', Aktif Arka Uç: {2}", _inputName, _outputName, ActiveBackendName);
    }

    /// <summary>
    /// When true (or when LAIU_TRT_REBUILD_CACHE=1 is set), deletes the target model's
    /// TensorRT engine cache before loading so a fresh engine is rebuilt.
    /// </summary>
    public static bool ForceRebuildTrtCache { get; set; }

    private static string SanitizeCacheToken(string raw)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var chars = raw.Select(c => invalid.Contains(c) || c == ' ' ? '_' : c).ToArray();
        return new string(chars);
    }

    private static string GetTrtCacheRoot() => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAIUpscaler",
        "trt_cache");

    private static (string TimingDir, string EngineDir) GetTrtCacheDirs(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        string ortVer = typeof(InferenceSession).Assembly.GetName().Version?.ToString() ?? "unknown";
        string gpuKey = SanitizeCacheToken($"{ortVer}_{device.Name}");
        string timingDir = Path.Combine(GetTrtCacheRoot(), gpuKey);

        var fi = new FileInfo(modelPath);
        long size = fi.Exists ? fi.Length : 0;
        long mtime = fi.Exists ? fi.LastWriteTimeUtc.Ticks : 0;
        string modelKey = SanitizeCacheToken($"{Path.GetFileNameWithoutExtension(modelPath)}_{size}_{mtime}");
        string engineDir = Path.Combine(timingDir, "models", modelKey);
        return (timingDir, engineDir);
    }

    public static void InvalidateTrtCacheForModel(DeviceEnumerator.DeviceInfo? device, string? modelPath)
    {
        if (device == null || string.IsNullOrEmpty(modelPath)) return;
        try
        {
            var (_, engineDir) = GetTrtCacheDirs(device, modelPath);
            if (Directory.Exists(engineDir))
            {
                Directory.Delete(engineDir, recursive: true);
                AppLogger.Info("TensorRT engine cache sıfırlandı: {0}", engineDir);
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("TensorRT model cache silinemedi: {0}", ex.Message);
        }
    }

    public static int ClearAllTrtCache()
    {
        int removed = 0;
        try
        {
            string root = GetTrtCacheRoot();
            if (!Directory.Exists(root)) return 0;
            foreach (var f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
            {
                try { File.Delete(f); removed++; } catch { }
            }
            foreach (var d in Directory.EnumerateDirectories(root, "*", SearchOption.AllDirectories).OrderByDescending(x => x.Length))
            {
                try { Directory.Delete(d, recursive: false); } catch { }
            }
            AppLogger.Info("Tüm TensorRT cache temizlendi ({0} dosya silindi).", removed);
        }
        catch (Exception ex)
        {
            AppLogger.Debug("TensorRT cache temizleme hatası: {0}", ex.Message);
        }
        return removed;
    }

    private static bool IsEnvFlagEnabled(string name)
    {
        string? val = Environment.GetEnvironmentVariable(name);
        return string.Equals(val, "1", StringComparison.OrdinalIgnoreCase)
            || string.Equals(val, "true", StringComparison.OrdinalIgnoreCase);
    }

    private void LoadWithTensorRt(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        try
        {
            bool disableCache = IsEnvFlagEnabled("LAIU_TRT_NO_CACHE");
            bool rebuildCache = ForceRebuildTrtCache || IsEnvFlagEnabled("LAIU_TRT_REBUILD_CACHE");
            var (timingDir, engineDir) = GetTrtCacheDirs(device, modelPath);

            if (!disableCache)
            {
                if (rebuildCache && Directory.Exists(engineDir))
                {
                    try
                    {
                        Directory.Delete(engineDir, recursive: true);
                        AppLogger.Info("TensorRT Cache Override: mevcut engine cache silindi, yeniden derlenecek.");
                    }
                    catch (Exception ex)
                    {
                        AppLogger.Warn("TensorRT engine cache silinemedi ({0}), devam ediliyor.", ex.Message);
                    }
                }
                Directory.CreateDirectory(timingDir);
                Directory.CreateDirectory(engineDir);
            }

            string cacheModeLabel = disableCache
                ? "Engine Cache KAPALI (LAIU_TRT_NO_CACHE)"
                : (rebuildCache ? "Engine Cache OVERRIDE / Yeniden Derleme" : "Engine Cache aktif");
            AppLogger.Info("TensorRT (NVIDIA GPU #0) ile model yükleniyor ({0}): {1}", cacheModeLabel, device.Name);

            var options = CreateSessionOptions(forDirectMl: false);
            using var trtOptions = new OrtTensorRTProviderOptions();
            var optsDict = new Dictionary<string, string>
            {
                ["device_id"] = "0"
            };
            if (!disableCache)
            {
                optsDict["trt_engine_cache_enable"] = "1";
                optsDict["trt_engine_cache_path"] = engineDir;
                optsDict["trt_timing_cache_enable"] = "1";
                optsDict["trt_timing_cache_path"] = timingDir;
            }
            trtOptions.UpdateOptions(optsDict);
            options.AppendExecutionProvider_Tensorrt(trtOptions);
            options.AppendExecutionProvider_CUDA(0);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = "TensorRT (NVIDIA GPU #0)";
            return;
        }
        catch (Exception ex)
        {
            AppLogger.Warn("TensorRT başarısız ({0}), CUDA fallback deneniyor...", ex.Message);
        }

        LoadWithCuda(device, modelPath);
    }

    private void LoadWithCuda(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        try
        {
            AppLogger.Info("CUDA (NVIDIA GPU #0) ile model yükleniyor: {0}", device.Name);
            var options = CreateSessionOptions(forDirectMl: false);
            options.AppendExecutionProvider_CUDA(0);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = "CUDA (NVIDIA GPU #0)";
            return;
        }
        catch (Exception ex)
        {
            AppLogger.Warn("CUDA başarısız ({0}), CPU fallback deneniyor...", ex.Message);
        }

        LoadOnCpu(modelPath);
    }

    private static bool RequiresOpenVinoFp32(string modelPath, DeviceEnumerator.DeviceInfo device)
    {
        if (device.DeviceType is DeviceEnumerator.DeviceType.NPU or DeviceEnumerator.DeviceType.CPU)
            return false;

        string fn = Path.GetFileName(modelPath).ToLowerInvariant();
        return fn.Contains("dat") || fn.Contains("hat") || fn.Contains("schat") ||
               fn.Contains("swinir") || fn.Contains("scunet");
    }

    private void LoadWithOpenVino(DeviceEnumerator.DeviceInfo device, string modelPath, bool forceFp32 = false)
    {
        string ovDevice = !string.IsNullOrEmpty(device.OvDeviceId) ? device.OvDeviceId : device.DeviceType switch
        {
            DeviceEnumerator.DeviceType.NPU => "NPU",
            DeviceEnumerator.DeviceType.CPU => "CPU",
            _ => "GPU"
        };

        bool useFp32 = forceFp32 || RequiresOpenVinoFp32(modelPath, device);

        try
        {
            AppLogger.Info("OpenVINO Plugin EP ({0}{1}) ile model yükleniyor: {2}",
                ovDevice, useFp32 ? " • FP32" : "", device.Name);
            var options = CreateSessionOptions(forDirectMl: false);
            if (OpenVinoEpManager.TryAppendOpenVinoProvider(options, device, out var resolvedLabel, out var ovErr, forceFp32: useFp32))
            {
                _session = new InferenceSession(modelPath, options);
                ActiveBackendName = resolvedLabel;
                return;
            }
            AppLogger.Warn("OpenVINO Plugin EP ({0}) eklenemedi: {1}", ovDevice, ovErr ?? "Bilinmeyen hata");
        }
        catch (Exception ex)
        {
            AppLogger.Warn("OpenVINO Plugin EP ({0}) oturum oluşturma başarısız ({1}), CPU fallback deneniyor...", ovDevice, ex.Message);
        }

        LoadOnCpu(modelPath);
    }

    private void LoadWithRocm(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        try
        {
            AppLogger.Info("ROCm (AMD GPU #0) ile model yükleniyor: {0}", device.Name);
            var options = CreateSessionOptions(forDirectMl: false);
            options.AppendExecutionProvider_ROCm(0);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = "ROCm (AMD GPU #0)";
            return;
        }
        catch (Exception ex)
        {
            AppLogger.Warn("ROCm başarısız ({0}), CPU fallback deneniyor...", ex.Message);
        }

        LoadOnCpu(modelPath);
    }

    private void LoadWithQnn(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        bool preferGpu = device.DeviceType is DeviceEnumerator.DeviceType.iGPU or DeviceEnumerator.DeviceType.dGPU;
        string[] backends = preferGpu ? new[] { "QnnGpu.dll", "QnnHtp.dll" } : new[] { "QnnHtp.dll", "QnnGpu.dll" };

        foreach (string backendDll in backends)
        {
            string tag = backendDll.Contains("Htp", StringComparison.OrdinalIgnoreCase) ? "Hexagon NPU" : "Adreno GPU";
            try
            {
                AppLogger.Info("Qualcomm QNN ({0} — {1}) ile model yükleniyor: {2}", tag, backendDll, device.Name);
                var options = CreateSessionOptions(forDirectMl: false);
                var qnnOpts = new Dictionary<string, string>
                {
                    ["backend_path"] = backendDll
                };
                if (backendDll.Contains("Htp", StringComparison.OrdinalIgnoreCase))
                {
                    qnnOpts["htp_performance_mode"] = "burst";
                }
                options.AppendExecutionProvider("QNN", qnnOpts);
                _session = new InferenceSession(modelPath, options);
                ActiveBackendName = $"QNN ({tag})";
                return;
            }
            catch (Exception ex)
            {
                AppLogger.Warn("Qualcomm QNN ({0}) başarısız: {1}", tag, ex.Message);
            }
        }

        LoadOnCpu(modelPath);
    }

    private void LoadOnCpu(string modelPath)
    {
        AppLogger.Info("Model CPU'da yükleniyor: {0}", _currentDevice?.Name ?? "CPU");
        var options = CreateSessionOptions();
        _session = new InferenceSession(modelPath, options);
        ActiveBackendName = "CPU";
        AppLogger.Info("✓ Model CPU'da yüklendi");
    }

    private void LoadOnNpu(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        AppLogger.Info("NPU model yükleme deneniyor: {0}", device.Name);

        try
        {
            var options = CreateSessionOptions(forDirectMl: false);
            if (OpenVinoEpManager.TryAppendOpenVinoProvider(options, device, out var resolvedLabel, out var ovErr))
            {
                _session = new InferenceSession(modelPath, options);
                ActiveBackendName = resolvedLabel;
                return;
            }
            AppLogger.Warn("OpenVINO Plugin EP NPU kullanılamadı: {0}", ovErr ?? "Bilinmeyen hata");
        }
        catch (Exception openvinoEx)
        {
            AppLogger.Warn("OpenVINO NPU başarısız: {0}", openvinoEx.Message);
        }

        LoadOnCpu(modelPath);
    }

    private void LoadOnGpu(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        AppLogger.Info("GPU yerel arka uç seçiliyor: {0} (Vendor: 0x{1:X4})", device.Name, device.VendorId);

        if (device.VendorId == 0x10DE)
        {
            LoadWithCuda(device, modelPath);
            return;
        }
        if (device.VendorId == 0x8086)
        {
            LoadWithOpenVino(device, modelPath);
            return;
        }
        if (device.VendorId == 0x1002)
        {
            LoadWithRocm(device, modelPath);
            return;
        }
        if (device.VendorId is 0x5143 or 0x4D4F ||
            device.Name.Contains("Qualcomm", StringComparison.OrdinalIgnoreCase) ||
            device.Name.Contains("Adreno", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithQnn(device, modelPath);
            return;
        }

        LoadOnCpu(modelPath);
    }

    private static SessionOptions CreateSessionOptions(bool forDirectMl = false)
    {
        // DirectML officially requires EnableMemoryPattern = false and ExecutionMode = ORT_SEQUENTIAL;
        // enabling memory pattern on DirectML causes internal arena re-planning and GPU stalls.
        return new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = !forDirectMl,
            EnableCpuMemArena = true
        };
    }

    private bool TryRecoverFromDirectMlFp16Nan()
    {
        if (string.IsNullOrEmpty(_loadedModelPath) || ActiveBackendName.Equals("CPU", StringComparison.OrdinalIgnoreCase))
            return false;

        ClearCachedRingSlots();
        bool isTensorRt = ActiveBackendName.StartsWith("TensorRT", StringComparison.OrdinalIgnoreCase);
        bool isOpenVino = ActiveBackendName.StartsWith("OpenVINO", StringComparison.OrdinalIgnoreCase);
        bool isDirectMl = ActiveBackendName.StartsWith("DirectML", StringComparison.OrdinalIgnoreCase);

        // Stage 1 (TensorRT): Silent black/NaN output -> retry immediately on native CUDA (NVIDIA GPU #0)
        if (isTensorRt && _nanRecoveryStage < 1 && _currentDevice != null)
        {
            _nanRecoveryStage = 1;
            InvalidateTrtCacheForModel(_currentDevice, _loadedModelPath);
            AppLogger.Warn("Siyah çıktı kurtarma (TensorRT -> CUDA): '{0}' modeli CUDA (NVIDIA GPU #0) üzerinde yeniden deneniyor...", _currentDevice.Name);
            DisposeSession();
            LoadWithCuda(_currentDevice, _loadedModelPath);
            if (_session != null && ActiveBackendName.StartsWith("CUDA", StringComparison.OrdinalIgnoreCase))
            {
                _modelSpec = ModelEngine.ResolveSpec(_loadedModelPath, _session);
                _inputName = _modelSpec.InputName;
                _outputName = _modelSpec.OutputName;
                return true;
            }
        }

        // Stage 1 (OpenVINO): Retry on the same Intel GPU with explicit FP32 precision
        if (isOpenVino && _nanRecoveryStage < 1 && _currentDevice != null &&
            !ActiveBackendName.Contains("FP32", StringComparison.OrdinalIgnoreCase))
        {
            _nanRecoveryStage = 1;
            AppLogger.Warn("FP16 NaN kurtarma (OpenVINO): '{0}' cihazında FP32 hassasiyetiyle yeniden deneniyor...", _currentDevice.Name);
            DisposeSession();
            LoadWithOpenVino(_currentDevice, _loadedModelPath, forceFp32: true);
            if (_session != null && ActiveBackendName.StartsWith("OpenVINO", StringComparison.OrdinalIgnoreCase))
            {
                _modelSpec = ModelEngine.ResolveSpec(_loadedModelPath, _session);
                _inputName = _modelSpec.InputName;
                _outputName = _modelSpec.OutputName;
                return true;
            }
        }

        // Stage 1 (DirectML only): Try disabling metacommands & basic graph optimization
        if (isDirectMl && _nanRecoveryStage == 0 && _currentDevice != null)
        {
            _nanRecoveryStage = 1;
            try
            {
                int adapterIndex = Math.Max(0, _currentDevice.DxgiIndex);
                AppLogger.Warn("FP16 NaN kurtarma (Aşama 1): DirectML metacommand'ları kapatılarak GPU'da yeniden deneniyor...");
                DisposeSession();
                var opts = CreateSessionOptions(forDirectMl: true);
                opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_BASIC;
                try { opts.AddSessionConfigEntry("ep.dml.disable_metacommands", "1"); } catch { }
                opts.AppendExecutionProvider_DML(adapterIndex);
                _session = new InferenceSession(_loadedModelPath, opts);
                _modelSpec = ModelEngine.ResolveSpec(_loadedModelPath, _session);
                ActiveBackendName = $"DirectML Safe-FP16 (GPU #{adapterIndex})";
                return true;
            }
            catch (Exception ex)
            {
                AppLogger.Warn("DirectML Safe-FP16 yeniden yükleme başarısız: {0}", ex.Message);
            }
        }

        // Stage 2: DirectML FP16 mathematically overflows on this model (e.g. 4xNomos8kSCHAT-L FP16) -> fall back to CPU so output is never black
        if (_nanRecoveryStage <= 1)
        {
            _nanRecoveryStage = 2;
            AppLogger.Warn("FP16 NaN kurtarma (Aşama 2): '{0}' modeli {1} üzerinde FP16 sayısal taşması (>65504 -> NaN) üretti; siyah çıktıyı önlemek için CPU'ya geçiliyor (GPU hızı için bu modelin FP32 .onnx sürümünü kullanın).", _modelSpec.ModelName, ActiveBackendName);
            DisposeSession();
            LoadOnCpu(_loadedModelPath);
            _modelSpec = ModelEngine.ResolveSpec(_loadedModelPath, _session);
            return true;
        }

        return false;
    }

    public void LoadModel(string modelPath, int gpuDeviceId = 0)
    {
        var devices = DeviceEnumerator.EnumerateDevices();
        var device = devices.FirstOrDefault(d => d.DxgiIndex == gpuDeviceId)
                   ?? DeviceEnumerator.SelectBestDevice(devices)!;
        LoadModel(device, modelPath, "TensorRT");
    }

    private string BuildTileCacheKey(bool isVideo)
    {
        string gpuName = (_currentDevice?.Name ?? "UnknownGPU").Trim();
        long vramGb = Math.Max(0, (_currentDevice?.DedicatedVideoMemoryMb ?? 0) / 1024);
        string model = _modelSpec.ModelName;
        string precision = _modelSpec.UseFloat16 ? "FP16" : "FP32";
        string backend = ActiveBackendName;
        string mode = isVideo ? "Video" : "Image";
        return $"{gpuName}|{vramGb}GB|{model}|{precision}|{backend}|{mode}";
    }

    private void ReloadSessionForVramReset()
    {
        if (_currentDevice == null || string.IsNullOrEmpty(_loadedModelPath))
            return;

        AppLogger.Info("VRAM arena sıfırlaması için ONNX oturumu yeniden açılıyor ({0})...", ActiveBackendName);
        DisposeSession();
        GC.Collect();
        GC.WaitForPendingFinalizers();

        if (string.Equals(_preferredBackend, "CPU", StringComparison.OrdinalIgnoreCase) ||
            _currentDevice.DeviceType == DeviceEnumerator.DeviceType.CPU)
        {
            LoadOnCpu(_loadedModelPath);
        }
        else if (string.Equals(_preferredBackend, "TensorRT", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithTensorRt(_currentDevice, _loadedModelPath);
        }
        else if (string.Equals(_preferredBackend, "CUDA", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithCuda(_currentDevice, _loadedModelPath);
        }
        else if (string.Equals(_preferredBackend, "OpenVINO", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithOpenVino(_currentDevice, _loadedModelPath);
        }
        else if (string.Equals(_preferredBackend, "ROCm", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithRocm(_currentDevice, _loadedModelPath);
        }
        else if (string.Equals(_preferredBackend, "QNN", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithQnn(_currentDevice, _loadedModelPath);
        }
        else if (_currentDevice.DeviceType == DeviceEnumerator.DeviceType.NPU)
        {
            LoadOnNpu(_currentDevice, _loadedModelPath);
        }
        else
        {
            LoadOnGpu(_currentDevice, _loadedModelPath);
        }
    }

    public (int TileSize, int TilePad) GetOptimalTileConfig(bool isVideo = false)
    {
        var cached = isVideo ? _lockedVideoTileConfig : _lockedImageTileConfig;
        if (cached.HasValue && !_runtimeMaxTileCap.HasValue)
            return cached.Value;

        if (!cached.HasValue && !_runtimeMaxTileCap.HasValue &&
            _currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU &&
            !_modelSpec.FixedWidth.HasValue)
        {
            string cacheKey = BuildTileCacheKey(isVideo);
            if (TileCalibrationCache.TryGet(cacheKey, out var persisted))
            {
                int align = Math.Max(1, _modelSpec.TileAlign);
                int alignedTile = Math.Max(align, (persisted.TileSize / align) * align);
                int clampedPad = Math.Clamp(persisted.TilePad, 8, Math.Max(8, alignedTile / 4));
                var restored = (alignedTile, clampedPad);
                if (isVideo) _lockedVideoTileConfig = restored;
                else _lockedImageTileConfig = restored;
                if (!isVideo)
                    AppLogger.Info("Kalibrasyon Önbelleği: Tile={0}x{0}, Pad={1} ({2})", restored.alignedTile, restored.clampedPad, _currentDevice.Name);
                return restored;
            }
        }

        long? availVramMb = null;
        if (!cached.HasValue && _currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU)
        {
            var vram = DeviceEnumerator.QueryDedicatedVramStatus(_currentDevice.DxgiIndex);
            if (vram.HasValue)
            {
                availVramMb = vram.Value.AvailableMb;
                if (!isVideo)
                {
                    AppLogger.Info(
                        "DXGI Canlı VRAM: Bütçe={0} MB, Kullanılan={1} MB, Boş={2} MB, Paylaşımlı(NonLocal)={3} MB",
                        vram.Value.BudgetMb,
                        vram.Value.CurrentUsageMb,
                        vram.Value.AvailableMb,
                        vram.Value.NonLocalUsageMb);
                }
            }
        }

        bool isTrt = ActiveBackendName.StartsWith("TensorRT", StringComparison.OrdinalIgnoreCase);
        var cfg = cached ?? ModelEngine.GetOptimalTileConfig(
            _currentDevice,
            _modelSpec,
            isVideo,
            AdvancedOptionsForm.TileProcessing,
            availVramMb,
            isTensorRt: isTrt);

        if (_runtimeMaxTileCap.HasValue && !_modelSpec.FixedWidth.HasValue && cfg.TileSize > _runtimeMaxTileCap.Value)
        {
            int align = Math.Max(1, _modelSpec.TileAlign);
            int capped = Math.Max(align, (_runtimeMaxTileCap.Value / align) * align);
            cfg = (capped, Math.Min(cfg.TilePad, Math.Max(8, capped / 8)));
        }

        if (isVideo) _lockedVideoTileConfig = cfg;
        else _lockedImageTileConfig = cfg;

        return cfg;
    }

    private (int TileSize, int TilePad) ResolveEffectiveTileConfig(int tileSize, int tilePad, bool isVideo)
    {
        var locked = GetOptimalTileConfig(isVideo);
        if (tileSize <= 0) tileSize = locked.TileSize;
        if (tilePad <= 0) tilePad = locked.TilePad;

        // Keep tile size fixed throughout the session: shrinking it after DirectML allocates its VRAM arena
        // causes new arena + shader compilation and Shared RAM overflow.
        if (_currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU &&
            !_modelSpec.FixedWidth.HasValue &&
            tileSize > locked.TileSize)
        {
            tileSize = locked.TileSize;
            tilePad = Math.Min(tilePad, locked.TilePad);
        }

        return (tileSize, tilePad);
    }

    public Bitmap UpscaleFrameWindowTiled(
        IReadOnlyList<Bitmap> frames,
        int scaleFactor = 2,
        int tileSize = 0,
        int tilePad = 0,
        CancellationToken cancellationToken = default)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");
        if (frames.Count == 0)
            throw new ArgumentException("En az bir kare gereklidir.", nameof(frames));
        if (frames.Count == 1)
            return UpscaleImageTiled(frames[0], scaleFactor, tileSize, tilePad, null, cancellationToken, isVideo: true);

        (tileSize, tilePad) = ResolveEffectiveTileConfig(tileSize, tilePad, isVideo: true);
        Bitmap center = frames[frames.Count / 2];
        return UpscaleRgbTiledCore(center, scaleFactor, tileSize, tilePad, null, cancellationToken, temporalFrames: frames);
    }

    public Bitmap InterpolateFramesTiled(
        Bitmap frame0,
        Bitmap frame1,
        float timestep = 0.5f,
        int tileSize = 0,
        int tilePad = 0,
        CancellationToken cancellationToken = default)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        (tileSize, tilePad) = ResolveEffectiveTileConfig(tileSize, tilePad, isVideo: true);
        return UpscaleRgbTiledCore(frame0, 1, tileSize, tilePad, null, cancellationToken, pairFrame: frame1, timestep: timestep);
    }

    public Bitmap UpscaleImageTiled(
        Bitmap source,
        int scaleFactor = 4,
        int tileSize = 0,
        int tilePad = 0,
        IProgress<(int currentTile, int totalTiles)>? progress = null,
        CancellationToken cancellationToken = default,
        bool isVideo = false)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        (tileSize, tilePad) = ResolveEffectiveTileConfig(tileSize, tilePad, isVideo);

        if (!isVideo)
            AppLogger.Info("Oto-Tile Zekası: Tile={0}x{0}, Pad={1} ({2})", tileSize, tilePad, _currentDevice?.Name ?? "GPU");

        if (IsMattingModel)
        {
            progress?.Report((0, 1));
            var (matte, mw, mh) = RunAlphaMattingTensorOnly(source, cancellationToken);
            Bitmap matted = ModelEngine.ApplyMattingWithForegroundEstimation(source, matte, mw, mh, AdvancedOptionsForm.AlphaCutoutMode, AdvancedOptionsForm.MattingBleedThresholdPercent);
            progress?.Report((1, 1));
            return matted;
        }

        if (isVideo)
            return UpscaleRgbTiledCore(source, scaleFactor, tileSize, tilePad, progress, cancellationToken, isVideo: true);

        bool hasAlpha = ModelEngine.TryPrepareAlphaSafe(
            source,
            out Bitmap workSource,
            out Bitmap? alphaMask,
            out bool useCutoutBinary,
            alphaCutoutMode: AdvancedOptionsForm.AlphaCutoutMode);
        try
        {
            if (!hasAlpha || alphaMask == null)
            {
                return UpscaleRgbTiledCore(workSource, scaleFactor, tileSize, tilePad, progress, cancellationToken);
            }

            if (!AdvancedOptionsForm.AiAlphaUpscale)
            {
                // Fast mode: RGB AI + Alpha HighQualityBicubic (edge-padded, zero black halo)
                using Bitmap upscaledRgbFast = UpscaleRgbTiledCore(workSource, scaleFactor, tileSize, tilePad, progress, cancellationToken);
                return ModelEngine.ComposeAlphaResult(
                    upscaledRgbFast,
                    alphaMask,
                    upscaledRgbFast.Width,
                    upscaledRgbFast.Height,
                    originalAlphaMask: alphaMask,
                    cutoutBinary: useCutoutBinary);
            }

            // Dual-pass AI Alpha:
            // 1st Pass: Upscale the edge-padded RGB image with the AI model
            var rgbProgress = progress != null
                ? new Progress<(int currentTile, int totalTiles)>(p => progress.Report((p.currentTile, p.totalTiles * 2)))
                : null;
            using Bitmap upscaledRgb = UpscaleRgbTiledCore(workSource, scaleFactor, tileSize, tilePad, rgbProgress, cancellationToken);

            // 2nd Pass: Upscale the extracted Alpha mask (as [A,A,A] RGB) with the same AI model
            var alphaProgress = progress != null
                ? new Progress<(int currentTile, int totalTiles)>(p => progress.Report((p.totalTiles + p.currentTile, p.totalTiles * 2)))
                : null;
            using Bitmap upscaledAlpha = UpscaleRgbTiledCore(alphaMask, scaleFactor, tileSize, tilePad, alphaProgress, cancellationToken);

            // 3rd Pass: Merge both AI outputs pixel by pixel into 32-bit RGBA
            return ModelEngine.ComposeAlphaResult(
                upscaledRgb,
                upscaledAlpha,
                upscaledRgb.Width,
                upscaledRgb.Height,
                originalAlphaMask: alphaMask,
                cutoutBinary: useCutoutBinary);
        }
        finally
        {
            alphaMask?.Dispose();
            if (hasAlpha && !ReferenceEquals(workSource, source))
                workSource.Dispose();
        }
    }


    /// <summary>
    /// Pre-loaded &amp; Alpha-Safe prepared image created on a CPU prefetch thread while GPU is busy on the previous image.
    /// </summary>
    public sealed class PreparedBatchImage : IDisposable
    {
        public Bitmap Source { get; }
        public Bitmap WorkRgb { get; }
        public Bitmap? AlphaMask { get; }
        public bool HasAlpha { get; }
        public bool SourceHasAlphaFormat { get; }
        public bool UseCutoutBinary { get; }
        private bool _disposed;

        public PreparedBatchImage(Bitmap source, Bitmap workRgb, Bitmap? alphaMask, bool hasAlpha, bool sourceHasAlphaFormat, bool useCutoutBinary)
        {
            Source = source;
            WorkRgb = workRgb;
            AlphaMask = alphaMask;
            HasAlpha = hasAlpha;
            SourceHasAlphaFormat = sourceHasAlphaFormat;
            UseCutoutBinary = useCutoutBinary;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            AlphaMask?.Dispose();
            if (!ReferenceEquals(WorkRgb, Source))
                WorkRgb.Dispose();
            Source.Dispose();
        }
    }

    /// <summary>
    /// Raw GPU upscale output whose final Alpha composition is deferred to the background CPU save thread
    /// so the GPU immediately starts the next image with zero inter-file gap.
    /// </summary>
    public sealed class RawUpscaledImage : IDisposable
    {
        private PreparedBatchImage? _ownedPrepared;
        private Bitmap? _upscaledRgb;
        private Bitmap? _upscaledAlpha;
        private float[]? _matte01;
        private int _matteW;
        private int _matteH;
        private bool _disposed;

        public RawUpscaledImage(PreparedBatchImage ownedPrepared, Bitmap upscaledRgb, Bitmap? upscaledAlpha)
        {
            _ownedPrepared = ownedPrepared;
            _upscaledRgb = upscaledRgb;
            _upscaledAlpha = upscaledAlpha;
        }

        public RawUpscaledImage(PreparedBatchImage ownedPrepared, float[] matte01, int matteW, int matteH)
        {
            _ownedPrepared = ownedPrepared;
            _matte01 = matte01;
            _matteW = matteW;
            _matteH = matteH;
        }

        public Bitmap ComposeFinalBitmap()
        {
            if (_ownedPrepared == null)
                throw new ObjectDisposedException(nameof(RawUpscaledImage));

            if (_matte01 != null)
            {
                return ModelEngine.ApplyMattingWithForegroundEstimation(
                    _ownedPrepared.Source,
                    _matte01,
                    _matteW,
                    _matteH,
                    AdvancedOptionsForm.AlphaCutoutMode,
                    AdvancedOptionsForm.MattingBleedThresholdPercent);
            }

            if (_upscaledRgb == null)
                throw new ObjectDisposedException(nameof(RawUpscaledImage));

            if (!_ownedPrepared.HasAlpha || _ownedPrepared.AlphaMask == null)
            {
                var result = _upscaledRgb;
                _upscaledRgb = null;
                return result;
            }

            Bitmap alphaSrc = _upscaledAlpha ?? _ownedPrepared.AlphaMask;
            return ModelEngine.ComposeAlphaResult(
                _upscaledRgb,
                alphaSrc,
                _upscaledRgb.Width,
                _upscaledRgb.Height,
                originalAlphaMask: _ownedPrepared.AlphaMask,
                cutoutBinary: _ownedPrepared.UseCutoutBinary);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _upscaledAlpha?.Dispose();
            _upscaledRgb?.Dispose();
            _ownedPrepared?.Dispose();
            _upscaledAlpha = null;
            _upscaledRgb = null;
            _ownedPrepared = null;
        }
    }

    /// <summary>
    /// Runs disk load + TryPrepareAlphaSafe color-bleeding entirely on the CPU prefetch thread.
    /// </summary>
    public static PreparedBatchImage PrepareImageForBatch(string filePath, bool skipAlphaSafe = false)
    {
        Bitmap src = ImageProcessor.LoadToBitmap(filePath);
        try
        {
            bool srcAlphaFmt = Image.IsAlphaPixelFormat(src.PixelFormat);
            if (skipAlphaSafe)
                return new PreparedBatchImage(src, src, null, false, srcAlphaFmt, false);

            bool hasAlpha = ModelEngine.TryPrepareAlphaSafe(
                src,
                out Bitmap workRgb,
                out Bitmap? alphaMask,
                out bool useCutoutBinary,
                alphaCutoutMode: AdvancedOptionsForm.AlphaCutoutMode);
            return new PreparedBatchImage(src, workRgb, alphaMask, hasAlpha, srcAlphaFmt, useCutoutBinary);
        }
        catch
        {
            src.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Executes ONLY the GPU upscale passes on an already-prepared batch image and defers final Alpha composition
    /// to the background save thread so the GPU never waits for CPU pre/post processing between files.
    /// </summary>
    public RawUpscaledImage UpscalePreparedImageDeferred(
        PreparedBatchImage prepared,
        int scaleFactor = 4,
        CancellationToken cancellationToken = default)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        if (IsMattingModel)
        {
            var (matte, mw, mh) = RunAlphaMattingTensorOnly(prepared.Source, cancellationToken);
            return new RawUpscaledImage(prepared, matte, mw, mh);
        }

        var (tileSize, tilePad) = ResolveEffectiveTileConfig(0, 0, isVideo: false);
        AppLogger.Info("Oto-Tile Zekası: Tile={0}x{0}, Pad={1} ({2})", tileSize, tilePad, _currentDevice?.Name ?? "GPU");

        Bitmap? upscaledRgb = null;
        Bitmap? upscaledAlpha = null;
        try
        {
            upscaledRgb = UpscaleRgbTiledCore(prepared.WorkRgb, scaleFactor, tileSize, tilePad, null, cancellationToken);
            if (prepared.HasAlpha && prepared.AlphaMask != null && AdvancedOptionsForm.AiAlphaUpscale)
            {
                upscaledAlpha = UpscaleRgbTiledCore(prepared.AlphaMask, scaleFactor, tileSize, tilePad, null, cancellationToken);
            }
            return new RawUpscaledImage(prepared, upscaledRgb, upscaledAlpha);
        }
        catch
        {
            upscaledAlpha?.Dispose();
            upscaledRgb?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs fixed-resolution Alpha Matting inference (e.g. BiRefNet-Matting [1,3,1024,1024] -> [1,1,1024,1024] logits)
    /// with neutral-gray alpha pre-compositing and ImageNet mean/std normalization, returning the [0..1] sigmoid matte.
    /// </summary>
    private (float[] Matte01, int MatteWidth, int MatteHeight) RunAlphaMattingTensorOnly(
        Bitmap source,
        CancellationToken cancellationToken)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        cancellationToken.ThrowIfCancellationRequested();

        int modelW = _modelSpec.FixedWidth ?? 1024;
        int modelH = _modelSpec.FixedHeight ?? 1024;

        // Resize source to model input size and composite transparent regions onto neutral gray (128,128,128).
        // Zero out near-invisible alpha debris (A < 24) first so unpremultiply neon specks don't bias BiRefNet.
        Bitmap cleanInput = source;
        bool disposeCleanInput = false;
        if (Image.IsAlphaPixelFormat(source.PixelFormat))
        {
            var copy = source.Clone(new Rectangle(0, 0, source.Width, source.Height), PixelFormat.Format32bppArgb);
            var cData = copy.LockBits(new Rectangle(0, 0, copy.Width, copy.Height), ImageLockMode.ReadWrite, PixelFormat.Format32bppArgb);
            try
            {
                unsafe
                {
                    byte* ptr = (byte*)cData.Scan0;
                    for (int y = 0; y < copy.Height; y++)
                    {
                        byte* row = ptr + y * cData.Stride;
                        for (int x = 0; x < copy.Width; x++)
                        {
                            if (row[x * 4 + 3] < 24)
                            {
                                row[x * 4] = 0;
                                row[x * 4 + 1] = 0;
                                row[x * 4 + 2] = 0;
                                row[x * 4 + 3] = 0;
                            }
                        }
                    }
                }
            }
            finally { copy.UnlockBits(cData); }
            cleanInput = copy;
            disposeCleanInput = true;
        }

        using var resized = new Bitmap(modelW, modelH, PixelFormat.Format32bppArgb);
        try
        {
            using (var g = Graphics.FromImage(resized))
            {
                g.Clear(Color.FromArgb(255, 128, 128, 128));
                HalloweenTheme.ConfigureHighQualityGraphics(g, highQualitySampling: true);
                using var wrapAttr = new ImageAttributes();
                wrapAttr.SetWrapMode(System.Drawing.Drawing2D.WrapMode.TileFlipXY);
                g.DrawImage(
                    cleanInput,
                    new Rectangle(0, 0, modelW, modelH),
                    0, 0, cleanInput.Width, cleanInput.Height,
                    GraphicsUnit.Pixel,
                    wrapAttr);
            }
        }
        finally
        {
            if (disposeCleanInput) cleanInput.Dispose();
        }

        const float meanR = 0.485f, meanG = 0.456f, meanB = 0.406f;
        const float stdR = 0.229f, stdG = 0.224f, stdB = 0.225f;
        int hw = modelW * modelH;

        NamedOnnxValue inputVal;
        if (_modelSpec.UseFloat16)
        {
            var tensor16 = new DenseTensor<Float16>(new[] { 1, 3, modelH, modelW });
            var buf = tensor16.Buffer.Span;
            BitmapData data = resized.LockBits(new Rectangle(0, 0, modelW, modelH), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            try
            {
                unsafe
                {
                    byte* ptr = (byte*)data.Scan0;
                    for (int y = 0; y < modelH; y++)
                    {
                        byte* row = ptr + y * data.Stride;
                        int yOff = y * modelW;
                        for (int x = 0; x < modelW; x++)
                        {
                            int idx = yOff + x;
                            float b = row[x * 4] / 255f;
                            float g = row[x * 4 + 1] / 255f;
                            float r = row[x * 4 + 2] / 255f;
                            buf[idx] = (Float16)((r - meanR) / stdR);
                            buf[hw + idx] = (Float16)((g - meanG) / stdG);
                            buf[2 * hw + idx] = (Float16)((b - meanB) / stdB);
                        }
                    }
                }
            }
            finally
            {
                resized.UnlockBits(data);
            }
            inputVal = NamedOnnxValue.CreateFromTensor(_modelSpec.InputName, tensor16);
        }
        else
        {
            var tensor32 = new DenseTensor<float>(new[] { 1, 3, modelH, modelW });
            var buf = tensor32.Buffer.Span;
            BitmapData data = resized.LockBits(new Rectangle(0, 0, modelW, modelH), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            try
            {
                unsafe
                {
                    byte* ptr = (byte*)data.Scan0;
                    for (int y = 0; y < modelH; y++)
                    {
                        byte* row = ptr + y * data.Stride;
                        int yOff = y * modelW;
                        for (int x = 0; x < modelW; x++)
                        {
                            int idx = yOff + x;
                            float b = row[x * 4] / 255f;
                            float g = row[x * 4 + 1] / 255f;
                            float r = row[x * 4 + 2] / 255f;
                            buf[idx] = (r - meanR) / stdR;
                            buf[hw + idx] = (g - meanG) / stdG;
                            buf[2 * hw + idx] = (b - meanB) / stdB;
                        }
                    }
                }
            }
            finally
            {
                resized.UnlockBits(data);
            }
            inputVal = NamedOnnxValue.CreateFromTensor(_modelSpec.InputName, tensor32);
        }

        cancellationToken.ThrowIfCancellationRequested();

        using var results = _session.Run(new[] { inputVal }, new[] { _modelSpec.OutputName });
        var outItem = results.First();
        float[] matte = new float[hw];

        if (outItem.Value is Tensor<Float16> out16)
        {
            int i = 0;
            foreach (var v in out16)
            {
                if (i >= hw) break;
                float logit = Math.Clamp((float)v, -30f, 30f);
                matte[i++] = 1f / (1f + MathF.Exp(-logit));
            }
        }
        else
        {
            var out32 = outItem.AsTensor<float>();
            if (out32 is DenseTensor<float> dense)
            {
                var span = dense.Buffer.Span;
                int len = Math.Min(hw, span.Length);
                for (int i = 0; i < len; i++)
                {
                    float logit = Math.Clamp(span[i], -30f, 30f);
                    matte[i] = 1f / (1f + MathF.Exp(-logit));
                }
            }
            else
            {
                int i = 0;
                foreach (var v in out32)
                {
                    if (i >= hw) break;
                    float logit = Math.Clamp(v, -30f, 30f);
                    matte[i++] = 1f / (1f + MathF.Exp(-logit));
                }
            }
        }

        return (matte, modelW, modelH);
    }

    /// <summary>
    /// Zero-Bitmap raw memory video pipeline: RGBA32 byte[] -> ONNX FP32/FP16 -> 16-bit RGBA64LE ushort[] (true 10-bit).
    /// </summary>
    public void UpscaleRgba32ToRgba64Tiled(
        byte[] rgba32In,
        int width,
        int height,
        int scaleFactor,
        ushort[] rgba64Out,
        int tileSize = 0,
        int tilePad = 0,
        CancellationToken cancellationToken = default)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        (tileSize, tilePad) = ResolveEffectiveTileConfig(tileSize, tilePad, isVideo: true);
        int modelScale = Math.Max(1, _modelSpec.ScaleFactor);
        int rawW = width * modelScale;
        int rawH = height * modelScale;
        int targetW = width * scaleFactor;
        int targetH = height * scaleFactor;
        bool needResize = rawW != targetW || rawH != targetH;

        ushort[] workBuf = needResize
            ? System.Buffers.ArrayPool<ushort>.Shared.Rent(rawW * rawH * 4)
            : rgba64Out;

        try
        {
            bool ringOk64 = TryRunPinnedRingPipeline(
                rgba32In, width, height, tileSize, tilePad, modelScale, cancellationToken,
                commitPinnedTile: (job, slot, batchIndex) =>
                {
                    ModelEngine.WriteRawBufferToRgba64(
                        slot.OutputFp32, slot.OutputFp16, slot.OutW, slot.OutH, slot.OutC,
                        _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale,
                        batchIndex);
                },
                progress: null,
                isVideo: true,
                out _);

            if (!ringOk64)
            {
                UpscaleRawTiledCore(
                    rgba32In, width, height, tileSize, tilePad, cancellationToken,
                    commitTile: (job, results, batchIndex) =>
                    {
                        var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                        ModelEngine.WriteTensorToRgba64(
                            outputValue, _modelSpec, workBuf, rawW, rawH,
                            (job.InputStartX - job.PadStartX) * modelScale,
                            (job.InputStartY - job.PadStartY) * modelScale,
                            job.InputStartX * modelScale,
                            job.InputStartY * modelScale,
                            (job.InputEndX - job.InputStartX) * modelScale,
                            (job.InputEndY - job.InputStartY) * modelScale,
                            batchIndex);
                    });
            }

            if (needResize)
                ModelEngine.ResizeRgba64Bilinear(workBuf, rawW, rawH, rgba64Out, targetW, targetH);
        }
        finally
        {
            if (needResize)
                System.Buffers.ArrayPool<ushort>.Shared.Return(workBuf);
        }
    }

    /// <summary>
    /// Zero-Bitmap raw memory video pipeline: RGBA32 byte[] -> ONNX FP32/FP16 -> 8-bit RGBA32 byte[].
    /// </summary>
    public void UpscaleRgba32ToRgba32Tiled(
        byte[] rgba32In,
        int width,
        int height,
        int scaleFactor,
        byte[] rgba32Out,
        int tileSize = 0,
        int tilePad = 0,
        CancellationToken cancellationToken = default)
    {
        if (_session == null)
            throw new InvalidOperationException("ONNX modeli henüz yüklenmedi.");

        (tileSize, tilePad) = ResolveEffectiveTileConfig(tileSize, tilePad, isVideo: true);
        int modelScale = Math.Max(1, _modelSpec.ScaleFactor);
        int rawW = width * modelScale;
        int rawH = height * modelScale;
        int targetW = width * scaleFactor;
        int targetH = height * scaleFactor;
        bool needResize = rawW != targetW || rawH != targetH;

        byte[] workBuf = needResize
            ? System.Buffers.ArrayPool<byte>.Shared.Rent(rawW * rawH * 4)
            : rgba32Out;

        try
        {
            bool ringOk32 = TryRunPinnedRingPipeline(
                rgba32In, width, height, tileSize, tilePad, modelScale, cancellationToken,
                commitPinnedTile: (job, slot, batchIndex) =>
                {
                    ModelEngine.WriteRawBufferToRgba32(
                        slot.OutputFp32, slot.OutputFp16, slot.OutW, slot.OutH, slot.OutC,
                        _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale,
                        batchIndex);
                },
                progress: null,
                isVideo: true,
                out _);

            if (!ringOk32)
            {
                UpscaleRawTiledCore(
                    rgba32In, width, height, tileSize, tilePad, cancellationToken,
                    commitTile: (job, results, batchIndex) =>
                    {
                        var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                        ModelEngine.WriteTensorToRgba32(
                            outputValue, _modelSpec, workBuf, rawW, rawH,
                            (job.InputStartX - job.PadStartX) * modelScale,
                            (job.InputStartY - job.PadStartY) * modelScale,
                            job.InputStartX * modelScale,
                            job.InputStartY * modelScale,
                            (job.InputEndX - job.InputStartX) * modelScale,
                            (job.InputEndY - job.InputStartY) * modelScale,
                            batchIndex);
                    });
            }

            if (needResize)
                ModelEngine.ResizeRgba32Bilinear(workBuf, rawW, rawH, rgba32Out, targetW, targetH);
        }
        finally
        {
            if (needResize)
                System.Buffers.ArrayPool<byte>.Shared.Return(workBuf);
        }
    }

    private sealed class BatchTileJob
    {
        public TileJob[] Tiles { get; }
        public int ValidCount { get; }
        public List<NamedOnnxValue> Inputs { get; }
        private float[]? _rentedFp32;
        private Float16[]? _rentedFp16;

        public BatchTileJob(TileJob[] tiles, int validCount, List<NamedOnnxValue> inputs, float[]? rentedFp32, Float16[]? rentedFp16)
        {
            Tiles = tiles;
            ValidCount = validCount;
            Inputs = inputs;
            _rentedFp32 = rentedFp32;
            _rentedFp16 = rentedFp16;
        }

        public void ReturnPooledInputs()
        {
            var f32 = Interlocked.Exchange(ref _rentedFp32, null);
            if (f32 != null) System.Buffers.ArrayPool<float>.Shared.Return(f32);

            var f16 = Interlocked.Exchange(ref _rentedFp16, null);
            if (f16 != null) System.Buffers.ArrayPool<Float16>.Shared.Return(f16);
        }
    }


    /// <summary>
    /// Pre-allocated OS-pinned ring-buffer slot bound directly to an OrtIoBinding.
    /// Eliminates per-tile ArrayPool/DenseTensor/OrtValue allocations and staging copies
    /// so CPU producer, GPU runner, and CPU stitcher operate completely decoupled.
    /// </summary>
    private sealed class PinnedRingSlot : IDisposable
    {
        public float[]? InputFp32 { get; }
        public Float16[]? InputFp16 { get; }
        public float[]? OutputFp32 { get; }
        public Float16[]? OutputFp16 { get; }
        public OrtValue InputOrtValue { get; }
        public OrtValue OutputOrtValue { get; }
        public OrtIoBinding IoBinding { get; }
        public TileJob[] Tiles { get; }
        public int ValidCount { get; set; }
        public int BatchIndex { get; set; }
        public int OutW { get; }
        public int OutH { get; }
        public int OutC { get; }
        public int OutputElems { get; }

        public PinnedRingSlot(
            InferenceSession session,
            ModelTensorSpec spec,
            int batchSize,
            int alignedW,
            int alignedH,
            int modelScale)
        {
            int inC = Math.Max(1, spec.InputChannels);
            OutC = Math.Max(1, spec.OutputChannels);
            OutW = alignedW * modelScale;
            OutH = alignedH * modelScale;

            long[] inShape = spec.ChannelLast
                ? new long[] { batchSize, alignedH, alignedW, inC }
                : new long[] { batchSize, inC, alignedH, alignedW };
            long[] outShape = spec.ChannelLast
                ? new long[] { batchSize, OutH, OutW, OutC }
                : new long[] { batchSize, OutC, OutH, OutW };

            int inElems = batchSize * inC * alignedW * alignedH;
            OutputElems = batchSize * OutC * OutW * OutH;
            Tiles = new TileJob[batchSize];

            if (spec.UseFloat16)
            {
                InputFp16 = GC.AllocateArray<Float16>(inElems, pinned: true);
                OutputFp16 = GC.AllocateArray<Float16>(OutputElems, pinned: true);
                InputOrtValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, InputFp16.AsMemory(0, inElems), inShape);
                OutputOrtValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, OutputFp16.AsMemory(0, OutputElems), outShape);
            }
            else
            {
                InputFp32 = GC.AllocateArray<float>(inElems, pinned: true);
                OutputFp32 = GC.AllocateArray<float>(OutputElems, pinned: true);
                InputOrtValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, InputFp32.AsMemory(0, inElems), inShape);
                OutputOrtValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, OutputFp32.AsMemory(0, OutputElems), outShape);
            }

            IoBinding = session.CreateIoBinding();
            IoBinding.BindInput(spec.InputName, InputOrtValue);
            IoBinding.BindOutput(spec.OutputName, OutputOrtValue);
        }

        public void Dispose()
        {
            IoBinding.Dispose();
            InputOrtValue.Dispose();
            OutputOrtValue.Dispose();
        }
    }

    /// <summary>
    /// Decoupled 3-stage Triple-Buffered Ring Pipeline (CPU Producer -> GPU OrtIoBinding Runner -> CPU DMA Consumer).
    /// Returns true if completed cleanly; returns false if the model's output shape doesn't match the static binding
    /// (caller transparently falls back to dynamic UpscaleRawTiledCore).
    /// </summary>
    private bool TryRunPinnedRingPipeline(
        byte[] rgba32In,
        int width,
        int height,
        int tileSize,
        int tilePad,
        int modelScale,
        CancellationToken cancellationToken,
        Action<TileJob, PinnedRingSlot, int> commitPinnedTile,
        IProgress<(int currentTile, int totalTiles)>? progress,
        bool isVideo,
        out bool detectedNan,
        int retryDepth = 0)
    {
        detectedNan = false;
        CpuTopologyScheduler.AllowAllCoresForCurrentThread();
        bool isDgpu = _currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU;
        int dxgiIndex = _currentDevice?.DxgiIndex ?? -1;
        int align = Math.Max(1, _modelSpec.TileAlign);
        int minSafeTile = Math.Max(align, 64);

        if (retryDepth == 0 && isDgpu && !_modelSpec.FixedWidth.HasValue)
        {
            var locked = isVideo ? _lockedVideoTileConfig : _lockedImageTileConfig;
            if (locked.HasValue)
                (tileSize, tilePad) = locked.Value;
        }

        if (_modelSpec.FixedWidth.HasValue && tileSize + 2 * tilePad > _modelSpec.FixedWidth.Value)
        {
            tilePad = Math.Min(tilePad, Math.Max(0, (_modelSpec.FixedWidth.Value - 16) / 4));
            tileSize = Math.Max(16, _modelSpec.FixedWidth.Value - 2 * tilePad);
        }

        int tilesX = (int)Math.Ceiling((double)width / tileSize);
        int tilesY = (int)Math.Ceiling((double)height / tileSize);
        int totalTiles = tilesX * tilesY;
        if (totalTiles <= 0)
            return true;

        int uniformSpanX = Math.Min(width, tileSize + 2 * tilePad);
        int uniformSpanY = Math.Min(height, tileSize + 2 * tilePad);
        int uniformAlignedW = _modelSpec.FixedWidth ?? (((uniformSpanX + align - 1) / align) * align);
        int uniformAlignedH = _modelSpec.FixedHeight ?? (((uniformSpanY + align - 1) / align) * align);

        string mLower = _modelSpec.ModelName.ToLowerInvariant();
        bool isUltraHeavy = mLower.Contains("schat") || mLower.Contains("hat") || mLower.Contains("swinir-l");
        bool isHeavy = !isUltraHeavy && (mLower.Contains("dat") || mLower.Contains("swinir") || mLower.Contains("scunet") || mLower.Contains("classicalsr"));
        if (!_modelSpec.FixedWidth.HasValue && (tilesX > 1 || tilesY > 1) &&
            (isUltraHeavy || mLower.Contains("dat") || mLower.Contains("swinir")))
        {
            int sq = Math.Max(uniformAlignedW, uniformAlignedH);
            uniformAlignedW = sq;
            uniformAlignedH = sq;
        }

        using var vramSampler = isDgpu ? new DeviceEnumerator.DxgiVramSampler(dxgiIndex) : null;
        DeviceEnumerator.DedicatedVramStatus? baselineVram = vramSampler?.Sample();

        int batchSize = 1;
        if (isDgpu && _modelSpec.SupportsDynamicBatch && !_runtimeDisableBatching && totalTiles >= 2)
        {
            long availMb = baselineVram?.AvailableMb ?? (_currentDevice?.DedicatedVideoMemoryMb ?? 0);
            if (isUltraHeavy) batchSize = 1;
            else if (isHeavy) batchSize = (uniformAlignedW <= 384 && availMb >= 5000) ? 2 : 1;
            else batchSize = availMb >= 7000 ? 4 : (availMb >= 3500 ? 2 : 1);
            batchSize = Math.Clamp(batchSize, 1, totalTiles);
        }

        int totalBatches = Math.Max(1, (totalTiles + batchSize - 1) / batchSize);
        int ringDepth = Math.Min(3, totalBatches);

        TileJob BuildMeta(int index)
        {
            int ty = index / tilesX;
            int tx = index % tilesX;
            int inputStartX = tx * tileSize;
            int inputStartY = ty * tileSize;
            int inputEndX = Math.Min(inputStartX + tileSize, width);
            int inputEndY = Math.Min(inputStartY + tileSize, height);
            int padStartX = Math.Max(inputStartX - tilePad, 0);
            int padStartY = Math.Max(inputStartY - tilePad, 0);
            int padEndX = Math.Min(inputEndX + tilePad, width);
            int padEndY = Math.Min(inputEndY + tilePad, height);
            int cropW = padEndX - padStartX;
            int cropH = padEndY - padStartY;
            return new TileJob(
                inputStartX, inputStartY, inputEndX, inputEndY,
                padStartX, padStartY, cropW, cropH, uniformAlignedW, uniformAlignedH,
                inputs: null!);
        }

        var ringKey = (batchSize, uniformAlignedW, uniformAlignedH, modelScale, ringDepth, _modelSpec.UseFloat16, _modelSpec.ModelName);
        List<PinnedRingSlot> slots;
        if (_cachedRingSlots != null && _cachedRingKey == ringKey)
        {
            slots = _cachedRingSlots;
        }
        else
        {
            ClearCachedRingSlots();
            slots = new List<PinnedRingSlot>(ringDepth);
            try
            {
                for (int s = 0; s < ringDepth; s++)
                    slots.Add(new PinnedRingSlot(_session!, _modelSpec, batchSize, uniformAlignedW, uniformAlignedH, modelScale));
                _cachedRingSlots = slots;
                _cachedRingKey = ringKey;
            }
            catch (Exception ex)
            {
                foreach (var s in slots) s.Dispose();
                AppLogger.Debug("Pinned OrtIoBinding başlatılamadı, standart boru hattına geçiliyor: {0}", ex.Message);
                return false;
            }
        }

        var freeSlots = Channel.CreateBounded<PinnedRingSlot>(ringDepth);
        var readyForGpu = Channel.CreateBounded<PinnedRingSlot>(ringDepth);
        var readyForCommit = Channel.CreateBounded<PinnedRingSlot>(ringDepth);
        foreach (var s in slots)
            freeSlots.Writer.TryWrite(s);

        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var pipeCt = linkedCts.Token;

        bool vramPressure = false;
        bool batchUnsupported = false;
        bool bindingIncompatible = false;
        bool nanFlag = false;
        int completedTiles = 0;

        // Stage 1: Decoupled CPU Producer (fills pinned DMA input slots ahead of GPU)
        Task producerTask = Task.Run(async () =>
        {
            var crops = new (int PadStartX, int PadStartY, int CropW, int CropH)[batchSize];
            try
            {
                for (int bi = 0; bi < totalBatches; bi++)
                {
                    var slot = await freeSlots.Reader.ReadAsync(pipeCt).ConfigureAwait(false);
                    int startTile = bi * batchSize;
                    int validCount = Math.Min(batchSize, totalTiles - startTile);
                    slot.ValidCount = validCount;
                    slot.BatchIndex = bi;
                    for (int b = 0; b < batchSize; b++)
                    {
                        int tIdx = startTile + Math.Min(b, validCount - 1);
                        var m = BuildMeta(tIdx);
                        slot.Tiles[b] = m;
                        crops[b] = (m.PadStartX, m.PadStartY, m.CropW, m.CropH);
                    }

                    ModelEngine.FillBatchedInputBufferFromRgba32(
                        rgba32In, width, height, crops, uniformAlignedW, uniformAlignedH,
                        _modelSpec, slot.InputFp32, slot.InputFp16);

                    await readyForGpu.Writer.WriteAsync(slot, pipeCt).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException) { }
            finally
            {
                readyForGpu.Writer.TryComplete();
            }
        });

        // Stage 3: Decoupled CPU Consumer (reads pinned DMA outputs & stitches asynchronously while GPU runs next tile)
        Task consumerTask = Task.Run(async () =>
        {
            bool nanChecked = false;
            try
            {
                await foreach (var slot in readyForCommit.Reader.ReadAllAsync(pipeCt).ConfigureAwait(false))
                {
                    if (!nanChecked)
                    {
                        nanChecked = true;
                        bool isBad = ModelEngine.CheckRawBufferNan(
                            slot.OutputFp32, slot.OutputFp16, slot.OutputElems,
                            out float oMin, out float oMax, out int oNan, out int oBlack);
                        AppLogger.Info("İlk tile tanılama [{0}]: min={1:F4}, max={2:F4}, nan={3}, siyah={4}",
                            ActiveBackendName, oMin, oMax, oNan, oBlack);
                        if (isBad)
                        {
                            if (oNan == 0 && MathF.Abs(oMin) < 1e-7f && MathF.Abs(oMax) < 1e-7f)
                            {
                                // Untouched all-zero pinned CPU output buffer: likely OrtIoBinding CPU copy incompatibility -> fall back to standard _session.Run
                                bindingIncompatible = true;
                                AppLogger.Warn("UYARI: OrtIoBinding sabit tamponu sıfır döndü ({0}); standart _session.Run boru hattına geçiliyor...", ActiveBackendName);
                                linkedCts.Cancel();
                                return;
                            }
                            nanFlag = true;
                            AppLogger.Warn("UYARI: '{0}' modeli {1} üzerinde NaN veya siyah çıktı üretti (min={2:F4}, max={3:F4}, nan={4}). İşlem anında durdurulup otomatik kurtarma başlatılıyor...",
                                _modelSpec.ModelName, ActiveBackendName, oMin, oMax, oNan);
                            linkedCts.Cancel();
                            return;
                        }
                    }

                    for (int b = 0; b < slot.ValidCount; b++)
                        commitPinnedTile(slot.Tiles[b], slot, b);

                    int done = Interlocked.Add(ref completedTiles, slot.ValidCount);
                    progress?.Report((Math.Min(done, totalTiles), totalTiles));

                    // Return slot immediately to producer so GPU never starves
                    await freeSlots.Writer.WriteAsync(slot, pipeCt).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException) { }
        });

        // Stage 2: Dedicated GPU Runner (fires bound OrtIoBinding back-to-back with zero per-tile allocation)
        try
        {
            using var runOptions = new RunOptions();
            while (readyForGpu.Reader.WaitToReadAsync(pipeCt).AsTask().GetAwaiter().GetResult())
            {
                while (readyForGpu.Reader.TryRead(out var slot))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    try
                    {
                        // CRITICAL: BindInput queues the H2D copy for CPU-backed OrtValue.
                        // Without re-binding after FillBatchedInputBufferFromRgba32, CUDA/TensorRT
                        // keeps running on the stale initial all-zero device copy!
                        slot.IoBinding.BindInput(_modelSpec.InputName, slot.InputOrtValue);
                        slot.IoBinding.SynchronizeBoundInputs();
                        _session!.RunWithBinding(runOptions, slot.IoBinding);
                        slot.IoBinding.SynchronizeBoundOutputs();
                    }
                    catch (Exception ex) when (isDgpu && (batchSize > 1 || IsGpuMemoryException(ex)))
                    {
                        if (batchSize > 1)
                        {
                            batchUnsupported = true;
                            AppLogger.Warn("Toplu karo (Batch={0}) desteklenmedi, Batch=1 ile devam ediliyor: {1}", batchSize, ex.Message);
                        }
                        else
                        {
                            vramPressure = true;
                            AppLogger.Warn("GPU bellek/parametre sınırı yakalandı (Tile={0}x{0}): {1}", tileSize, ex.Message);
                        }
                        linkedCts.Cancel();
                        break;
                    }
                    catch (Exception ex)
                    {
                        AppLogger.Debug("OrtIoBinding uyumsuzluğu (özel çıktı şekli), standart boru hattına geçiliyor: {0}", ex.Message);
                        bindingIncompatible = true;
                        linkedCts.Cancel();
                        break;
                    }

                    // Live WDDM spill detection on first 3 batches and every 16th batch
                    if (vramSampler != null && (slot.BatchIndex <= 2 || (slot.BatchIndex & 15) == 15))
                    {
                        var vramAfter = vramSampler.Sample();
                        if (vramAfter.HasValue && baselineVram.HasValue)
                        {
                            long nonLocalDeltaMb = vramAfter.Value.NonLocalUsageMb - baselineVram.Value.NonLocalUsageMb;
                            bool dedicatedFull = vramAfter.Value.AvailableMb <= 128 || vramAfter.Value.CurrentUsageMb >= vramAfter.Value.BudgetMb;
                            bool spilledToRam = nonLocalDeltaMb > 384 || (dedicatedFull && nonLocalDeltaMb > 128);
                            if (spilledToRam)
                            {
                                if (batchSize > 1) batchUnsupported = true;
                                else if (tileSize > minSafeTile) vramPressure = true;
                                if (batchUnsupported || vramPressure)
                                {
                                    linkedCts.Cancel();
                                    break;
                                }
                            }
                        }
                    }

                    readyForCommit.Writer.WriteAsync(slot, pipeCt).AsTask().GetAwaiter().GetResult();
                }

                if (batchUnsupported || vramPressure || bindingIncompatible)
                    break;
            }
        }
        catch (OperationCanceledException) when (batchUnsupported || vramPressure || bindingIncompatible || nanFlag) { }
        finally
        {
            readyForCommit.Writer.TryComplete();
            freeSlots.Writer.TryComplete();
            try { Task.WhenAll(producerTask, consumerTask).GetAwaiter().GetResult(); } catch { }
            if (bindingIncompatible || vramPressure || batchUnsupported || nanFlag)
                ClearCachedRingSlots();
        }

        detectedNan = nanFlag;

        if (bindingIncompatible)
            return false;

        if (batchUnsupported && retryDepth < 6)
        {
            _runtimeDisableBatching = true;
            return TryRunPinnedRingPipeline(rgba32In, width, height, tileSize, tilePad, modelScale, cancellationToken, commitPinnedTile, progress, isVideo, out detectedNan, retryDepth + 1);
        }

        if (vramPressure)
        {
            if (!_modelSpec.FixedWidth.HasValue && tileSize > minSafeTile && retryDepth < 6)
            {
                int step = Math.Max(align, ((int)(tileSize * 0.12) / align) * align);
                int shrunk = Math.Max(minSafeTile, ((tileSize - step) / align) * align);
                if (shrunk >= tileSize) shrunk = Math.Max(minSafeTile, tileSize - align);
                int shrunkPad = Math.Min(tilePad, Math.Max(8, shrunk / 8));
                _runtimeMaxTileCap = shrunk;
                if (isVideo) _lockedVideoTileConfig = (shrunk, shrunkPad);
                else _lockedImageTileConfig = (shrunk, shrunkPad);
                TileCalibrationCache.Save(BuildTileCacheKey(isVideo), shrunk, shrunkPad);
                AppLogger.Warn("VRAM taşma koruması (Ring): Karo {0}x{0} -> {1}x{1} küçültülüp önbelleğe kaydedildi; oturum yenileniyor...", tileSize, shrunk);
                ReloadSessionForVramReset();
                return TryRunPinnedRingPipeline(rgba32In, width, height, shrunk, shrunkPad, modelScale, cancellationToken, commitPinnedTile, progress, isVideo, out detectedNan, retryDepth + 1);
            }

            throw new OutOfMemoryException("GPU belleği minimum karo boyutunda da yetersiz kaldı.");
        }

        if (isDgpu && !_modelSpec.FixedWidth.HasValue && totalTiles > 0)
        {
            string cacheKey = BuildTileCacheKey(isVideo);
            if (retryDepth > 0 || !TileCalibrationCache.TryGet(cacheKey, out _))
                TileCalibrationCache.Save(cacheKey, tileSize, tilePad);
        }

        return true;
    }

    private void UpscaleRawTiledCore(
        byte[] rgba32In,
        int width,
        int height,
        int tileSize,
        int tilePad,
        CancellationToken cancellationToken,
        Action<TileJob, IDisposableReadOnlyCollection<DisposableNamedOnnxValue>, int> commitTile,
        IProgress<(int currentTile, int totalTiles)>? progress = null,
        bool isVideo = true,
        int retryDepth = 0)
    {
        CpuTopologyScheduler.AllowAllCoresForCurrentThread();
        bool isDgpu = _currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU;
        int dxgiIndex = _currentDevice?.DxgiIndex ?? -1;
        int align = Math.Max(1, _modelSpec.TileAlign);
        int minSafeTile = Math.Max(align, 64);

        if (retryDepth == 0 && isDgpu && !_modelSpec.FixedWidth.HasValue)
        {
            var locked = isVideo ? _lockedVideoTileConfig : _lockedImageTileConfig;
            if (locked.HasValue)
                (tileSize, tilePad) = locked.Value;
        }

        // Prevent crop overflow on fixed-size models (which previously caused grid truncation)
        if (_modelSpec.FixedWidth.HasValue && tileSize + 2 * tilePad > _modelSpec.FixedWidth.Value)
        {
            tilePad = Math.Min(tilePad, Math.Max(0, (_modelSpec.FixedWidth.Value - 16) / 4));
            tileSize = Math.Max(16, _modelSpec.FixedWidth.Value - 2 * tilePad);
        }

        int tilesX = (int)Math.Ceiling((double)width / tileSize);
        int tilesY = (int)Math.Ceiling((double)height / tileSize);
        int totalTiles = tilesX * tilesY;

        int uniformSpanX = Math.Min(width, tileSize + 2 * tilePad);
        int uniformSpanY = Math.Min(height, tileSize + 2 * tilePad);
        int uniformAlignedW = _modelSpec.FixedWidth ?? (((uniformSpanX + align - 1) / align) * align);
        int uniformAlignedH = _modelSpec.FixedHeight ?? (((uniformSpanY + align - 1) / align) * align);

        // Many HAT/SCHAT/DAT/SwinIR DirectML exports fail with 80070057 on non-square attention windows
        string mLower = _modelSpec.ModelName.ToLowerInvariant();
        bool isUltraHeavy = mLower.Contains("schat") || mLower.Contains("hat") || mLower.Contains("swinir-l");
        bool isHeavy = !isUltraHeavy && (mLower.Contains("dat") || mLower.Contains("swinir") || mLower.Contains("scunet") || mLower.Contains("classicalsr"));
        if (!_modelSpec.FixedWidth.HasValue && (tilesX > 1 || tilesY > 1) &&
            (isUltraHeavy || mLower.Contains("dat") || mLower.Contains("swinir")))
        {
            int sq = Math.Max(uniformAlignedW, uniformAlignedH);
            uniformAlignedW = sq;
            uniformAlignedH = sq;
        }

        using var vramSampler = isDgpu ? new DeviceEnumerator.DxgiVramSampler(dxgiIndex) : null;
        DeviceEnumerator.DedicatedVramStatus? baselineVram = vramSampler?.Sample();

        // Pack multiple uniform tiles into one [B, C, H, W] DirectML call when supported and VRAM allows:
        // fills Dedicated VRAM cleanly without System RAM spill and cuts CPU-GPU fence stalls by B times.
        int batchSize = 1;
        if (isDgpu && _modelSpec.SupportsDynamicBatch && !_runtimeDisableBatching && totalTiles >= 2)
        {
            long availMb = baselineVram?.AvailableMb ?? (_currentDevice?.DedicatedVideoMemoryMb ?? 0);
            if (isUltraHeavy)
                batchSize = 1; // Single 256x256 HAT-Large tile already saturates GPU; batching spills 12 GB VRAM to RAM
            else if (isHeavy)
                batchSize = (uniformAlignedW <= 384 && availMb >= 5000) ? 2 : 1;
            else
                batchSize = availMb >= 7000 ? 4 : (availMb >= 3500 ? 2 : 1);

            batchSize = Math.Clamp(batchSize, 1, totalTiles);
        }

        int totalBatches = Math.Max(1, (totalTiles + batchSize - 1) / batchSize);

        TileJob BuildTileMeta(int index)
        {
            int ty = index / tilesX;
            int tx = index % tilesX;
            int inputStartX = tx * tileSize;
            int inputStartY = ty * tileSize;
            int inputEndX = Math.Min(inputStartX + tileSize, width);
            int inputEndY = Math.Min(inputStartY + tileSize, height);
            int padStartX = Math.Max(inputStartX - tilePad, 0);
            int padStartY = Math.Max(inputStartY - tilePad, 0);
            int padEndX = Math.Min(inputEndX + tilePad, width);
            int padEndY = Math.Min(inputEndY + tilePad, height);
            int cropW = padEndX - padStartX;
            int cropH = padEndY - padStartY;
            int alignedW = _modelSpec.FixedWidth ?? Math.Max(uniformAlignedW, ((cropW + align - 1) / align) * align);
            int alignedH = _modelSpec.FixedHeight ?? Math.Max(uniformAlignedH, ((cropH + align - 1) / align) * align);
            return new TileJob(
                inputStartX, inputStartY, inputEndX, inputEndY,
                padStartX, padStartY, cropW, cropH, alignedW, alignedH,
                inputs: null!);
        }

        BatchTileJob PrepareBatch(int batchIdx)
        {
            int startTile = batchIdx * batchSize;
            int validCount = Math.Min(batchSize, totalTiles - startTile);
            var metas = new TileJob[batchSize];
            var crops = new (int PadStartX, int PadStartY, int CropW, int CropH)[batchSize];

            for (int b = 0; b < batchSize; b++)
            {
                int tIdx = startTile + Math.Min(b, validCount - 1);
                var m = BuildTileMeta(tIdx);
                metas[b] = m;
                crops[b] = (m.PadStartX, m.PadStartY, m.CropW, m.CropH);
            }

            List<NamedOnnxValue> inputs;
            float[]? rentedFp32;
            Float16[]? rentedFp16;
            if (batchSize == 1)
            {
                var m0 = metas[0];
                inputs = ModelEngine.BuildPooledInputTensorsFromRgba32(
                    rgba32In, width, height, m0.PadStartX, m0.PadStartY, m0.CropW, m0.CropH,
                    m0.AlignedW, m0.AlignedH, _modelSpec, out rentedFp32, out rentedFp16);
            }
            else
            {
                inputs = ModelEngine.BuildBatchedPooledInputTensorsFromRgba32(
                    rgba32In, width, height, crops, uniformAlignedW, uniformAlignedH, _modelSpec,
                    out rentedFp32, out rentedFp16);
            }

            return new BatchTileJob(metas, validCount, inputs, rentedFp32, rentedFp16);
        }

        BatchTileJob? currBatch = null;
        var inFlightCommits = new Queue<Task>(4);
        int completedTiles = 0;

        try
        {
            currBatch = totalTiles > 0 ? PrepareBatch(0) : null;

            for (int bi = 0; bi < totalBatches && currBatch != null; bi++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // Prepare next batch completely in parallel while GPU executes current batch
                Task<BatchTileJob?>? nextPrepTask = (bi + 1 < totalBatches)
                    ? Task.Run(() => (BatchTileJob?)PrepareBatch(bi + 1), cancellationToken)
                    : null;

                IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? currResults = null;
                bool vramPressure = false;
                bool batchUnsupported = false;
                try
                {
                    currResults = _session!.Run(currBatch.Inputs);
                }
                catch (Exception ex) when (isDgpu && (batchSize > 1 || IsGpuMemoryException(ex)))
                {
                    if (batchSize > 1)
                    {
                        batchUnsupported = true;
                        AppLogger.Warn("Toplu karo (Batch={0}) bu modelde/VRAM'de desteklenmedi, Batch=1 ile devam ediliyor: {1}", batchSize, ex.Message);
                    }
                    else
                    {
                        vramPressure = true;
                        AppLogger.Warn("DirectML bellek/parametre sınırı yakalandı (Tile={0}x{0}): {1}", tileSize, ex.Message);
                    }
                }

                // Return input tensor immediately after Run() so LOH stays zero-pressure
                currBatch.ReturnPooledInputs();

                // Only shrink on REAL System RAM spill: Dedicated VRAM must actually be full AND NonLocal must rise >512 MB
                if (!vramPressure && !batchUnsupported && vramSampler != null && (bi <= 2 || (bi & 15) == 15))
                {
                    var vramAfter = vramSampler.Sample();
                    if (vramAfter.HasValue && baselineVram.HasValue)
                    {
                        long nonLocalDeltaMb = vramAfter.Value.NonLocalUsageMb - baselineVram.Value.NonLocalUsageMb;
                        bool dedicatedFull = vramAfter.Value.AvailableMb <= 128 || vramAfter.Value.CurrentUsageMb >= vramAfter.Value.BudgetMb;
                        // NVIDIA WDDM spills large contiguous CUDA/TensorRT workspace blocks into Shared System RAM
                        // even while AvailableMb is still >128 MB; catch any >384 MB NonLocal jump directly.
                        bool spilledToRam = nonLocalDeltaMb > 384 || (dedicatedFull && nonLocalDeltaMb > 128);
                        if (spilledToRam)
                        {
                            if (batchSize > 1) batchUnsupported = true;
                            else if (tileSize > minSafeTile) vramPressure = true;
                        }
                    }
                }

                if (batchUnsupported || vramPressure)
                {
                    if (nextPrepTask != null)
                    {
                        try { nextPrepTask.GetAwaiter().GetResult()?.ReturnPooledInputs(); } catch { }
                    }
                    while (inFlightCommits.Count > 0)
                    {
                        try { inFlightCommits.Dequeue().GetAwaiter().GetResult(); } catch { }
                    }
                    currResults?.Dispose();

                    if (batchUnsupported && retryDepth < 6)
                    {
                        _runtimeDisableBatching = true;
                        UpscaleRawTiledCore(rgba32In, width, height, tileSize, tilePad, cancellationToken, commitTile, progress, isVideo, retryDepth + 1);
                        return;
                    }

                    if (!_modelSpec.FixedWidth.HasValue && tileSize > minSafeTile && retryDepth < 6)
                    {
                        // Gentle 12% step-down + persist safe tile + reopen session so CUDA/DirectML releases spilled arena blocks
                        int step = Math.Max(align, ((int)(tileSize * 0.12) / align) * align);
                        int shrunk = Math.Max(minSafeTile, ((tileSize - step) / align) * align);
                        if (shrunk >= tileSize) shrunk = Math.Max(minSafeTile, tileSize - align);
                        int shrunkPad = Math.Min(tilePad, Math.Max(8, shrunk / 8));
                        _runtimeMaxTileCap = shrunk;
                        if (isVideo) _lockedVideoTileConfig = (shrunk, shrunkPad);
                        else _lockedImageTileConfig = (shrunk, shrunkPad);
                        TileCalibrationCache.Save(BuildTileCacheKey(isVideo), shrunk, shrunkPad);
                        AppLogger.Warn("VRAM taşma koruması: Karo {0}x{0} -> {1}x{1} küçültülüp önbelleğe kaydedildi; oturum yenileniyor...", tileSize, shrunk);
                        ReloadSessionForVramReset();
                        UpscaleRawTiledCore(rgba32In, width, height, shrunk, shrunkPad, cancellationToken, commitTile, progress, isVideo, retryDepth + 1);
                        return;
                    }

                    if (currResults == null)
                        throw new OutOfMemoryException("GPU belleği veya DirectML tensör sınırı minimum karo boyutunda da aşıldı.");
                }

                // Dispatch CPU commit completely asynchronously so the GPU immediately starts the next batch!
                // Bound queue depth to 3 to keep RAM flat without ever blocking the GPU on normal tiles.
                if (currResults != null)
                {
                    var capBatch = currBatch;
                    var capRes = currResults;
                    inFlightCommits.Enqueue(Task.Run(() =>
                    {
                        try
                        {
                            for (int b = 0; b < capBatch.ValidCount; b++)
                                commitTile(capBatch.Tiles[b], capRes, b);
                        }
                        finally
                        {
                            capRes.Dispose();
                        }
                    }));

                    while (inFlightCommits.Count >= 3)
                        inFlightCommits.Dequeue().GetAwaiter().GetResult();
                }

                completedTiles += currBatch.ValidCount;
                currBatch = nextPrepTask != null ? nextPrepTask.GetAwaiter().GetResult() : null;
                progress?.Report((Math.Min(completedTiles, totalTiles), totalTiles));
            }

            while (inFlightCommits.Count > 0)
                inFlightCommits.Dequeue().GetAwaiter().GetResult();

            if (isDgpu && !_modelSpec.FixedWidth.HasValue && totalTiles > 0)
            {
                string cacheKey = BuildTileCacheKey(isVideo);
                if (retryDepth > 0 || !TileCalibrationCache.TryGet(cacheKey, out _))
                    TileCalibrationCache.Save(cacheKey, tileSize, tilePad);
            }
        }
        finally
        {
            currBatch?.ReturnPooledInputs();
            while (inFlightCommits.Count > 0)
            {
                try { inFlightCommits.Dequeue().GetAwaiter().GetResult(); } catch { }
            }
        }
    }

    private sealed class TileJob
    {
        public int InputStartX { get; }
        public int InputStartY { get; }
        public int InputEndX { get; }
        public int InputEndY { get; }
        public int PadStartX { get; }
        public int PadStartY { get; }
        public int CropW { get; }
        public int CropH { get; }
        public int AlignedW { get; }
        public int AlignedH { get; }
        public List<NamedOnnxValue> Inputs { get; }
        private float[]? _rentedFp32;
        private Float16[]? _rentedFp16;

        public TileJob(
            int inputStartX, int inputStartY, int inputEndX, int inputEndY,
            int padStartX, int padStartY, int cropW, int cropH, int alignedW, int alignedH,
            List<NamedOnnxValue> inputs, float[]? rentedFp32 = null, Float16[]? rentedFp16 = null)
        {
            InputStartX = inputStartX;
            InputStartY = inputStartY;
            InputEndX = inputEndX;
            InputEndY = inputEndY;
            PadStartX = padStartX;
            PadStartY = padStartY;
            CropW = cropW;
            CropH = cropH;
            AlignedW = alignedW;
            AlignedH = alignedH;
            Inputs = inputs;
            _rentedFp32 = rentedFp32;
            _rentedFp16 = rentedFp16;
        }

        public void ReturnPooledInputs()
        {
            var f32 = Interlocked.Exchange(ref _rentedFp32, null);
            if (f32 != null) System.Buffers.ArrayPool<float>.Shared.Return(f32);

            var f16 = Interlocked.Exchange(ref _rentedFp16, null);
            if (f16 != null) System.Buffers.ArrayPool<Float16>.Shared.Return(f16);
        }
    }

    private unsafe Bitmap UpscaleBitmapViaRawPool(
        Bitmap rgbSource,
        int scaleFactor,
        int tileSize,
        int tilePad,
        IProgress<(int currentTile, int totalTiles)>? progress,
        CancellationToken cancellationToken,
        bool isVideo)
    {
        int width = rgbSource.Width;
        int height = rgbSource.Height;
        int modelScale = Math.Max(1, _modelSpec.ScaleFactor);
        int rawW = width * modelScale;
        int rawH = height * modelScale;
        int targetW = width * scaleFactor;
        int targetH = height * scaleFactor;

        byte[] rgba32In = System.Buffers.ArrayPool<byte>.Shared.Rent(width * height * 4);
        byte[] workBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(rawW * rawH * 4);
        // Every pixel of workBuf is overwritten by tiles; skip zeroing 32-256MB before GPU starts.
        byte[]? resizedBuf = null;
        bool scaleVerified = false;
        bool loggedNanWarn = false;

        try
        {
            // Transfer source image to raw RGBA32 array with a single GDI+ lock
            BitmapData srcData = rgbSource.LockBits(
                new Rectangle(0, 0, width, height),
                ImageLockMode.ReadOnly,
                PixelFormat.Format32bppRgb);
            try
            {
                byte* sBase = (byte*)srcData.Scan0;
                int sStride = srcData.Stride;
                Parallel.For(0, height, row =>
                {
                    fixed (byte* dstPtr = rgba32In)
                    {
                        SimdPixelKernels.SwapRedBlue32(sBase + (long)row * sStride, dstPtr + (long)row * width * 4, width);
                    }
                });
            }
            finally
            {
                rgbSource.UnlockBits(srcData);
            }

            bool ringOkBmp = TryRunPinnedRingPipeline(
                rgba32In, width, height, tileSize, tilePad, modelScale, cancellationToken,
                commitPinnedTile: (job, slot, batchIndex) =>
                {
                    ModelEngine.WriteRawBufferToRgba32(
                        slot.OutputFp32, slot.OutputFp16, slot.OutW, slot.OutH, slot.OutC,
                        _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale,
                        batchIndex);
                },
                progress: progress,
                isVideo: isVideo,
                out bool ringDetectedNan);

            if (ringDetectedNan)
                loggedNanWarn = true;

            if (!ringOkBmp)
            {
                UpscaleRawTiledCore(
                    rgba32In, width, height, tileSize, tilePad, cancellationToken,
                    commitTile: (job, results, batchIndex) =>
                    {
                        var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                        if (!scaleVerified)
                        {
                            lock (rgba32In)
                            {
                                if (!scaleVerified)
                                {
                                    int actualScale = ModelEngine.DetectActualOutputScale(outputValue, _modelSpec, job.AlignedW, out bool hasNan);
                                    if (hasNan && !loggedNanWarn)
                                    {
                                        loggedNanWarn = true;
                                        AppLogger.Warn("UYARI: '{0}' modeli {1} üzerinde FP16 NaN taşması üretti (simsiyah çıktı). Otomatik kurtarma başlatılıyor...", _modelSpec.ModelName, ActiveBackendName);
                                    }
                                    if (actualScale != modelScale)
                                    {
                                        AppLogger.Warn("Model gerçek ölçeği düzeltildi: {0}x -> {1}x ({2})", modelScale, actualScale, _modelSpec.ModelName);
                                        modelScale = actualScale;
                                        rawW = width * modelScale;
                                        rawH = height * modelScale;
                                        System.Buffers.ArrayPool<byte>.Shared.Return(workBuf);
                                        workBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(rawW * rawH * 4);
                                    }
                                    scaleVerified = true;
                                }
                            }
                        }
                        ModelEngine.WriteTensorToRgba32(
                            outputValue, _modelSpec, workBuf, rawW, rawH,
                            (job.InputStartX - job.PadStartX) * modelScale,
                            (job.InputStartY - job.PadStartY) * modelScale,
                            job.InputStartX * modelScale,
                            job.InputStartY * modelScale,
                            (job.InputEndX - job.InputStartX) * modelScale,
                            (job.InputEndY - job.InputStartY) * modelScale,
                            batchIndex);
                    },
                    progress: progress,
                    isVideo: isVideo);
            }

            if (!loggedNanWarn)
            {
                // Final safety net: compare sampled brightness of input vs output RGBA buffers
                byte inMax = 0, outMax = 0;
                int inPixels = width * height;
                int inStep = Math.Max(1, (inPixels / 512) | 1);
                for (int p = 0; p < inPixels; p += inStep)
                {
                    int off = p * 4;
                    byte m = Math.Max(rgba32In[off], Math.Max(rgba32In[off + 1], rgba32In[off + 2]));
                    if (m > inMax) inMax = m;
                }
                int outPixels = rawW * rawH;
                int outStep = Math.Max(1, (outPixels / 512) | 1);
                for (int p = 0; p < outPixels; p += outStep)
                {
                    int off = p * 4;
                    byte m = Math.Max(workBuf[off], Math.Max(workBuf[off + 1], workBuf[off + 2]));
                    if (m > outMax) outMax = m;
                }
                AppLogger.Info("Çıktı parlaklık kontrolü [{0}]: girişMax={1}, çıkışMax={2}", ActiveBackendName, inMax, outMax);
                if (inMax > 15 && outMax <= 2)
                {
                    loggedNanWarn = true;
                    AppLogger.Warn("UYARI: '{0}' modeli {1} üzerinde simsiyah çıktı üretti (girişMax={2}, çıkışMax={3}). Otomatik kurtarma başlatılıyor...",
                        _modelSpec.ModelName, ActiveBackendName, inMax, outMax);
                }
            }

            if (loggedNanWarn && TryRecoverFromDirectMlFp16Nan())
            {
                return UpscaleBitmapViaRawPool(rgbSource, scaleFactor, tileSize, tilePad, progress, cancellationToken, isVideo);
            }

            byte[] finalRgba = workBuf;
            if (rawW != targetW || rawH != targetH)
            {
                resizedBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(targetW * targetH * 4);
                ModelEngine.ResizeRgba32Bilinear(workBuf, rawW, rawH, resizedBuf, targetW, targetH);
                finalRgba = resizedBuf;
            }

            var outBmp = new Bitmap(targetW, targetH, PixelFormat.Format24bppRgb);
            BitmapData outData = outBmp.LockBits(
                new Rectangle(0, 0, targetW, targetH),
                ImageLockMode.WriteOnly,
                PixelFormat.Format24bppRgb);
            try
            {
                byte* dBase = (byte*)outData.Scan0;
                int dStride = outData.Stride;
                Parallel.For(0, targetH, row =>
                {
                    byte* dRow = dBase + (long)row * dStride;
                    int sOff = row * targetW * 4;
                    fixed (byte* srcPtr = finalRgba)
                    {
                        byte* sRow = srcPtr + sOff;
                        for (int x = 0; x < targetW; x++)
                        {
                            int sp = x * 4;
                            int dp = x * 3;
                            dRow[dp] = sRow[sp + 2];     // B
                            dRow[dp + 1] = sRow[sp + 1]; // G
                            dRow[dp + 2] = sRow[sp];     // R
                        }
                    }
                });
            }
            catch
            {
                outBmp.Dispose();
                throw;
            }
            finally
            {
                outBmp.UnlockBits(outData);
            }

            return outBmp;
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(rgba32In);
            System.Buffers.ArrayPool<byte>.Shared.Return(workBuf);
            if (resizedBuf != null)
                System.Buffers.ArrayPool<byte>.Shared.Return(resizedBuf);
        }
    }

    private Bitmap UpscaleRgbTiledCore(
        Bitmap rgbSource,
        int scaleFactor,
        int tileSize,
        int tilePad,
        IProgress<(int currentTile, int totalTiles)>? progress,
        CancellationToken cancellationToken,
        int retryDepth = 0,
        IReadOnlyList<Bitmap>? temporalFrames = null,
        Bitmap? pairFrame = null,
        float timestep = 0.5f,
        bool isVideo = false)
    {
        // Use the zero-Bitmap pooled raw memory pipeline in single-frame image/video flow to completely eliminate
        // tile-based GDI+ Bitmap locking and LOH allocations (prevents GPU sawtooth drops).
        if (temporalFrames == null && pairFrame == null)
        {
            return UpscaleBitmapViaRawPool(rgbSource, scaleFactor, tileSize, tilePad, progress, cancellationToken, isVideo);
        }

        int width = rgbSource.Width;
        int height = rgbSource.Height;
        CpuTopologyScheduler.AllowAllCoresForCurrentThread();
        bool isDgpu = _currentDevice?.DeviceType == DeviceEnumerator.DeviceType.dGPU;
        int dxgiIndex = _currentDevice?.DxgiIndex ?? -1;
        int align = Math.Max(1, _modelSpec.TileAlign);
        int minSafeTile = Math.Max(align, 96);

        if (retryDepth == 0 && isDgpu && !_modelSpec.FixedWidth.HasValue)
        {
            var locked = isVideo ? _lockedVideoTileConfig : _lockedImageTileConfig;
            if (locked.HasValue)
                (tileSize, tilePad) = locked.Value;
        }

        int modelScale = Math.Max(1, _modelSpec.ScaleFactor);
        Bitmap rawUpscaled = new Bitmap(width * modelScale, height * modelScale, PixelFormat.Format24bppRgb);

        IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? prevResults = null;
        TileJob? prevJob = null;

        try
        {
            int tilesX = (int)Math.Ceiling((double)width / tileSize);
            int tilesY = (int)Math.Ceiling((double)height / tileSize);
            int totalTiles = tilesX * tilesY;

            // Lock ALL tiles (including edges/corners) to a single fixed tensor size for DirectML:
            // Different edge sizes trigger new VRAM arena + shader compilation every time, causing sawtooth drops.
            int uniformSpanX = Math.Min(width, tileSize + 2 * tilePad);
            int uniformSpanY = Math.Min(height, tileSize + 2 * tilePad);
            int uniformAlignedW = _modelSpec.FixedWidth ?? (((uniformSpanX + align - 1) / align) * align);
            int uniformAlignedH = _modelSpec.FixedHeight ?? (((uniformSpanY + align - 1) / align) * align);

            TileJob PrepareTile(int index)
            {
                int ty = index / tilesX;
                int tx = index % tilesX;

                int inputStartX = tx * tileSize;
                int inputStartY = ty * tileSize;
                int inputEndX = Math.Min(inputStartX + tileSize, width);
                int inputEndY = Math.Min(inputStartY + tileSize, height);

                int padStartX = Math.Max(inputStartX - tilePad, 0);
                int padStartY = Math.Max(inputStartY - tilePad, 0);
                int padEndX = Math.Min(inputEndX + tilePad, width);
                int padEndY = Math.Min(inputEndY + tilePad, height);

                int cropW = padEndX - padStartX;
                int cropH = padEndY - padStartY;
                int alignedW = Math.Max(uniformAlignedW, ((cropW + align - 1) / align) * align);
                int alignedH = Math.Max(uniformAlignedH, ((cropH + align - 1) / align) * align);
                if (_modelSpec.FixedWidth.HasValue) alignedW = _modelSpec.FixedWidth.Value;
                if (_modelSpec.FixedHeight.HasValue) alignedH = _modelSpec.FixedHeight.Value;

                List<NamedOnnxValue> inputs;
                if (pairFrame != null)
                {
                    using Bitmap tile0 = CropAndPadBitmap(rgbSource, padStartX, padStartY, cropW, cropH, alignedW, alignedH);
                    using Bitmap tile1 = CropAndPadBitmap(pairFrame, padStartX, padStartY, cropW, cropH, alignedW, alignedH);
                    inputs = ModelEngine.BuildInterpolationInputs(tile0, tile1, timestep, _modelSpec);
                }
                else if (temporalFrames != null && temporalFrames.Count > 1)
                {
                    var cropped = new List<Bitmap>(temporalFrames.Count);
                    try
                    {
                        foreach (var f in temporalFrames)
                            cropped.Add(CropAndPadBitmap(f, padStartX, padStartY, cropW, cropH, alignedW, alignedH));
                        inputs = ModelEngine.BuildMultiFrameInputTensors(cropped, _modelSpec);
                    }
                    finally
                    {
                        foreach (var c in cropped)
                            c.Dispose();
                    }
                }
                else
                {
                    using Bitmap tileBmp = CropAndPadBitmap(rgbSource, padStartX, padStartY, cropW, cropH, alignedW, alignedH);
                    inputs = ModelEngine.BuildInputTensors(tileBmp, _modelSpec);
                }

                return new TileJob(
                    inputStartX, inputStartY, inputEndX, inputEndY,
                    padStartX, padStartY, cropW, cropH, alignedW, alignedH, inputs);
            }

            void CommitTileResult(TileJob job, IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
            {
                try
                {
                    var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                    using Bitmap upscaledTile = ModelEngine.TensorToBitmap(outputValue, _modelSpec);

                    modelScale = Math.Max(1, upscaledTile.Width / job.AlignedW);
                    if (rawUpscaled.Width != width * modelScale || rawUpscaled.Height != height * modelScale)
                    {
                        rawUpscaled.Dispose();
                        rawUpscaled = new Bitmap(width * modelScale, height * modelScale, PixelFormat.Format24bppRgb);
                    }

                    int outOffsetX = (job.InputStartX - job.PadStartX) * modelScale;
                    int outOffsetY = (job.InputStartY - job.PadStartY) * modelScale;
                    int validCopyW = (job.InputEndX - job.InputStartX) * modelScale;
                    int validCopyH = (job.InputEndY - job.InputStartY) * modelScale;

                    CopyBitmapRegion(
                        upscaledTile,
                        outOffsetX,
                        outOffsetY,
                        rawUpscaled,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        validCopyW,
                        validCopyH);
                }
                finally
                {
                    results.Dispose();
                }
            }

            // Prepare first tile (DirectML does not support concurrent _session.Run on a single session;
            // while GPU processes a tile, CPU decodes previous output and prepares next tile in parallel)
            TileJob? currJob = totalTiles > 0 ? PrepareTile(0) : null;
            DeviceEnumerator.DedicatedVramStatus? baselineVram = isDgpu
                ? DeviceEnumerator.QueryDedicatedVramStatus(dxgiIndex)
                : null;
            long lastAvailVramMb = baselineVram?.AvailableMb ?? long.MaxValue;
            Task? pendingCommit = null;

            for (int i = 0; i < totalTiles; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // In parallel while GPU runs current tile:
                // 1) Prepare next tile's tensor on CPU
                // 2) Decode previous tile's output and copy to result image
                Task<TileJob?>? nextPrepTask = (i + 1 < totalTiles)
                    ? CpuTopologyScheduler.RunOnEngineAsync(() => (TileJob?)PrepareTile(i + 1), cancellationToken)
                    : null;

                Task? prevCommitTask = null;
                if (prevResults != null && prevJob != null)
                {
                    var capturedResults = prevResults;
                    var capturedJob = prevJob;
                    prevResults = null;
                    prevJob = null;
                    // At most 1 commit in flight: do not start a new one before the previous commit finishes (avoids forcing GPU to wait)
                    pendingCommit?.GetAwaiter().GetResult();
                    pendingCommit = null;
                    prevCommitTask = CpuTopologyScheduler.RunOnEngineAsync(() => CommitTileResult(capturedJob, capturedResults));
                }

                if (isDgpu && prevCommitTask != null && lastAvailVramMb < 384)
                {
                    prevCommitTask.GetAwaiter().GetResult();
                    prevCommitTask = null;
                }

                bool checkVramThisTile = isDgpu && (i == 0 || (i & 3) == 0 || lastAvailVramMb < 1024);

                // GPU inference (single safe DirectML call + VRAM overflow/OOM protection)
                IDisposableReadOnlyCollection<DisposableNamedOnnxValue> currResults;
                bool vramPressure = false;
                try
                {
                    currResults = _session!.Run(currJob!.Inputs);
                }
                catch (Exception ex) when (isDgpu && IsGpuMemoryException(ex))
                {
                    vramPressure = true;
                    currResults = null!;
                    AppLogger.Warn("DirectML bellek sınırı yakalandı (Tile={0}x{0}): {1}", tileSize, ex.Message);
                }

                if (!vramPressure && checkVramThisTile)
                {
                    var vramAfter = DeviceEnumerator.QueryDedicatedVramStatus(dxgiIndex);
                    if (vramAfter.HasValue)
                    {
                        lastAvailVramMb = vramAfter.Value.AvailableMb;
                        // Only shrink on actual System RAM overflow (+384 MB NonLocal) or _session.Run OOM error;
                        // DirectML's own dedicated VRAM (even at 95%+ usage if NonLocal is clean) is not an issue.
                        bool spilledToSystemRam = baselineVram.HasValue &&
                            vramAfter.Value.NonLocalUsageMb > baselineVram.Value.NonLocalUsageMb + 384;

                        if (spilledToSystemRam && tileSize > minSafeTile)
                        {
                            vramPressure = true;
                            AppLogger.Warn(
                                "VRAM->System RAM taşma riski algılandı (Boş Local: {0} MB, NonLocal artış: +{1} MB, Tile={2}x{2})",
                                vramAfter.Value.AvailableMb,
                                vramAfter.Value.NonLocalUsageMb - baselineVram!.Value.NonLocalUsageMb,
                                tileSize);
                        }
                    }
                }

                if (vramPressure)
                {
                    if (!_modelSpec.FixedWidth.HasValue && tileSize > minSafeTile && retryDepth < 5)
                    {
                        if (nextPrepTask != null)
                        {
                            try { nextPrepTask.GetAwaiter().GetResult(); } catch { }
                        }
                        currResults?.Dispose();
                        prevResults?.Dispose();
                        prevResults = null;
                        prevJob = null;
                        try { prevCommitTask?.GetAwaiter().GetResult(); } catch { }
                        try { pendingCommit?.GetAwaiter().GetResult(); } catch { }

                        int step = Math.Max(align * 2, ((int)(tileSize * 0.12) / align) * align);
                        int shrunk = Math.Max(minSafeTile, tileSize - step);
                        shrunk = Math.Max(minSafeTile, (shrunk / align) * align);
                        if (shrunk >= tileSize)
                            shrunk = Math.Max(minSafeTile, tileSize - align);

                        _runtimeMaxTileCap = shrunk;
                        int shrunkPad = Math.Min(tilePad, Math.Max(8, shrunk / 8));
                        if (_lockedVideoTileConfig.HasValue) _lockedVideoTileConfig = (shrunk, shrunkPad);
                        if (_lockedImageTileConfig.HasValue) _lockedImageTileConfig = (shrunk, shrunkPad);
                        TileCalibrationCache.Save(BuildTileCacheKey(isVideo), shrunk, shrunkPad);
                        AppLogger.Warn("VRAM taşma koruması: Karo boyutu {0}x{0} -> {1}x{1} (align={2}) düşürülüp önbelleğe kaydedildi; oturum yenileniyor...", tileSize, shrunk, align);

                        rawUpscaled.Dispose();
                        rawUpscaled = null!;
                        ReloadSessionForVramReset();
                        return UpscaleRgbTiledCore(
                            rgbSource, scaleFactor, shrunk, shrunkPad, progress, cancellationToken,
                            retryDepth + 1, temporalFrames, pairFrame, timestep, isVideo);
                    }

                    // Continue with available resources: do not throw synthetic OOM if _session.Run succeeded
                    if (currResults == null)
                        throw new OutOfMemoryException("GPU belleği minimum karo boyutunda da yetersiz kaldı.");
                }

                // Do not wait on commit: let it run in the background without colliding with the next GPU Run (eliminates sawtooth drops)
                pendingCommit = prevCommitTask;

                prevJob = currJob;
                prevResults = currResults;

                currJob = nextPrepTask != null
                    ? nextPrepTask.GetAwaiter().GetResult()
                    : null;

                progress?.Report((i + 1, totalTiles));
            }

            // Merge last tile's output
            pendingCommit?.GetAwaiter().GetResult();
            if (prevResults != null && prevJob != null)
            {
                var lastResults = prevResults;
                var lastJob = prevJob;
                prevResults = null;
                prevJob = null;
                CommitTileResult(lastJob, lastResults);
            }

            int targetWidth = width * scaleFactor;
            int targetHeight = height * scaleFactor;

            if (rawUpscaled.Width == targetWidth && rawUpscaled.Height == targetHeight)
            {
                Bitmap exactResult = rawUpscaled;
                rawUpscaled = null!;
                return exactResult;
            }

            Bitmap scaledResult = new Bitmap(targetWidth, targetHeight, PixelFormat.Format24bppRgb);
            using (Graphics g = Graphics.FromImage(scaledResult))
            {
                HalloweenTheme.ConfigureHighQualityGraphics(g, highQualitySampling: true);
                g.DrawImage(rawUpscaled, new Rectangle(0, 0, targetWidth, targetHeight));
            }
            return scaledResult;
        }
        finally
        {
            prevResults?.Dispose();
            rawUpscaled?.Dispose();
        }
    }

    private static bool IsGpuMemoryException(Exception ex)
    {
        string msg = ex.Message;
        return ex is OutOfMemoryException
            || msg.Contains("memory", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("8007000E", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("E_OUTOFMEMORY", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("887A0005", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("80070057", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("E_INVALIDARG", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("alloc", StringComparison.OrdinalIgnoreCase);
    }

    private Bitmap RunInferenceOnTile(Bitmap tile)
    {
        var inputs = ModelEngine.BuildInputTensors(tile, _modelSpec);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session!.Run(inputs);
        var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
        return ModelEngine.TensorToBitmap(outputValue, _modelSpec);
    }

    private static unsafe Bitmap CropAndPadBitmap(Bitmap src, int x, int y, int cropW, int cropH, int alignedW, int alignedH)
    {
        Bitmap padded = new Bitmap(alignedW, alignedH, PixelFormat.Format24bppRgb);
        BitmapData srcData = src.LockBits(new Rectangle(x, y, cropW, cropH), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        BitmapData dstData = padded.LockBits(new Rectangle(0, 0, alignedW, alignedH), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            byte* sBase = (byte*)srcData.Scan0;
            byte* dBase = (byte*)dstData.Scan0;
            int sStride = srcData.Stride;
            int dStride = dstData.Stride;
            int copyBytes = cropW * 3;

            for (int row = 0; row < cropH; row++)
            {
                byte* sRow = sBase + row * sStride;
                byte* dRow = dBase + row * dStride;
                Buffer.MemoryCopy(sRow, dRow, dStride, copyBytes);

                // Right edge pixel repeat (edge padding)
                if (alignedW > cropW)
                {
                    byte b = sRow[copyBytes - 3];
                    byte g = sRow[copyBytes - 2];
                    byte r = sRow[copyBytes - 1];
                    for (int px = cropW; px < alignedW; px++)
                    {
                        dRow[px * 3] = b;
                        dRow[px * 3 + 1] = g;
                        dRow[px * 3 + 2] = r;
                    }
                }
            }

            // Bottom edge row repeat
            if (alignedH > cropH)
            {
                byte* lastRow = dBase + (cropH - 1) * dStride;
                int rowBytes = alignedW * 3;
                for (int row = cropH; row < alignedH; row++)
                {
                    Buffer.MemoryCopy(lastRow, dBase + row * dStride, dStride, rowBytes);
                }
            }
        }
        finally
        {
            src.UnlockBits(srcData);
            padded.UnlockBits(dstData);
        }

        return padded;
    }

    private static unsafe void CopyBitmapRegion(Bitmap src, int srcX, int srcY, Bitmap dest, int destX, int destY, int width, int height)
    {
        BitmapData srcData = src.LockBits(new Rectangle(srcX, srcY, width, height), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        BitmapData dstData = dest.LockBits(new Rectangle(destX, destY, width, height), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            byte* sBase = (byte*)srcData.Scan0;
            byte* dBase = (byte*)dstData.Scan0;
            int sStride = srcData.Stride;
            int dStride = dstData.Stride;
            int rowBytes = width * 3;

            for (int row = 0; row < height; row++)
            {
                Buffer.MemoryCopy(sBase + row * sStride, dBase + row * dStride, dStride, rowBytes);
            }
        }
        finally
        {
            src.UnlockBits(srcData);
            dest.UnlockBits(dstData);
        }
    }

    public void UnloadModel()
    {
        DisposeSession();
        _runtimeMaxTileCap = null;
        _runtimeDisableBatching = false;
        _currentDevice = null;
        ActiveBackendName = "None";
        AppLogger.Info("Oturum kapatıldı: VRAM ve model belleği serbest bırakıldı.");
    }

    private void ClearCachedRingSlots()
    {
        if (_cachedRingSlots != null)
        {
            foreach (var s in _cachedRingSlots)
            {
                try { s.Dispose(); } catch { }
            }
            _cachedRingSlots = null;
            _cachedRingKey = default;
        }
    }

    private void DisposeSession()
    {
        ClearCachedRingSlots();
        _session?.Dispose();
        _session = null;
    }

    public void Dispose()
    {
        DisposeSession();
    }
}

public record ModelInfo
{
    public string InputName { get; init; } = string.Empty;
    public string OutputName { get; init; } = string.Empty;
    public long[] InputDimensions { get; init; } = Array.Empty<long>();
    public long[] OutputDimensions { get; init; } = Array.Empty<long>();
    public int InputCount { get; init; }
    public int OutputCount { get; init; }

    public string InputDimensionsString => string.Join(" × ", InputDimensions);
    public string OutputDimensionsString => string.Join(" × ", OutputDimensions);
}

internal static class TileCalibrationCache
{
    public sealed record Entry(int TileSize, int TilePad);

    private static readonly object _lock = new();
    private static Dictionary<string, Entry>? _entries;

    private static string CacheFilePath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAIUpscaler",
        "tile_cache.json");

    public static bool TryGet(string key, out Entry entry)
    {
        lock (_lock)
        {
            EnsureLoadedLocked();
            if (_entries != null && _entries.TryGetValue(key, out var found) && found.TileSize >= 32)
            {
                entry = found;
                return true;
            }
        }
        entry = default!;
        return false;
    }

    public static void Save(string key, int tileSize, int tilePad)
    {
        if (string.IsNullOrWhiteSpace(key) || tileSize < 32)
            return;

        lock (_lock)
        {
            EnsureLoadedLocked();
            _entries ??= new Dictionary<string, Entry>(StringComparer.OrdinalIgnoreCase);
            if (_entries.TryGetValue(key, out var existing) &&
                existing.TileSize == tileSize &&
                existing.TilePad == tilePad)
            {
                return;
            }

            _entries[key] = new Entry(tileSize, tilePad);
            PersistLocked();
        }
    }

    private static void EnsureLoadedLocked()
    {
        if (_entries != null)
            return;

        _entries = new Dictionary<string, Entry>(StringComparer.OrdinalIgnoreCase);
        try
        {
            string path = CacheFilePath;
            if (!File.Exists(path))
                return;

            string json = File.ReadAllText(path);
            var loaded = JsonSerializer.Deserialize<Dictionary<string, Entry>>(json);
            if (loaded != null)
            {
                foreach (var kv in loaded)
                {
                    if (kv.Value != null && kv.Value.TileSize >= 32)
                        _entries[kv.Key] = kv.Value;
                }
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("tile_cache.json okunamadı (sıfırdan oluşturulacak): {0}", ex.Message);
        }
    }

    private static void PersistLocked()
    {
        try
        {
            string path = CacheFilePath;
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);

            string tmp = path + ".tmp";
            string json = JsonSerializer.Serialize(_entries, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(tmp, json);
            File.Move(tmp, path, overwrite: true);
        }
        catch (Exception ex)
        {
            AppLogger.Debug("tile_cache.json yazılamadı: {0}", ex.Message);
        }
    }
}
