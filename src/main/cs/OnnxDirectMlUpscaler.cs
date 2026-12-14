using System.Drawing;
using System.Drawing.Imaging;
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
    private int? _runtimeMaxTileCap;
    private (int TileSize, int TilePad)? _lockedVideoTileConfig;
    private (int TileSize, int TilePad)? _lockedImageTileConfig;

    public bool IsLoaded => _session != null;
    public DeviceEnumerator.DeviceInfo? CurrentDevice => _currentDevice;
    public ModelTensorSpec CurrentSpec => _modelSpec;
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
    public void LoadModel(DeviceEnumerator.DeviceInfo device, string modelPath, string preferredBackend = "DirectML")
    {
        AppLogger.Section("Model Yükleme");
        DisposeSession();
        _currentDevice = device;
        _runtimeMaxTileCap = null;
        _lockedVideoTileConfig = null;
        _lockedImageTileConfig = null;

        var sw = AppLogger.StartTimer("Model yükleme");

        if (string.Equals(preferredBackend, "CPU", StringComparison.OrdinalIgnoreCase) ||
            device.DeviceType == DeviceEnumerator.DeviceType.CPU)
        {
            LoadOnCpu(modelPath);
        }
        else if (string.Equals(preferredBackend, "OpenVINO", StringComparison.OrdinalIgnoreCase))
        {
            LoadWithOpenVino(device, modelPath);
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

    private void LoadWithOpenVino(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        string ovDevice = !string.IsNullOrEmpty(device.OvDeviceId) ? device.OvDeviceId : device.DeviceType switch
        {
            DeviceEnumerator.DeviceType.NPU => "NPU",
            DeviceEnumerator.DeviceType.CPU => "CPU",
            _ => "GPU"
        };

        try
        {
            AppLogger.Info("OpenVINO ({0}) ile model yükleniyor...", ovDevice);
            var options = CreateSessionOptions();
            options.AppendExecutionProvider_OpenVINO(ovDevice);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = $"OpenVINO ({ovDevice})";
            return;
        }
        catch (Exception ex)
        {
            AppLogger.Warn("OpenVINO ({0}) başarısız ({1}), DirectML/CPU fallback deneniyor...", ovDevice, ex.Message);
        }

        if (device.DeviceType != DeviceEnumerator.DeviceType.CPU)
        {
            LoadOnGpu(device, modelPath);
        }
        else
        {
            LoadOnCpu(modelPath);
        }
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
            var ortEnv = OrtEnv.Instance();
            var epDevices = ortEnv.GetEpDevices();
            var npuDevices = epDevices
                .Where(d => d.EpName == "DmlExecutionProvider" && d.HardwareDevice.Type == OrtHardwareDeviceType.NPU)
                .ToList();

            if (npuDevices.Count > 0)
            {
                var options = CreateSessionOptions();
                options.AppendExecutionProvider(ortEnv, new[] { npuDevices[0] }, null);
                _session = new InferenceSession(modelPath, options);
                ActiveBackendName = "DirectML (NPU)";
                return;
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("GetEpDevices hatası: {0}", ex.Message);
        }

        try
        {
            var options = CreateSessionOptions();
            options.AppendExecutionProvider_OpenVINO("NPU");
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = "OpenVINO (NPU)";
            return;
        }
        catch (Exception openvinoEx)
        {
            AppLogger.Warn("OpenVINO NPU başarısız: {0}", openvinoEx.Message);
        }

        try
        {
            var options = CreateSessionOptions();
            options.AppendExecutionProvider_DML(0);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = "DirectML (Adapter 0)";
            return;
        }
        catch (Exception dmlEx)
        {
            AppLogger.Warn("DirectML NPU başarısız: {0}", dmlEx.Message);
        }

        LoadOnCpu(modelPath);
    }

    private void LoadOnGpu(DeviceEnumerator.DeviceInfo device, string modelPath)
    {
        int adapterIndex = Math.Max(0, device.DxgiIndex);
        AppLogger.Info("GPU model yükleme deneniyor: {0} (DXGI Index: {1})", device.Name, adapterIndex);

        try
        {
            var options = CreateSessionOptions();
            options.AppendExecutionProvider_DML(adapterIndex);
            _session = new InferenceSession(modelPath, options);
            ActiveBackendName = $"DirectML (GPU #{adapterIndex})";
            return;
        }
        catch (Exception dmlEx)
        {
            AppLogger.Warn("DirectML GPU başarısız: {0}", dmlEx.Message);
        }

        LoadOnCpu(modelPath);
    }

    private static SessionOptions CreateSessionOptions()
    {
        return new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = false
        };
    }

    public void LoadModel(string modelPath, int gpuDeviceId = 0)
    {
        var devices = DeviceEnumerator.EnumerateDevices();
        var device = devices.FirstOrDefault(d => d.DxgiIndex == gpuDeviceId)
                   ?? DeviceEnumerator.SelectBestDevice(devices)!;
        LoadModel(device, modelPath, "DirectML");
    }

    public (int TileSize, int TilePad) GetOptimalTileConfig(bool isVideo = false)
    {
        var cached = isVideo ? _lockedVideoTileConfig : _lockedImageTileConfig;
        if (cached.HasValue && !_runtimeMaxTileCap.HasValue)
            return cached.Value;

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

        var cfg = cached ?? ModelEngine.GetOptimalTileConfig(
            _currentDevice,
            _modelSpec,
            isVideo,
            AdvancedOptionsForm.TileProcessing,
            availVramMb);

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

        if (isVideo)
            return UpscaleRgbTiledCore(source, scaleFactor, tileSize, tilePad, progress, cancellationToken, isVideo: true);

        bool hasAlpha = ModelEngine.TryPrepareAlphaSafe(source, out Bitmap workSource, out Bitmap? alphaMask);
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
                return ModelEngine.ComposeAlphaResult(upscaledRgbFast, alphaMask, upscaledRgbFast.Width, upscaledRgbFast.Height);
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
            return ModelEngine.ComposeAlphaResult(upscaledRgb, upscaledAlpha, upscaledRgb.Width, upscaledRgb.Height);
        }
        finally
        {
            alphaMask?.Dispose();
            if (hasAlpha && !ReferenceEquals(workSource, source))
                workSource.Dispose();
        }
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
            UpscaleRawTiledCore(
                rgba32In, width, height, tileSize, tilePad, cancellationToken,
                commitTile: (job, results) =>
                {
                    var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                    ModelEngine.WriteTensorToRgba64(
                        outputValue, _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale);
                });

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
            UpscaleRawTiledCore(
                rgba32In, width, height, tileSize, tilePad, cancellationToken,
                commitTile: (job, results) =>
                {
                    var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                    ModelEngine.WriteTensorToRgba32(
                        outputValue, _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale);
                });

            if (needResize)
                ModelEngine.ResizeRgba32Bilinear(workBuf, rawW, rawH, rgba32Out, targetW, targetH);
        }
        finally
        {
            if (needResize)
                System.Buffers.ArrayPool<byte>.Shared.Return(workBuf);
        }
    }

    private void UpscaleRawTiledCore(
        byte[] rgba32In,
        int width,
        int height,
        int tileSize,
        int tilePad,
        CancellationToken cancellationToken,
        Action<TileJob, IDisposableReadOnlyCollection<DisposableNamedOnnxValue>> commitTile,
        IProgress<(int currentTile, int totalTiles)>? progress = null,
        bool isVideo = true,
        int retryDepth = 0)
    {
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

        int tilesX = (int)Math.Ceiling((double)width / tileSize);
        int tilesY = (int)Math.Ceiling((double)height / tileSize);
        int totalTiles = tilesX * tilesY;

        int uniformSpanX = Math.Min(width, tileSize + 2 * tilePad);
        int uniformSpanY = Math.Min(height, tileSize + 2 * tilePad);
        int uniformAlignedW = _modelSpec.FixedWidth ?? (((uniformSpanX + align - 1) / align) * align);
        int uniformAlignedH = _modelSpec.FixedHeight ?? (((uniformSpanY + align - 1) / align) * align);

        TileJob PrepareRawTile(int index)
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

            var inputs = ModelEngine.BuildPooledInputTensorsFromRgba32(
                rgba32In, width, height, padStartX, padStartY, cropW, cropH, alignedW, alignedH, _modelSpec,
                out float[]? rentedFp32, out Float16[]? rentedFp16);
            return new TileJob(
                inputStartX, inputStartY, inputEndX, inputEndY,
                padStartX, padStartY, cropW, cropH, alignedW, alignedH,
                inputs, rentedFp32, rentedFp16);
        }

        IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? prevResults = null;
        TileJob? prevJob = null;
        TileJob? currJob = null;
        using var vramSampler = isDgpu ? new DeviceEnumerator.DxgiVramSampler(dxgiIndex) : null;
        try
        {
            currJob = totalTiles > 0 ? PrepareRawTile(0) : null;
            DeviceEnumerator.DedicatedVramStatus? baselineVram = vramSampler?.Sample();

            for (int i = 0; i < totalTiles; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                Task<TileJob?>? nextPrepTask = (i + 1 < totalTiles)
                    ? CpuTopologyScheduler.RunOnEngineAsync(() => (TileJob?)PrepareRawTile(i + 1), cancellationToken)
                    : null;

                Task? prevCommitTask = null;
                if (prevResults != null && prevJob != null)
                {
                    var capRes = prevResults;
                    var capJob = prevJob;
                    prevResults = null;
                    prevJob = null;
                    prevCommitTask = CpuTopologyScheduler.RunOnEngineAsync(() =>
                    {
                        try { commitTile(capJob, capRes); }
                        finally { capRes.Dispose(); }
                    });
                }

                IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? currResults = null;
                bool vramPressure = false;
                try
                {
                    currResults = _session!.Run(currJob!.Inputs);
                }
                catch (Exception ex) when (isDgpu && IsGpuMemoryException(ex))
                {
                    vramPressure = true;
                    AppLogger.Warn("DirectML bellek sınırı yakalandı (Tile={0}x{0}): {1}", tileSize, ex.Message);
                }

                // Return the input tensor buffer to the pool as soon as inference finishes (eliminates LOH GC pauses)
                currJob?.ReturnPooledInputs();

                if (!vramPressure && vramSampler != null && (i == 0 || (i & 15) == 0))
                {
                    var vramAfter = vramSampler.Sample();
                    if (vramAfter.HasValue && baselineVram.HasValue &&
                        vramAfter.Value.NonLocalUsageMb > baselineVram.Value.NonLocalUsageMb + 384 &&
                        tileSize > minSafeTile)
                    {
                        vramPressure = true;
                    }
                }

                if (vramPressure)
                {
                    if (!_modelSpec.FixedWidth.HasValue && tileSize > minSafeTile && retryDepth < 5)
                    {
                        if (nextPrepTask != null)
                        {
                            try { nextPrepTask.GetAwaiter().GetResult()?.ReturnPooledInputs(); } catch { }
                        }
                        if (prevCommitTask != null) { try { prevCommitTask.GetAwaiter().GetResult(); } catch { } }
                        currResults?.Dispose();
                        int step = Math.Max(align * 2, ((int)(tileSize * 0.12) / align) * align);
                        int shrunk = Math.Max(minSafeTile, ((tileSize - step) / align) * align);
                        if (shrunk >= tileSize) shrunk = Math.Max(minSafeTile, tileSize - align);
                        int shrunkPad = Math.Min(tilePad, Math.Max(8, shrunk / 8));
                        _runtimeMaxTileCap = shrunk;
                        if (isVideo) _lockedVideoTileConfig = (shrunk, shrunkPad);
                        else _lockedImageTileConfig = (shrunk, shrunkPad);
                        UpscaleRawTiledCore(rgba32In, width, height, shrunk, shrunkPad, cancellationToken, commitTile, progress, isVideo, retryDepth + 1);
                        return;
                    }
                    if (currResults == null)
                        throw new OutOfMemoryException("GPU belleği minimum karo boyutunda da yetersiz kaldı.");
                }

                if (prevCommitTask != null)
                    prevCommitTask.GetAwaiter().GetResult();

                prevJob = currJob;
                prevResults = currResults;
                currJob = nextPrepTask != null ? nextPrepTask.GetAwaiter().GetResult() : null;
                progress?.Report((i + 1, totalTiles));
            }

            if (prevResults != null && prevJob != null)
            {
                try { commitTile(prevJob, prevResults); }
                finally { prevResults.Dispose(); prevResults = null; }
            }
        }
        finally
        {
            currJob?.ReturnPooledInputs();
            prevJob?.ReturnPooledInputs();
            prevResults?.Dispose();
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
        byte[]? resizedBuf = null;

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
                Parallel.For(0, height, CpuTopologyScheduler.EngineParallelOptions, row =>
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

            UpscaleRawTiledCore(
                rgba32In, width, height, tileSize, tilePad, cancellationToken,
                commitTile: (job, results) =>
                {
                    var outputValue = results.First(r => r.Name == _modelSpec.OutputName);
                    ModelEngine.WriteTensorToRgba32(
                        outputValue, _modelSpec, workBuf, rawW, rawH,
                        (job.InputStartX - job.PadStartX) * modelScale,
                        (job.InputStartY - job.PadStartY) * modelScale,
                        job.InputStartX * modelScale,
                        job.InputStartY * modelScale,
                        (job.InputEndX - job.InputStartX) * modelScale,
                        (job.InputEndY - job.InputStartY) * modelScale);
                },
                progress: progress,
                isVideo: isVideo);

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
                Parallel.For(0, targetH, CpuTopologyScheduler.EngineParallelOptions, row =>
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
                        AppLogger.Warn("VRAM taşma koruması: Karo boyutu {0}x{0} -> {1}x{1} (align={2}) düşürülerek devam ediliyor.", tileSize, shrunk, align);

                        rawUpscaled.Dispose();
                        rawUpscaled = null!;
                        GC.Collect(0);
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
        _currentDevice = null;
        ActiveBackendName = "None";
        AppLogger.Info("Oturum kapatıldı: VRAM ve model belleği serbest bırakıldı.");
    }

    private void DisposeSession()
    {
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
