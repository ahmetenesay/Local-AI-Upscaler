using System.Management;
using System.Text.RegularExpressions;
using Vortice.DXGI;

namespace LocalAIUpscaler;

/// <summary>
/// Device enumeration: DXGI (GPU) + WMI (NPU) hybrid approach.
/// 
/// 1. Enumerates GPUs via DXGI (dGPU and iGPU)
/// 2. Detects NPUs via WMI (Win32_PnPEntity)
/// 3. Gets CPU name and system RAM via WMI, and adds CPU as a real device
/// 
/// Important: DXCore API (CreateAdapterListByWorkload) was tested, but it does not classify
/// Intel AI Boost NPU as an NPU — it returns GPUs in the NPU list.
/// Therefore, WMI is used as the reliable method for NPU detection.
/// 
/// DirectML 1.13.1+ supports NPU (Intel AI Boost, developer preview).
/// </summary>
public static class DeviceEnumerator
{
    public record DeviceInfo
    {
        /// <summary>
        /// DXGI adapter index — used for DirectML AppendExecutionProvider_DML.
        /// -2 for NPUs (not present in DXGI).
        /// </summary>
        public int DxgiIndex { get; init; }
        public string Name { get; init; } = string.Empty;
        public int VendorId { get; init; }
        public int DeviceId { get; init; }
        public int Revision { get; init; }

        /// <summary>OpenVINO device ID (CPU / GPU.0 / NPU). Empty for DirectML devices.</summary>
        public string OvDeviceId { get; init; } = string.Empty;

        public string VendorName => VendorId switch
        {
            0x10DE => "NVIDIA",
            0x1002 => "AMD",
            0x8086 => "Intel",
            0x5143 or 0x4D4F => "Qualcomm",
            0x1414 => "Microsoft",
            _ => "Bilinmiyor"
        };

        /// <summary>
        /// Dedicated video memory (bytes). 0 for NPUs.
        /// </summary>
        public long DedicatedVideoMemoryBytes { get; init; }

        /// <summary>
        /// Shared system memory (bytes).
        /// </summary>
        public long SharedSystemMemoryBytes { get; init; }

        public DeviceType DeviceType { get; init; }
        public bool IsSoftwareRenderer { get; init; }
        
        /// <summary>
        /// Is this device supported by DirectML?
        /// NPUs are supported with DirectML 1.13.1+ (developer preview, limited model compatibility).
        /// </summary>
        public bool SupportsDirectML { get; init; }

        public long DedicatedVideoMemoryMb => DedicatedVideoMemoryBytes / (1024 * 1024);
        public long SharedSystemMemoryMb => SharedSystemMemoryBytes / (1024 * 1024);

        public string DisplayName
        {
            get
            {
                var typeLabel = DeviceType switch
                {
                    DeviceType.dGPU => "dGPU",
                    DeviceType.iGPU => "iGPU",
                    DeviceType.NPU => "NPU",
                    DeviceType.CPU => "CPU",
                    _ => "Diğer"
                };

                static string Gb(long mb) => $"{mb / 1024.0:0.#} GB";

                string memoryInfo = DeviceType switch
                {
                    // iGPU: since dedicated memory is small, shared system memory is displayed
                    DeviceType.iGPU => SharedSystemMemoryMb > 0
                        ? $"{Gb(SharedSystemMemoryMb)} Shared"
                        : (DedicatedVideoMemoryMb > 0 ? $"{Gb(DedicatedVideoMemoryMb)} VRAM" : "Bellek bilgisi yok"),
                    DeviceType.NPU => SharedSystemMemoryMb > 0 ? $"{Gb(SharedSystemMemoryMb)} Shared" : "Shared",
                    DeviceType.CPU => SharedSystemMemoryMb > 0 ? $"{Gb(SharedSystemMemoryMb)} RAM" : "RAM",
                    _ => DedicatedVideoMemoryMb > 0
                        ? $"{Gb(DedicatedVideoMemoryMb)} VRAM"
                        : (SharedSystemMemoryMb > 0 ? $"{Gb(SharedSystemMemoryMb)} Shared" : "Bellek bilgisi yok")
                };

                // Add preview badge only for NPU in DirectML mode (NPU is fully supported in OpenVINO)
                var directMlBadge = (DeviceType == DeviceType.NPU && SupportsDirectML && string.IsNullOrEmpty(OvDeviceId))
                    ? " (DirectML preview)"
                    : "";

                return $"[{typeLabel}] {Name} — {memoryInfo}{directMlBadge}";
            }
        }

        public int SortPriority => DeviceType switch
        {
            DeviceType.dGPU => 0,
            DeviceType.iGPU => 1,
            DeviceType.NPU => 2,
            DeviceType.CPU => 3,
            _ => 4
        };
    }

    public enum DeviceType
    {
        dGPU,
        iGPU,
        NPU,
        CPU,
        Unknown
    }

    public static List<DeviceInfo> EnumerateDevices()
    {
        AppLogger.Section("Cihaz Enumarasyonu");
        var devices = new List<DeviceInfo>();

        // 1. Enumerate GPUs via DXGI
        AppLogger.Info("DXGI GPU enumarasyonu başlatılıyor...");
        try
        {
            using IDXGIFactory2 factory = DXGI.CreateDXGIFactory1<IDXGIFactory2>();
            IDXGIFactory6? factory6 = factory.QueryInterfaceOrNull<IDXGIFactory6>();

            uint index = 0;
            var method = factory6 != null ? "IDXGIFactory6 (HighPerformance)" : "IDXGIFactory1";
            AppLogger.Debug("Kullanılan DXGI metodu: {0}", method);

            Action<AdapterDescription1, uint> AddAdapter = (desc, idx) =>
            {
                if ((desc.Flags & AdapterFlags.Software) != AdapterFlags.None)
                {
                    AppLogger.Debug("Yazılım renderer atlandı: {0}", desc.Description.Trim());
                    return;
                }

                var dedicatedMem = (long)(ulong)desc.DedicatedVideoMemory;
                var sharedMem = (long)(ulong)desc.SharedSystemMemory;

                var deviceType = ClassifyDevice(
                    (int)desc.VendorId,
                    desc.Description,
                    dedicatedMem,
                    sharedMem);

                var device = new DeviceInfo
                {
                    DxgiIndex = (int)idx,
                    Name = desc.Description.Trim(),
                    VendorId = (int)desc.VendorId,
                    DeviceId = (int)desc.DeviceId,
                    Revision = (int)desc.Revision,
                    DedicatedVideoMemoryBytes = dedicatedMem,
                    SharedSystemMemoryBytes = sharedMem,
                    DeviceType = deviceType,
                    IsSoftwareRenderer = false,
                    SupportsDirectML = true
                };

                devices.Add(device);
                AppLogger.Info("✓ DXGI cihaz bulundu: {0}", device.DisplayName);
            };

            if (factory6 != null)
            {
                while (factory6.EnumAdapterByGpuPreference(index, GpuPreference.HighPerformance, out IDXGIAdapter1? adapter).Success)
                {
                    if (adapter != null)
                    {
                        try
                        {
                            AdapterDescription1 desc = adapter.Description1;
                            adapter.Dispose();
                            AddAdapter(desc, index);
                        }
                        catch (Exception adapterEx)
                        {
                            AppLogger.Warn("DXGI adapter {0} işlenirken hata: {1}", index, adapterEx.Message);
                        }
                        finally
                        {
                            index++;
                        }
                    }
                    else
                    {
                        index++;
                    }
                }

                factory6.Dispose();
            }
            else
            {
                while (factory.EnumAdapters1(index, out IDXGIAdapter1? adapter).Success)
                {
                    if (adapter != null)
                    {
                        try
                        {
                            AdapterDescription1 desc = adapter.Description1;
                            adapter.Dispose();
                            AddAdapter(desc, index);
                        }
                        catch (Exception adapterEx)
                        {
                            AppLogger.Warn("DXGI adapter {0} işlenirken hata: {1}", index, adapterEx.Message);
                        }
                        finally
                        {
                            index++;
                        }
                    }
                    else
                    {
                        index++;
                    }
                }
            }

            AppLogger.Info("DXGI enumarasyonu tamamlandı: {0} GPU bulundu", devices.Count);
        }
        catch (Exception ex)
        {
            AppLogger.Error("DXGI cihaz enumarasyonu başarısız: {0}", ex.Message);
        }

        // 2. Detect NPUs via WMI
        EnumerateNpuViaWmi(devices);

        // 3. CPU (both DirectML and OpenVINO have real CPU support)
        var (cpuName, totalRamBytes) = GetCpuAndRamViaWmi();
        devices.Add(new DeviceInfo
        {
            DxgiIndex = -1,
            Name = cpuName,
            VendorId = cpuName.Contains("Intel", StringComparison.OrdinalIgnoreCase) ? 0x8086
                     : cpuName.Contains("AMD", StringComparison.OrdinalIgnoreCase) ? 0x1002 : 0,
            SharedSystemMemoryBytes = totalRamBytes,
            DeviceType = DeviceType.CPU,
            IsSoftwareRenderer = false,
            SupportsDirectML = true
        });
        AppLogger.Info("✓ CPU eklendi: {0} ({1} MB RAM)", cpuName, totalRamBytes / (1024 * 1024));

        // NPUs share system memory (Windows default sharing limit: half of total RAM)
        for (int i = 0; i < devices.Count; i++)
        {
            if (devices[i].DeviceType == DeviceType.NPU && devices[i].SharedSystemMemoryBytes == 0 && totalRamBytes > 0)
                devices[i] = devices[i] with { SharedSystemMemoryBytes = totalRamBytes / 2 };
        }

        // Sort by device type: dGPU > iGPU > NPU > CPU
        devices.Sort((a, b) => a.SortPriority.CompareTo(b.SortPriority));

        AppLogger.Info("Toplam cihaz sayısı: {0}", devices.Count);
        return devices;
    }

    /// <summary>
    /// Gets CPU name (Win32_Processor) and total system RAM (Win32_ComputerSystem) via WMI.
    /// </summary>
    private static (string Name, long TotalRamBytes) GetCpuAndRamViaWmi()
    {
        string name = "CPU";
        long ram = 0;
        try
        {
            using var cpuSearcher = new ManagementObjectSearcher("SELECT Name FROM Win32_Processor");
            foreach (ManagementObject obj in cpuSearcher.Get())
            {
                var n = obj["Name"]?.ToString()?.Trim();
                if (!string.IsNullOrEmpty(n))
                {
                    name = System.Text.RegularExpressions.Regex.Replace(n, @"\s+", " ");
                    break;
                }
            }
            using var ramSearcher = new ManagementObjectSearcher("SELECT TotalPhysicalMemory FROM Win32_ComputerSystem");
            foreach (ManagementObject obj in ramSearcher.Get())
            {
                if (obj["TotalPhysicalMemory"] != null)
                {
                    ram = Convert.ToInt64(obj["TotalPhysicalMemory"]);
                    break;
                }
            }
        }
        catch (Exception ex)
        {
            AppLogger.Warn("WMI CPU/RAM bilgisi alınamadı: {0}", ex.Message);
        }
        return (name, ram);
    }

    /// <summary>
    /// Detects NPU devices using WMI (Win32_PnPEntity).
    /// 
    /// Important: DXCore API (CreateAdapterListByWorkload) was tested, but it does not classify
    /// Intel AI Boost NPU as an NPU — it returns GPUs in the NPU list.
    /// Therefore, WMI is used as the primary method for NPU detection.
    /// 
    /// WMI provides limited info: only name, vendor ID, and device ID.
    /// VRAM and shared memory info cannot be retrieved from WMI.
    /// </summary>
    private static void EnumerateNpuViaWmi(List<DeviceInfo> devices)
    {
        AppLogger.Info("WMI NPU enumarasyonu başlatılıyor...");
        try
        {
            // NPU keywords (Intel AI Boost, AMD Ryzen AI/XDNA/IPU, Qualcomm Hexagon)
            var npuKeywords = new[] { "NPU", "AI Boost", "Neural", "XDNA", "Ryzen AI", "AMD IPU", "Neural Processing" };

            using var searcher = new ManagementObjectSearcher(
                "SELECT Name, DeviceID, Manufacturer FROM Win32_PnPEntity");

            int npuCount = 0;
            foreach (ManagementObject obj in searcher.Get())
            {
                var name = obj["Name"]?.ToString()?.Trim() ?? string.Empty;
                if (string.IsNullOrEmpty(name))
                    continue;

                // Contains NPU keyword?
                if (!npuKeywords.Any(kw => name.Contains(kw, StringComparison.OrdinalIgnoreCase)))
                    continue;

                // Extract Vendor ID from DeviceID
                var deviceId = obj["DeviceID"]?.ToString() ?? string.Empty;
                var vendorId = 0;
                var deviceDevId = 0;

                if (deviceId.Contains("VEN_"))
                {
                    var venMatch = System.Text.RegularExpressions.Regex.Match(deviceId, "VEN_([0-9A-Fa-f]{4})");
                    var devMatch = System.Text.RegularExpressions.Regex.Match(deviceId, "DEV_([0-9A-Fa-f]{4})");

                    if (venMatch.Success)
                        vendorId = Convert.ToInt32(venMatch.Groups[1].Value, 16);
                    if (devMatch.Success)
                        deviceDevId = Convert.ToInt32(devMatch.Groups[1].Value, 16);
                }

                // Already added from DXGI? (unlikely, but check)
                var alreadyExists = devices.Any(d => d.Name == name && d.DeviceType == DeviceType.NPU);
                if (alreadyExists)
                    continue;

                var vendorName = vendorId switch
                {
                    0x8086 => "Intel",
                    0x1002 => "AMD",
                    0x1414 => "Microsoft",
                    _ => "Bilinmiyor"
                };

                // WMI: If a record matching the NPU name exists on Win32_VideoController, get AdapterRAM
                long realSharedMem = 0;
                long realDedicatedMem = 0;
                try
                {
                    using var vcSearcher = new ManagementObjectSearcher("SELECT Name, AdapterRAM FROM Win32_VideoController");
                    foreach (ManagementObject vc in vcSearcher.Get())
                    {
                        var vcName = vc["Name"]?.ToString() ?? "";
                        if (vcName.Length > 0 && (vcName.Contains(name, StringComparison.OrdinalIgnoreCase) ||
                                                  name.Contains(vcName, StringComparison.OrdinalIgnoreCase)) &&
                            vc["AdapterRAM"] is uint ram && ram > 0)
                        {
                            realSharedMem = ram;
                            break;
                        }
                    }
                }
                catch (Exception wmiEx)
                {
                    AppLogger.Warn("WMI NPU bellek sorgusu hatası: {0}", wmiEx.Message);
                }

                // If WMI provides no value, Windows shared memory rule: 50% of RAM
                if (realSharedMem == 0)
                {
                    try
                    {
                        var (_, totalRam) = GetCpuAndRamViaWmi();
                        realSharedMem = totalRam / 2; // Windows standard shared memory limit: 50% of RAM
                    }
                    catch { }
                }

                var npuDevice = new DeviceInfo
                {
                    DxgiIndex = -2, // Not in DXGI — usable with DirectML preview
                    Name = name,
                    VendorId = vendorId,
                    DeviceId = deviceDevId,
                    Revision = 0,
                    DedicatedVideoMemoryBytes = realDedicatedMem,
                    SharedSystemMemoryBytes = realSharedMem,
                    DeviceType = DeviceType.NPU,
                    IsSoftwareRenderer = false,
                    SupportsDirectML = true // DirectML 1.13.1+ supports NPU (developer preview)
                };

                devices.Add(npuDevice);
                npuCount++;
                AppLogger.Info("✓ NPU bulundu (WMI): {0} (Vendor: {1}, DeviceID: {2})", name, vendorName, deviceId);
            }

            if (npuCount == 0)
            {
                AppLogger.Debug("WMI'den NPU bulunamadı");
            }
            else
            {
                AppLogger.Info("WMI NPU enumarasyonu tamamlandı: {0} NPU bulundu", npuCount);
            }
        }
        catch (Exception ex)
        {
            AppLogger.Error("WMI NPU enumarasyonu başarısız: {0}", ex.Message);
        }
    }

    /// <summary>
    /// Determines a device's type (for GPU devices from DXGI).
    /// Priority order: 1) Vendor ID-based GPU detection, 2) VRAM-based estimation.
    /// 
    /// Note: NPU detection is now done via WMI (EnumerateNpuViaWmi).
    /// Since DXGI does not list NPUs, no NPU check is needed here.
    /// Legacy NPU detection rules have been removed.
    /// </summary>
    private static DeviceType ClassifyDevice(int vendorId, string name, long dedicatedVideoMemoryBytes, long sharedSystemMemoryBytes)
    {
        // 1. PRIORITY: Vendor ID-based GPU detection
        switch (vendorId)
        {
            case 0x10DE: // NVIDIA
                return DeviceType.dGPU;

            case 0x1002: // AMD
                if (name.Contains("Radeon Graphics", StringComparison.OrdinalIgnoreCase) ||
                    name.Contains("Radeon Vega", StringComparison.OrdinalIgnoreCase) ||
                    name.Contains("Radeon(TM) Graphics", StringComparison.OrdinalIgnoreCase))
                    return DeviceType.iGPU;
                return DeviceType.dGPU;

            case 0x5143: // Qualcomm (Adreno)
            case 0x4D4F: // Qualcomm (ACPI)
                return DeviceType.iGPU;

            case 0x8086: // Intel
                // Intel Arc dGPU (standalone cards: A750, A770, etc.)
                if (name.Contains("Arc", StringComparison.OrdinalIgnoreCase))
                    return DeviceType.dGPU;
                // Other Intel GPUs are iGPU (Iris Xe, Intel Graphics - Meteor Lake, etc.)
                return DeviceType.iGPU;

            default:
                // 2. LAST RESORT: VRAM-based estimation
                if (dedicatedVideoMemoryBytes > 4L * 1024 * 1024 * 1024)
                    return DeviceType.dGPU; // 4 GB+ VRAM → dGPU
                if (dedicatedVideoMemoryBytes > 0)
                    return DeviceType.iGPU; // Low VRAM → iGPU
                return DeviceType.Unknown;
        }
    }

    /// <summary>
    /// Lists devices seen by OpenVINO itself (CPU / GPU.x / NPU).
    /// Matched with real hardware memory info via Level Zero (ze_loader.dll) for Intel GPU/NPU.
    /// </summary>
    public static List<DeviceInfo> EnumerateOpenVinoDevices()
    {
        var list = new List<DeviceInfo>();
        var lz = LevelZeroInterop.EnumerateDevices();
        var (cpuName, totalRamBytes) = GetCpuAndRamViaWmi();

        // System shared memory pool (default: 50% of RAM or Level Zero iGPU shared size)
        long defaultSharedBytes = totalRamBytes > 0 ? totalRamBytes / 2 : 16L * 1024 * 1024 * 1024;
        var lzSharedPool = lz.FirstOrDefault(x => x.SharedBytes > 0)?.SharedBytes ?? defaultSharedBytes;

        // 1. Primary: enumerate via Intel.ML.OnnxRuntime.EP.OpenVINO Plugin EP (OrtEnv.GetEpDevices)
        var epDevices = OpenVinoEpManager.GetOpenVinoEpDevices();
        if (epDevices.Count > 0)
        {
            // Fast DXGI-only lookup for exact Intel GPU friendly names & VRAM (no WMI re-scan)
            var dxgiGpus = new List<DeviceInfo>();
            try
            {
                using var fac = DXGI.CreateDXGIFactory1<IDXGIFactory1>();
                for (uint idx = 0; fac.EnumAdapters1(idx, out IDXGIAdapter1? ad).Success; idx++)
                {
                    if (ad == null) continue;
                    using (ad)
                    {
                        var desc = ad.Description1;
                        if ((desc.Flags & AdapterFlags.Software) != AdapterFlags.None) continue;
                        long ded = (long)(ulong)desc.DedicatedVideoMemory;
                        long shr = (long)(ulong)desc.SharedSystemMemory;
                        dxgiGpus.Add(new DeviceInfo
                        {
                            DxgiIndex = (int)idx,
                            Name = desc.Description.Trim(),
                            VendorId = (int)desc.VendorId,
                            DeviceId = (int)desc.DeviceId,
                            DedicatedVideoMemoryBytes = ded,
                            SharedSystemMemoryBytes = shr,
                            DeviceType = ClassifyDevice((int)desc.VendorId, desc.Description, ded, shr)
                        });
                    }
                }
            }
            catch { }

            int gpuOrdinal = 0;
            foreach (var ep in epDevices)
            {
                var hw = ep.HardwareDevice;
                uint vendorId = hw.VendorId;
                uint deviceId = hw.DeviceId;

                if (hw.Type == Microsoft.ML.OnnxRuntime.OrtHardwareDeviceType.CPU)
                {
                    int cpuVendor = vendorId != 0 ? (int)vendorId
                        : (cpuName.Contains("Intel", StringComparison.OrdinalIgnoreCase) ? 0x8086
                        : cpuName.Contains("AMD", StringComparison.OrdinalIgnoreCase) ? 0x1002 : 0);

                    list.Add(new DeviceInfo
                    {
                        DxgiIndex = -3,
                        OvDeviceId = "CPU",
                        Name = cpuName,
                        VendorId = cpuVendor,
                        DeviceId = (int)deviceId,
                        DeviceType = DeviceType.CPU,
                        SharedSystemMemoryBytes = totalRamBytes,
                        DedicatedVideoMemoryBytes = 0,
                        SupportsDirectML = false
                    });
                    AppLogger.Info("✓ OpenVINO Plugin EP cihazı: CPU → {0} ({1} MB RAM)", cpuName, totalRamBytes / (1024 * 1024));
                }
                else if (hw.Type == Microsoft.ML.OnnxRuntime.OrtHardwareDeviceType.NPU)
                {
                    var npuLz = lz.FirstOrDefault(x => x.IsNpu)
                             ?? lz.FirstOrDefault(x => x.Name.Contains("AI Boost", StringComparison.OrdinalIgnoreCase));
                    string npuName = (npuLz != null && !string.IsNullOrWhiteSpace(npuLz.Name))
                        ? npuLz.Name
                        : "Intel(R) AI Boost NPU";
                    long sharedMem = (npuLz != null && npuLz.SharedBytes > 0) ? npuLz.SharedBytes : lzSharedPool;

                    list.Add(new DeviceInfo
                    {
                        DxgiIndex = -3,
                        OvDeviceId = "NPU",
                        Name = npuName,
                        VendorId = vendorId != 0 ? (int)vendorId : 0x8086,
                        DeviceId = (int)deviceId,
                        DeviceType = DeviceType.NPU,
                        SharedSystemMemoryBytes = sharedMem,
                        DedicatedVideoMemoryBytes = 0,
                        SupportsDirectML = false
                    });
                    AppLogger.Info("✓ OpenVINO Plugin EP cihazı: NPU → {0} ({1} MB Shared)", npuName, sharedMem / (1024 * 1024));
                }
                else if (hw.Type == Microsoft.ML.OnnxRuntime.OrtHardwareDeviceType.GPU)
                {
                    // OpenVINO GPU engine is exclusively for Intel microarchitectures (0x8086)
                    bool isIntel = vendorId == 0x8086u ||
                                   (hw.Vendor?.Contains("Intel", StringComparison.OrdinalIgnoreCase) ?? false);
                    if (!isIntel)
                    {
                        AppLogger.Debug("OpenVINO Plugin EP ön süzme: Intel dışı GPU elendi -> Vendor={0} (0x{1:X4})", hw.Vendor ?? "Unknown", vendorId);
                        continue;
                    }

                    string ovId = $"GPU.{gpuOrdinal}";
                    gpuOrdinal++;

                    // Match with DXGI or Level Zero for exact name, iGPU/dGPU class, and memory
                    var dxMatch = dxgiGpus.FirstOrDefault(g => g.VendorId == 0x8086 && deviceId != 0 && g.DeviceId == (int)deviceId)
                               ?? dxgiGpus.FirstOrDefault(g => g.VendorId == 0x8086);
                    var lzMatch = lz.FirstOrDefault(x => x.IsGpu && dxMatch != null &&
                                    x.Name.Length > 0 && dxMatch.Name.Contains(x.Name, StringComparison.OrdinalIgnoreCase))
                               ?? lz.FirstOrDefault(x => x.IsGpu);

                    string gpuName = dxMatch?.Name
                                  ?? (lzMatch != null && !string.IsNullOrWhiteSpace(lzMatch.Name) ? lzMatch.Name : $"Intel GPU ({ovId})");
                    bool isDiscrete = dxMatch != null
                        ? dxMatch.DeviceType == DeviceType.dGPU
                        : (lzMatch != null ? !lzMatch.Integrated : gpuName.Contains("Arc", StringComparison.OrdinalIgnoreCase));

                    var devType = isDiscrete ? DeviceType.dGPU : DeviceType.iGPU;
                    long dedicatedMem = dxMatch?.DedicatedVideoMemoryBytes > 0 ? dxMatch.DedicatedVideoMemoryBytes
                                      : (lzMatch?.DedicatedBytes ?? 0);
                    long sharedMem = dxMatch?.SharedSystemMemoryBytes > 0 ? dxMatch.SharedSystemMemoryBytes
                                   : (lzMatch?.SharedBytes > 0 ? lzMatch.SharedBytes : lzSharedPool);

                    list.Add(new DeviceInfo
                    {
                        DxgiIndex = dxMatch?.DxgiIndex ?? -3,
                        OvDeviceId = ovId,
                        Name = gpuName,
                        VendorId = 0x8086,
                        DeviceId = (int)deviceId,
                        DeviceType = devType,
                        DedicatedVideoMemoryBytes = dedicatedMem,
                        SharedSystemMemoryBytes = sharedMem,
                        SupportsDirectML = false
                    });

                    long reportMem = (dedicatedMem > 0 ? dedicatedMem : sharedMem) / (1024 * 1024);
                    string reportKind = dedicatedMem > 0 ? "VRAM" : "Shared";
                    AppLogger.Info("✓ OpenVINO Plugin EP cihazı: {0} → {1} ({2}, {3} MB {4})", ovId, gpuName, devType, reportMem, reportKind);
                }
            }

            if (list.Count > 0)
            {
                list.Sort((a, b) => a.SortPriority.CompareTo(b.SortPriority));
                return list;
            }
        }

        // 2. Fallback: legacy OpenVINO C API (openvino_c.dll) if Plugin EP returned nothing
        foreach (var d in OpenVinoInterop.EnumerateDevices())
        {
            var up = d.Id.ToUpperInvariant();
            bool integrated = d.DeviceType.Contains("integrated", StringComparison.OrdinalIgnoreCase);
            var type = up.StartsWith("NPU") ? DeviceType.NPU
                     : up.StartsWith("CPU") ? DeviceType.CPU
                     : up.StartsWith("GPU") ? (integrated ? DeviceType.iGPU : DeviceType.dGPU)
                     : DeviceType.Unknown;

            int vendor = (d.FullName.Contains("Intel", StringComparison.OrdinalIgnoreCase) || d.FullName.Contains("GenuineIntel", StringComparison.OrdinalIgnoreCase)) ? 0x8086
                       : d.FullName.Contains("AMD", StringComparison.OrdinalIgnoreCase) || d.FullName.Contains("Radeon", StringComparison.OrdinalIgnoreCase) ? 0x1002
                       : d.FullName.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase) ? 0x10DE : 0;

            if (type is DeviceType.iGPU or DeviceType.dGPU or DeviceType.NPU)
            {
                bool isIntel = vendor == 0x8086 ||
                               d.FullName.Contains("Intel", StringComparison.OrdinalIgnoreCase) ||
                               d.FullName.Contains("GenuineIntel", StringComparison.OrdinalIgnoreCase) ||
                               lz.Any(x => x.Name.Length > 0 && d.FullName.Contains(x.Name, StringComparison.OrdinalIgnoreCase));

                if (!isIntel)
                {
                    AppLogger.Debug("OpenVINO ön süzme: Intel dışı cihaz elendi -> {0} ({1})", d.Id, d.FullName);
                    continue;
                }
            }

            long dedicatedMem = 0;
            long sharedMem = 0;

            if (type == DeviceType.CPU)
            {
                sharedMem = totalRamBytes;
            }
            else if (type == DeviceType.NPU)
            {
                var npuLz = lz.FirstOrDefault(x => x.IsNpu)
                         ?? lz.FirstOrDefault(x => x.Name.Contains("AI Boost", StringComparison.OrdinalIgnoreCase));
                sharedMem = (npuLz != null && npuLz.SharedBytes > 0) ? npuLz.SharedBytes : lzSharedPool;
            }
            else if (type is DeviceType.iGPU or DeviceType.dGPU)
            {
                var gpuLz = lz.FirstOrDefault(x => x.IsGpu &&
                                (x.Name.Length > 0 && d.FullName.Contains(x.Name, StringComparison.OrdinalIgnoreCase) ||
                                 x.Name.Contains("Graphics", StringComparison.OrdinalIgnoreCase) && d.FullName.Contains("Graphics", StringComparison.OrdinalIgnoreCase)))
                         ?? (type == DeviceType.iGPU && vendor == 0x8086 ? lz.FirstOrDefault(x => x.IsGpu && x.Integrated) : null);

                if (gpuLz != null)
                {
                    if (gpuLz.DedicatedBytes > 0) dedicatedMem = gpuLz.DedicatedBytes;
                    if (gpuLz.SharedBytes > 0) sharedMem = gpuLz.SharedBytes;
                }

                if (dedicatedMem == 0 && sharedMem == 0)
                {
                    if (type == DeviceType.iGPU)
                        sharedMem = d.TotalMemoryBytes > 0 ? d.TotalMemoryBytes : lzSharedPool;
                    else
                        dedicatedMem = d.TotalMemoryBytes;
                }
            }

            list.Add(new DeviceInfo
            {
                DxgiIndex = -3,
                OvDeviceId = d.Id,
                Name = d.FullName,
                VendorId = vendor,
                DeviceType = type,
                SharedSystemMemoryBytes = sharedMem,
                DedicatedVideoMemoryBytes = dedicatedMem,
                SupportsDirectML = false
            });

            long reportMem = (dedicatedMem > 0 ? dedicatedMem : sharedMem) / (1024 * 1024);
            string reportKind = dedicatedMem > 0 ? "VRAM" : "Shared";
            AppLogger.Info("✓ OpenVINO cihazı: {0} → {1} ({2} MB {3})", d.Id, d.FullName, reportMem, reportKind);
        }

        // Sorting: dGPU > iGPU > NPU > CPU
        list.Sort((a, b) => a.SortPriority.CompareTo(b.SortPriority));
        return list;
    }

    public static DeviceInfo? SelectBestDevice(List<DeviceInfo> devices)
    {
        if (devices.Count == 0)
            return null;
        // Select best DirectML-supported device (dGPU > iGPU > NPU > CPU)
        // NPUs support DirectML, but developer preview — GPU prioritized
        var best = devices.FirstOrDefault(d => d.SupportsDirectML && !d.IsSoftwareRenderer)
            ?? devices[0];
        AppLogger.Info("En iyi cihaz seçildi: {0}", best?.DisplayName ?? "Yok");
        return best;
    }

    public readonly record struct DedicatedVramStatus(
        long BudgetMb,
        long CurrentUsageMb,
        long AvailableMb,
        long NonLocalUsageMb);

    /// <summary>
    /// Lightweight monitor that calls QueryVideoMemoryInfo directly in hot loops without recreating IDXGIFactory.
    /// </summary>
    public sealed class DxgiVramSampler : IDisposable
    {
        private readonly IDXGIFactory2? _factory;
        private readonly IDXGIAdapter1? _adapter;
        private readonly IDXGIAdapter3? _adapter3;

        public DxgiVramSampler(int dxgiIndex)
        {
            if (dxgiIndex < 0) return;
            try
            {
                _factory = DXGI.CreateDXGIFactory1<IDXGIFactory2>();
                using var factory6 = _factory.QueryInterfaceOrNull<IDXGIFactory6>();
                if (factory6 != null)
                {
                    if (factory6.EnumAdapterByGpuPreference((uint)dxgiIndex, GpuPreference.HighPerformance, out _adapter).Failure)
                        _adapter = null;
                }
                else
                {
                    if (_factory.EnumAdapters1((uint)dxgiIndex, out _adapter).Failure)
                        _adapter = null;
                }

                if (_adapter != null)
                    _adapter3 = _adapter.QueryInterfaceOrNull<IDXGIAdapter3>();
            }
            catch
            {
                Dispose();
            }
        }

        public DedicatedVramStatus? Sample()
        {
            if (_adapter3 == null) return null;
            try
            {
                var localInfo = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
                var nonLocalInfo = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);

                long budgetMb = (long)(localInfo.Budget / (1024UL * 1024UL));
                long usageMb = (long)(localInfo.CurrentUsage / (1024UL * 1024UL));
                long availableMb = Math.Max(0, budgetMb - usageMb);
                long nonLocalMb = (long)(nonLocalInfo.CurrentUsage / (1024UL * 1024UL));
                return new DedicatedVramStatus(budgetMb, usageMb, availableMb, nonLocalMb);
            }
            catch
            {
                return null;
            }
        }

        public void Dispose()
        {
            _adapter3?.Dispose();
            _adapter?.Dispose();
            _factory?.Dispose();
        }
    }

    /// <summary>
    /// Belirtilen DXGI GPU için Windows WDDM üzerinden anlık ayrılmış (Local) VRAM bütçesini
    /// ve paylaşımlı sistem RAM'i (NonLocal) kullanımını sorgular.
    /// </summary>
    public static DedicatedVramStatus? QueryDedicatedVramStatus(int dxgiIndex)
    {
        if (dxgiIndex < 0)
            return null;

        try
        {
            using var sampler = new DxgiVramSampler(dxgiIndex);
            return sampler.Sample();
        }
        catch (Exception ex)
        {
            AppLogger.Debug("DXGI VRAM bütçesi sorgulanamadı (Index {0}): {1}", dxgiIndex, ex.Message);
            return null;
        }
    }

    public static string GetRecommendedCodec(DeviceInfo device, bool hevc = false)
    {
        var prefix = hevc ? "hevc" : "h264";

        return device.VendorId switch
        {
            0x10DE => $"{prefix}_nvenc",
            0x1002 => $"{prefix}_amf",
            0x8086 => $"{prefix}_qsv",
            _ => hevc ? "libx265" : "libx264"
        };
    }

    public static string GetProviderName(DeviceInfo device)
    {
        return device.DeviceType switch
        {
            DeviceType.CPU => "CPU",
            DeviceType.NPU => "DirectML (NPU preview)",
            _ => "DirectML (DXGI)"
        };
    }
}
