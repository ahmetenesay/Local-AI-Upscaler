using System.Runtime.InteropServices;
#if !WIN_ARM64
using Intel.ML.OnnxRuntime.EP.OpenVINO;
#endif
using Microsoft.ML.OnnxRuntime;

namespace LocalAIUpscaler;

/// <summary>
/// Reads actual devices and their information seen by OpenVINO via the OpenVINO C API (openvino_c.dll)
/// when available. Returns an empty list on error (the application does not crash).
/// </summary>
public static class OpenVinoInterop
{
    public sealed record OvDevice(string Id, string FullName, string DeviceType, long TotalMemoryBytes);

    [StructLayout(LayoutKind.Sequential)]
    private struct OvAvailableDevices
    {
        public IntPtr Devices; // char**
        public UIntPtr Size;
    }

    private const string Dll = "openvino_c";

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern int ov_core_create(out IntPtr core);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern void ov_core_free(IntPtr core);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern int ov_core_get_available_devices(IntPtr core, out OvAvailableDevices devices);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern void ov_available_devices_free(ref OvAvailableDevices devices);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern int ov_core_get_property(IntPtr core, [MarshalAs(UnmanagedType.LPStr)] string device,
        [MarshalAs(UnmanagedType.LPStr)] string key, out IntPtr value);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    private static extern void ov_free(IntPtr ptr);

    private static string? GetProp(IntPtr core, string device, string key)
    {
        try
        {
            if (ov_core_get_property(core, device, key, out var p) != 0 || p == IntPtr.Zero)
                return null;
            var s = Marshal.PtrToStringAnsi(p);
            ov_free(p);
            return s;
        }
        catch { return null; }
    }

    public static List<OvDevice> EnumerateDevices()
    {
        var result = new List<OvDevice>();
        IntPtr core = IntPtr.Zero;
        try
        {
            if (ov_core_create(out core) != 0 || core == IntPtr.Zero)
                return result;
            if (ov_core_get_available_devices(core, out var devs) != 0)
                return result;

            try
            {
                int n = (int)devs.Size;
                for (int i = 0; i < n; i++)
                {
                    var strPtr = Marshal.ReadIntPtr(devs.Devices, i * IntPtr.Size);
                    var id = Marshal.PtrToStringAnsi(strPtr);
                    if (string.IsNullOrEmpty(id)) continue;

                    string name = GetProp(core, id, "FULL_DEVICE_NAME") ?? id;
                    string type = GetProp(core, id, "DEVICE_TYPE") ?? "";
                    string memKey = id.StartsWith("NPU", StringComparison.OrdinalIgnoreCase) ? "NPU_DEVICE_TOTAL_MEM_SIZE"
                                  : id.StartsWith("GPU", StringComparison.OrdinalIgnoreCase) ? "GPU_DEVICE_TOTAL_MEM_SIZE" : "";
                    long mem = 0;
                    if (memKey.Length > 0 && long.TryParse(GetProp(core, id, memKey), out var m))
                        mem = m;

                    result.Add(new OvDevice(id, name.Trim(), type, mem));
                }
            }
            finally
            {
                ov_available_devices_free(ref devs);
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("OpenVINO C API cihaz sorgusu atlandı (Plugin EP kullanılacak): {0}", ex.Message);
        }
        finally
        {
            if (core != IntPtr.Zero) ov_core_free(core);
        }
        return result;
    }
}

/// <summary>
/// Thread-safe manager for the Intel.ML.OnnxRuntime.EP.OpenVINO (1.9.0+) dynamic Plugin EP.
/// Registers the OpenVINO EP library once per process into OrtEnv.Instance() and selects the exact
/// OrtEpDevice for Intel CPU, Intel iGPU, Intel dGPU, or Intel AI Boost NPU.
/// </summary>
public static class OpenVinoEpManager
{
#if WIN_ARM64
    public static bool EnsureRegistered(out string? error)
    {
        error = "OpenVINO Plugin EP yalnızca Windows x64 üzerinde desteklenir (WoA'da QNN kullanılır).";
        return false;
    }
    public static IReadOnlyList<OrtEpDevice> GetOpenVinoEpDevices() => Array.Empty<OrtEpDevice>();
    public static bool TryAppendOpenVinoProvider(
        SessionOptions options,
        DeviceEnumerator.DeviceInfo device,
        out string resolvedLabel,
        out string? error,
        bool forceFp32 = false)
    {
        resolvedLabel = "OpenVINO";
        error = "OpenVINO Plugin EP yalnızca Windows x64 üzerinde desteklenir (WoA'da QNN kullanılır).";
        return false;
    }
#else
    private const string RegistrationName = "openvino_ep_registration";
    private static readonly object SyncLock = new();
    private static bool _registered;
    private static string? _registrationError;

    public static bool EnsureRegistered(out string? error)
    {
        lock (SyncLock)
        {
            if (_registered)
            {
                error = null;
                return true;
            }

            try
            {
                string libPath = OpenVINOEp.GetLibraryPath();
                if (string.IsNullOrWhiteSpace(libPath) || !File.Exists(libPath))
                {
                    _registrationError = $"OpenVINO Plugin EP kütüphanesi bulunamadı: '{libPath}'";
                    AppLogger.Warn(_registrationError);
                    error = _registrationError;
                    return false;
                }

                var env = OrtEnv.Instance();
                try
                {
                    env.RegisterExecutionProviderLibrary(RegistrationName, libPath);
                }
                catch (OnnxRuntimeException ortEx) when (
                    ortEx.Message.Contains("already registered", StringComparison.OrdinalIgnoreCase))
                {
                    // Already registered earlier in this process — safe to continue.
                }

                _registered = true;
                _registrationError = null;
                AppLogger.Info("✓ OpenVINO Plugin EP kaydedildi: {0} (EP: {1})", libPath, OpenVINOEp.GetEpName());

                var epDevs = GetOpenVinoEpDevicesCore(env);
                foreach (var d in epDevs)
                {
                    AppLogger.Info(
                        "  • OpenVINO OrtEpDevice: Type={0}, Vendor={1} (0x{2:X4}), DeviceId=0x{3:X4}, EpName={4}",
                        d.HardwareDevice.Type,
                        d.HardwareDevice.Vendor,
                        d.HardwareDevice.VendorId,
                        d.HardwareDevice.DeviceId,
                        d.EpName);
                }

                error = null;
                return true;
            }
            catch (Exception ex)
            {
                _registrationError = ex.Message;
                AppLogger.Warn("OpenVINO Plugin EP kaydı başarısız: {0}", ex.Message);
                error = _registrationError;
                return false;
            }
        }
    }

    private static List<OrtEpDevice> GetOpenVinoEpDevicesCore(OrtEnv env)
    {
        string targetEpName = OpenVINOEp.GetEpName();
        return env.GetEpDevices()
            .Where(d => string.Equals(d.EpName, targetEpName, StringComparison.OrdinalIgnoreCase))
            .ToList();
    }

    public static IReadOnlyList<OrtEpDevice> GetOpenVinoEpDevices()
    {
        if (!EnsureRegistered(out _))
            return Array.Empty<OrtEpDevice>();

        try
        {
            return GetOpenVinoEpDevicesCore(OrtEnv.Instance());
        }
        catch (Exception ex)
        {
            AppLogger.Warn("OpenVINO OrtEpDevice listesi alınamadı: {0}", ex.Message);
            return Array.Empty<OrtEpDevice>();
        }
    }

    public static bool TryAppendOpenVinoProvider(
        SessionOptions options,
        DeviceEnumerator.DeviceInfo device,
        out string resolvedLabel,
        out string? error,
        bool forceFp32 = false)
    {
        resolvedLabel = "OpenVINO";
        if (!EnsureRegistered(out error))
            return false;

        try
        {
            var env = OrtEnv.Instance();
            var ovDevices = GetOpenVinoEpDevicesCore(env);
            if (ovDevices.Count == 0)
            {
                error = "OpenVINO Plugin EP kayıtlı ancak uyumlu OrtEpDevice bulunamadı.";
                return false;
            }

            OrtHardwareDeviceType desiredType = ResolveTargetHardwareType(device);
            var matched = MatchEpDevice(ovDevices, desiredType, device);
            if (matched == null)
            {
                error = $"OpenVINO Plugin EP içinde '{desiredType}' ({device.Name}) cihazı bulunamadı.";
                return false;
            }

            var providerOptions = new Dictionary<string, string>();
            if (forceFp32)
            {
                // Prevents Intel GPU OpenVINO default f16 downcast from overflowing transformer models to NaN
                providerOptions["precision"] = "FP32";
            }
            options.AppendExecutionProvider(env, new[] { matched }, providerOptions);

            string shortTag = desiredType switch
            {
                OrtHardwareDeviceType.NPU => "NPU",
                OrtHardwareDeviceType.CPU => "CPU",
                OrtHardwareDeviceType.GPU => !string.IsNullOrEmpty(device.OvDeviceId)
                    ? device.OvDeviceId
                    : (device.DeviceType == DeviceEnumerator.DeviceType.dGPU ? "dGPU" : "iGPU"),
                _ => desiredType.ToString()
            };

            resolvedLabel = forceFp32 ? $"OpenVINO ({shortTag} • FP32)" : $"OpenVINO ({shortTag})";
            error = null;
            AppLogger.Info(
                "✓ OpenVINO Plugin EP eklendi: {0} -> Type={1}, Vendor={2} (0x{3:X4}), DeviceId=0x{4:X4}",
                resolvedLabel,
                matched.HardwareDevice.Type,
                matched.HardwareDevice.Vendor,
                matched.HardwareDevice.VendorId,
                matched.HardwareDevice.DeviceId);
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static OrtHardwareDeviceType ResolveTargetHardwareType(DeviceEnumerator.DeviceInfo device)
    {
        if (!string.IsNullOrWhiteSpace(device.OvDeviceId))
        {
            var up = device.OvDeviceId.ToUpperInvariant();
            if (up.StartsWith("NPU")) return OrtHardwareDeviceType.NPU;
            if (up.StartsWith("CPU")) return OrtHardwareDeviceType.CPU;
            if (up.StartsWith("GPU")) return OrtHardwareDeviceType.GPU;
        }

        return device.DeviceType switch
        {
            DeviceEnumerator.DeviceType.NPU => OrtHardwareDeviceType.NPU,
            DeviceEnumerator.DeviceType.CPU => OrtHardwareDeviceType.CPU,
            _ => OrtHardwareDeviceType.GPU
        };
    }

    private static OrtEpDevice? MatchEpDevice(
        List<OrtEpDevice> ovDevices,
        OrtHardwareDeviceType desiredType,
        DeviceEnumerator.DeviceInfo device)
    {
        var candidates = ovDevices
            .Where(d => d.HardwareDevice.Type == desiredType)
            .ToList();

        if (candidates.Count == 0)
            return null;

        if (candidates.Count == 1)
            return candidates[0];

        // Multiple devices of the same type (e.g., Intel iGPU + Intel Arc dGPU):
        // 1. Exact PCI DeviceId match
        if (device.DeviceId > 0)
        {
            var byDevId = candidates.FirstOrDefault(d => d.HardwareDevice.DeviceId == (uint)device.DeviceId);
            if (byDevId != null)
                return byDevId;
        }

        // 2. Explicit OpenVINO GPU index (GPU.0 / GPU.1)
        if (!string.IsNullOrWhiteSpace(device.OvDeviceId) &&
            device.OvDeviceId.StartsWith("GPU.", StringComparison.OrdinalIgnoreCase) &&
            int.TryParse(device.OvDeviceId.AsSpan(4), out int gpuIdx) &&
            gpuIdx >= 0 && gpuIdx < candidates.Count)
        {
            return candidates[gpuIdx];
        }

        // 3. Prefer Intel vendor (0x8086) for OpenVINO GPU/NPU
        var intelCandidate = candidates.FirstOrDefault(d => d.HardwareDevice.VendorId == 0x8086u);
        return intelCandidate ?? candidates[0];
    }
#endif
}
