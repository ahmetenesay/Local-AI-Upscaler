using System.Runtime.InteropServices;

namespace LocalAIUpscaler;

/// <summary>
/// Reads actual devices and their information seen by OpenVINO via the OpenVINO C API (openvino_c.dll).
/// Returns an empty list on error (the application does not crash).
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
            AppLogger.Warn("OpenVINO cihaz sorgusu başarısız: {0}", ex.Message);
        }
        finally
        {
            if (core != IntPtr.Zero) ov_core_free(core);
        }
        return result;
    }
}
