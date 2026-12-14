using LevelZeroSharp;
using LevelZeroSharp.Native;

namespace LocalAIUpscaler;

/// <summary>
/// Reads Intel GPU/NPU hardware and memory information via oneAPI.LevelZero.NET (LevelZeroSharp).
/// </summary>
public static class LevelZeroInterop
{
    public sealed record LzDevice(
        string Name,
        int CoreType,
        bool Integrated,
        uint VendorId,
        uint DeviceId,
        long DedicatedBytes,
        long SharedBytes,
        long FreeBytes
    )
    {
        public long TotalBytes => DedicatedBytes > 0 ? DedicatedBytes : SharedBytes;
        public bool IsNpu => CoreType == (int)_ze_device_type_t.ZE_DEVICE_TYPE_VPU;
        public bool IsGpu => CoreType == (int)_ze_device_type_t.ZE_DEVICE_TYPE_GPU;
    }

    public static List<LzDevice> EnumerateDevices()
    {
        var result = new List<LzDevice>();

        try
        {
            if (!ZeRuntime.IsAvailable)
            {
                AppLogger.Debug("Level Zero loader (ze_loader.dll) sistemde bulunamadı.");
                return result;
            }

            Environment.SetEnvironmentVariable("ZES_ENABLE_SYSMAN", "1");
            ZeRuntime.Init();

            foreach (var driver in ZeRuntime.GetDrivers())
            {
                foreach (var dev in driver.GetDevices())
                {
                    var props = dev.Properties;
                    int coreType = (int)dev.DeviceType;
                    bool integrated = (props.flags & (uint)_ze_device_property_flag_t.ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
                    string name = dev.Name.Trim();

                    long dedicatedBytes = 0;
                    long sharedBytes = 0;

                    foreach (var mem in dev.GetMemoryProperties())
                    {
                        long total = (long)mem.totalSize;
                        if (integrated)
                            sharedBytes += total;
                        else
                            dedicatedBytes += total;
                    }

                    // Fallback to MaxMemAllocSize on integrated devices like NPU that do not report memory modules
                    if (dedicatedBytes == 0 && sharedBytes == 0 && integrated && dev.MaxMemAllocSize > 0)
                        sharedBytes = (long)dev.MaxMemAllocSize;

                    var devInfo = new LzDevice(
                        name,
                        coreType,
                        integrated,
                        dev.VendorId,
                        dev.DeviceId,
                        dedicatedBytes,
                        sharedBytes,
                        0
                    );
                    result.Add(devInfo);

                    long logMemMb = devInfo.TotalBytes / (1024 * 1024);
                    string memKind = devInfo.DedicatedBytes > 0 ? "VRAM" : "Shared";
                    AppLogger.Info("✓ Level Zero: {0} [0x{1:X4}] (tip {2}, {3} MB {4})",
                        name, dev.DeviceId, coreType, logMemMb, memKind);
                }
            }
        }
        catch (Exception ex)
        {
            AppLogger.Warn("Level Zero cihaz sorgusu başarısız: {0}", ex.Message);
        }

        return result;
    }
}
