using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace LocalAIUpscaler;

/// <summary>
/// Rich Unicode terminal UI helper for LAIU CLI:
/// sub-block progress bars, Braille spinners, sparklines, status icons,
/// rounded box-drawing dashboards, and live CPU / RAM / dGPU / iGPU / NPU memory telemetry.
/// </summary>
public static class CliUi
{
    private static readonly char[] s_brailleSpinner = { '⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏' };
    private static readonly char[] s_subBlocks = { ' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉', '█' };
    private static readonly char[] s_sparkChars = { '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█' };

    private static readonly Queue<double> s_cpuHistory = new();
    private static readonly Queue<double> s_ramHistory = new();
    private static readonly Queue<double> s_vramHistory = new();
    private const int HistoryLen = 16;

    private static TimeSpan s_lastProcCpu = TimeSpan.Zero;
    private static long s_lastSampleTick = Environment.TickCount64;
    private static int s_spinnerIdx;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private sealed class MEMORYSTATUSEX
    {
        public uint dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>();
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX lpBuffer);

    public static bool UseUnicode => !Console.IsOutputRedirected;

    public static char NextSpinner()
    {
        if (!UseUnicode)
        {
            char[] ascii = { '|', '/', '-', '\\' };
            return ascii[s_spinnerIdx++ % ascii.Length];
        }
        return s_brailleSpinner[s_spinnerIdx++ % s_brailleSpinner.Length];
    }

    public static string RenderBar(double percent, int width = 26)
    {
        double p = Math.Clamp(percent, 0.0, 100.0);
        if (!UseUnicode)
        {
            int filledAscii = (int)Math.Round(p / 100.0 * width);
            return $"[{new string('#', filledAscii)}{new string('-', Math.Max(0, width - filledAscii))}]";
        }

        double exact = p / 100.0 * width;
        int full = (int)Math.Floor(exact);
        double frac = exact - full;
        int subIdx = (int)Math.Round(frac * 8.0);
        if (subIdx == 8) { full++; subIdx = 0; }

        var sb = new StringBuilder(width + 2);
        sb.Append('[');
        for (int i = 0; i < Math.Min(full, width); i++) sb.Append('█');
        if (full < width)
        {
            sb.Append(subIdx > 0 ? s_subBlocks[subIdx] : '░');
            for (int i = full + 1; i < width; i++) sb.Append('░');
        }
        sb.Append(']');
        return sb.ToString();
    }

    public static string RenderSparkline(IEnumerable<double> values)
    {
        var arr = values.ToArray();
        if (arr.Length == 0) return "";
        if (!UseUnicode)
            return new string('.', arr.Length);

        var sb = new StringBuilder(arr.Length);
        foreach (double v in arr)
        {
            int idx = (int)Math.Clamp(Math.Round(v / 100.0 * (s_sparkChars.Length - 1)), 0, s_sparkChars.Length - 1);
            sb.Append(s_sparkChars[idx]);
        }
        return sb.ToString();
    }

    public static (double CpuPct, double AppRamMb, double SysRamUsedGb, double SysRamTotalGb, double SysRamPct) SampleCpuAndRam()
    {
        long nowTick = Environment.TickCount64;
        double dtMs = Math.Max(1.0, nowTick - s_lastSampleTick);
        TimeSpan procCpu = Process.GetCurrentProcess().TotalProcessorTime;
        double cpuDeltaMs = Math.Max(0.0, (procCpu - s_lastProcCpu).TotalMilliseconds);
        double cpuPct = Math.Clamp(cpuDeltaMs / (dtMs * Math.Max(1, Environment.ProcessorCount)) * 100.0, 0.0, 100.0);

        s_lastProcCpu = procCpu;
        s_lastSampleTick = nowTick;

        double appRamMb = Environment.WorkingSet / (1024.0 * 1024.0);
        var mem = new MEMORYSTATUSEX();
        double totalGb = 0, usedGb = 0, ramPct = 0;
        if (GlobalMemoryStatusEx(mem))
        {
            totalGb = mem.ullTotalPhys / (1024.0 * 1024.0 * 1024.0);
            usedGb = (mem.ullTotalPhys - mem.ullAvailPhys) / (1024.0 * 1024.0 * 1024.0);
            ramPct = mem.dwMemoryLoad;
        }

        PushHistory(s_cpuHistory, cpuPct);
        PushHistory(s_ramHistory, ramPct);
        return (cpuPct, appRamMb, usedGb, totalGb, ramPct);
    }

    private static void PushHistory(Queue<double> q, double val)
    {
        q.Enqueue(val);
        while (q.Count > HistoryLen) q.Dequeue();
    }

    public static string FormatInlineTelemetry(IReadOnlyList<DeviceEnumerator.DeviceInfo> devices)
    {
        var (cpu, appRamMb, sysUsed, sysTot, sysPct) = SampleCpuAndRam();
        var parts = new List<string>(4)
        {
            $"CPU {cpu,4:F0}%",
            $"RAM {sysUsed:F1}/{sysTot:F1} GB ({sysPct:F0}%, App {appRamMb:F0} MB)"
        };

        var dGpu = devices.FirstOrDefault(d => d.DxgiIndex == 0);
        if (dGpu != null)
        {
            var v = DeviceEnumerator.QueryDedicatedVramStatus(dGpu.DxgiIndex);
            if (v.HasValue)
            {
                double pct = v.Value.BudgetMb > 0 ? v.Value.CurrentUsageMb * 100.0 / v.Value.BudgetMb : 0;
                PushHistory(s_vramHistory, pct);
                parts.Add($"dGPU {v.Value.CurrentUsageMb:N0}/{v.Value.BudgetMb:N0} MB (Sh:{v.Value.NonLocalUsageMb:N0})");
            }
        }

        var iGpu = devices.FirstOrDefault(d => d.DxgiIndex >= 1);
        if (iGpu != null)
        {
            var iv = DeviceEnumerator.QueryDedicatedVramStatus(iGpu.DxgiIndex);
            if (iv.HasValue)
                parts.Add($"iGPU {iv.Value.CurrentUsageMb:N0}/{iv.Value.BudgetMb:N0} MB");
        }

        return string.Join(" │ ", parts);
    }

    public static void WriteProgressLine(string label, double percent, IReadOnlyList<DeviceEnumerator.DeviceInfo>? devices = null)
    {
        char spin = NextSpinner();
        string bar = RenderBar(percent, 22);
        string tel = devices != null ? $"  {FormatInlineTelemetry(devices)}" : "";
        string line = $"\r{spin} {label,-14} {bar} {percent,5:F1}%{tel}   ";
        Console.Write(line);
    }

    public static async Task<int> RunMonitorAsync(int intervalMs, CancellationToken ct)
    {
        intervalMs = Math.Clamp(intervalMs, 200, 5000);
        var devices = DeviceEnumerator.EnumerateDevices();
        var topo = CpuTopologyScheduler.Topology;

        // Prime CPU delta
        SampleCpuAndRam();
        await Task.Delay(250, ct);

        bool unicode = UseUnicode;
        string tl = unicode ? "╭" : "+";
        string tr = unicode ? "╮" : "+";
        string bl = unicode ? "╰" : "+";
        string br = unicode ? "╯" : "+";
        string h = unicode ? "─" : "-";
        string v = unicode ? "│" : "|";
        string ml = unicode ? "├" : "+";
        string mr = unicode ? "┤" : "+";
        int w = 68;

        while (!ct.IsCancellationRequested)
        {
            var (cpu, appRamMb, sysUsed, sysTot, sysPct) = SampleCpuAndRam();
            var sb = new StringBuilder();
            if (!Console.IsOutputRedirected)
            {
                try { Console.SetCursorPosition(0, 0); } catch { }
            }

            string hr = new string(h[0], w);
            string Pad(string s) => s.Length >= w - 2 ? s[..(w - 2)] : s + new string(' ', w - 2 - s.Length);

            sb.AppendLine($"{tl}{hr}{tr}");
            sb.AppendLine($"{v} {Pad($"{NextSpinner()} LOCAL AI UPSCALER (LAIU) — LIVE MONITOR   [Ctrl+C to exit]")} {v}");
            sb.AppendLine($"{ml}{hr}{mr}");
            sb.AppendLine($"{v} {Pad($"CPU   {RenderBar(cpu, 18)} {cpu,5:F1}%  {RenderSparkline(s_cpuHistory)}")} {v}");
            sb.AppendLine($"{v} {Pad($"RAM   {RenderBar(sysPct, 18)} {sysPct,5:F1}%  {sysUsed:F1}/{sysTot:F1} GB (App {appRamMb:F0} MB)")} {v}");
            sb.AppendLine($"{v} {Pad($"TOPO  {(topo.IsHybrid ? $"Hybrid P={topo.PCoreLogicalCount} / E={topo.ECoreLogicalCount}" : $"{topo.PhysicalCoreCount}P / {topo.LogicalCoreCount}T")}  •  {SimdMatrix.Capabilities.Architecture}")} {v}");
            sb.AppendLine($"{ml}{hr}{mr}");

            foreach (var d in devices)
            {
                if (d.DxgiIndex >= 0)
                {
                    var st = DeviceEnumerator.QueryDedicatedVramStatus(d.DxgiIndex);
                    string role = d.DxgiIndex == 0 ? "dGPU" : "iGPU";
                    if (st.HasValue)
                    {
                        double vp = st.Value.BudgetMb > 0 ? st.Value.CurrentUsageMb * 100.0 / st.Value.BudgetMb : 0;
                        if (d.DxgiIndex == 0) PushHistory(s_vramHistory, vp);
                        sb.AppendLine($"{v} {Pad($"[{role}] {d.VendorName,-6} {RenderBar(vp, 14)} {vp,4:F0}%  {st.Value.CurrentUsageMb:N0}/{st.Value.BudgetMb:N0} MB (Sh:{st.Value.NonLocalUsageMb:N0})")} {v}");
                    }
                    else
                    {
                        sb.AppendLine($"{v} {Pad($"[{role}] {d.Name}  (VRAM telemetry unavailable)")} {v}");
                    }
                }
                else if (d.DxgiIndex == -2)
                {
                    // NPU (Intel AI Boost / DirectML preview) uses shared system memory pool
                    sb.AppendLine($"{v} {Pad($"[NPU ] {d.Name}  (Shared RAM: {sysUsed:F1}/{sysTot:F1} GB)")} {v}");
                }
            }

            sb.AppendLine($"{bl}{hr}{br}");
            Console.Write(sb.ToString());

            if (Console.IsOutputRedirected)
                break;

            await Task.Delay(intervalMs, ct);
        }

        return 0;
    }
}
