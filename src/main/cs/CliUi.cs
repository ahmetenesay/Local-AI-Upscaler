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

    private const int STD_OUTPUT_HANDLE = -11;
    private const int STD_ERROR_HANDLE = -12;
    private const uint ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004;
    private static bool s_vtInitialized;

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX lpBuffer);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern nint GetStdHandle(int nStdHandle);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetConsoleMode(nint hConsoleHandle, out uint lpMode);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetConsoleMode(nint hConsoleHandle, uint dwMode);

    /// <summary>
    /// Enables Windows 10/11 VT100 24-bit TrueColor ANSI escape sequence processing on stdout/stderr.
    /// Safe no-op when output is redirected or running on non-console handles.
    /// </summary>
    public static void EnableVirtualTerminal()
    {
        if (s_vtInitialized) return;
        s_vtInitialized = true;
        try
        {
            foreach (int handleId in new[] { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE })
            {
                nint h = GetStdHandle(handleId);
                if (h != 0 && h != -1 && GetConsoleMode(h, out uint mode))
                {
                    if ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0)
                        SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
                }
            }
        }
        catch { }
    }

    public static bool UseUnicode => !Console.IsOutputRedirected;

    public static bool UseColor =>
        !Console.IsOutputRedirected
        && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("NO_COLOR"));

    // === HALLOWEEN THEME 24-BIT ANSI TRUECOLOR PALETTE (matches HalloweenTheme.cs) ===
    private const string AnsiReset = "\x1b[0m";

    public static string Fg(string text, byte r, byte g, byte b, bool bold = false, bool forceColor = false)
    {
        if (!forceColor && !UseColor) return text;
        return bold
            ? $"\x1b[1;38;2;{r};{g};{b}m{text}{AnsiReset}"
            : $"\x1b[38;2;{r};{g};{b}m{text}{AnsiReset}";
    }

    public static string Pumpkin(string text, bool bold = false, bool forceColor = false) => Fg(text, 255, 132, 0, bold, forceColor);
    public static string PumpkinLight(string text, bool bold = false, bool forceColor = false) => Fg(text, 255, 168, 52, bold, forceColor);
    public static string Purple(string text, bool bold = false, bool forceColor = false) => Fg(text, 138, 43, 226, bold, forceColor);
    public static string PurpleLight(string text, bool bold = false, bool forceColor = false) => Fg(text, 188, 108, 255, bold, forceColor);
    public static string Green(string text, bool bold = false, bool forceColor = false) => Fg(text, 46, 204, 113, bold, forceColor);
    public static string Red(string text, bool bold = false, bool forceColor = false) => Fg(text, 255, 80, 90, bold, forceColor);
    public static string Text(string text, bool bold = false, bool forceColor = false) => Fg(text, 242, 238, 248, bold, forceColor);
    public static string Dim(string text, bool forceColor = false) => Fg(text, 124, 116, 142, false, forceColor);

    public static string RenderBannerBox(string title, string? subtitle = null, int width = 68, bool forceColor = false)
    {
        bool unicode = forceColor || UseUnicode;
        string tl = unicode ? "╭" : "+";
        string tr = unicode ? "╮" : "+";
        string bl = unicode ? "╰" : "+";
        string br = unicode ? "╯" : "+";
        string h = unicode ? "─" : "-";
        string v = unicode ? "│" : "|";
        string hr = new string(h[0], width);

        static string PadVis(string s, int target) =>
            s.Length >= target ? s[..target] : s + new string(' ', target - s.Length);

        var sb = new StringBuilder();
        sb.AppendLine(Purple($"{tl}{hr}{tr}", false, forceColor));
        sb.Append(Purple($"{v} ", false, forceColor));
        sb.Append(Pumpkin(PadVis(title, width - 2), bold: true, forceColor));
        sb.AppendLine(Purple($" {v}", false, forceColor));
        if (!string.IsNullOrWhiteSpace(subtitle))
        {
            sb.Append(Purple($"{v} ", false, forceColor));
            sb.Append(PurpleLight(PadVis(subtitle, width - 2), bold: false, forceColor));
            sb.AppendLine(Purple($" {v}", false, forceColor));
        }
        sb.Append(Purple($"{bl}{hr}{br}", false, forceColor));
        return sb.ToString();
    }

    public static char NextSpinner()
    {
        if (!UseUnicode)
        {
            char[] ascii = { '|', '/', '-', '\\' };
            return ascii[s_spinnerIdx++ % ascii.Length];
        }
        return s_brailleSpinner[s_spinnerIdx++ % s_brailleSpinner.Length];
    }

    public static string RenderBar(double percent, int width = 26, bool forceColor = false)
    {
        double p = Math.Clamp(percent, 0.0, 100.0);
        bool color = forceColor || UseColor;
        if (!forceColor && !UseUnicode)
        {
            int filledAscii = (int)Math.Round(p / 100.0 * width);
            return $"[{new string('#', filledAscii)}{new string('-', Math.Max(0, width - filledAscii))}]";
        }

        double exact = p / 100.0 * width;
        int full = (int)Math.Floor(exact);
        double frac = exact - full;
        int subIdx = (int)Math.Round(frac * 8.0);
        if (subIdx == 8) { full++; subIdx = 0; }

        var sb = new StringBuilder(color ? width * 22 + 32 : width + 2);
        sb.Append(color ? PurpleLight("[", false, true) : "[");
        int filledCount = Math.Min(full, width);
        for (int i = 0; i < filledCount; i++)
        {
            if (color)
            {
                // Smooth Halloween gradient: Witch Purple (138,43,226) -> Pumpkin Orange (255,132,0)
                double t = width > 1 ? (double)i / (width - 1) : 1.0;
                byte r = (byte)Math.Round(138 + (255 - 138) * t);
                byte g = (byte)Math.Round(43 + (132 - 43) * t);
                byte b = (byte)Math.Round(226 + (0 - 226) * t);
                sb.Append($"\x1b[38;2;{r};{g};{b}m█");
            }
            else
            {
                sb.Append('█');
            }
        }
        if (full < width)
        {
            if (subIdx > 0)
            {
                if (color)
                {
                    double t = width > 1 ? (double)full / (width - 1) : 1.0;
                    byte r = (byte)Math.Round(138 + (255 - 138) * t);
                    byte g = (byte)Math.Round(43 + (132 - 43) * t);
                    byte b = (byte)Math.Round(226 + (0 - 226) * t);
                    sb.Append($"\x1b[38;2;{r};{g};{b}m{s_subBlocks[subIdx]}");
                }
                else
                {
                    sb.Append(s_subBlocks[subIdx]);
                }
            }
            else
            {
                sb.Append(color ? "\x1b[38;2;58;44;78m░" : "░");
            }
            int remaining = width - full - 1;
            if (remaining > 0)
            {
                if (color) sb.Append("\x1b[38;2;58;44;78m");
                sb.Append('░', remaining);
            }
        }
        if (color) sb.Append(AnsiReset);
        sb.Append(color ? PurpleLight("]", false, true) : "]");
        return sb.ToString();
    }

    public static string RenderSparkline(IEnumerable<double> values, bool forceColor = false)
    {
        var arr = values.ToArray();
        if (arr.Length == 0) return "";
        bool color = forceColor || UseColor;
        if (!forceColor && !UseUnicode)
            return new string('.', arr.Length);

        var sb = new StringBuilder(color ? arr.Length * 20 : arr.Length);
        foreach (double v in arr)
        {
            int idx = (int)Math.Clamp(Math.Round(v / 100.0 * (s_sparkChars.Length - 1)), 0, s_sparkChars.Length - 1);
            char ch = s_sparkChars[idx];
            if (color)
            {
                if (v >= 85.0) sb.Append($"\x1b[38;2;255;80;90m{ch}");       // BloodRedLight
                else if (v >= 50.0) sb.Append($"\x1b[38;2;255;132;0m{ch}");  // Pumpkin
                else sb.Append($"\x1b[38;2;188;108;255m{ch}");               // WitchPurpleLight
            }
            else
            {
                sb.Append(ch);
            }
        }
        if (color) sb.Append(AnsiReset);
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
        string sep = Dim(" │ ");
        var parts = new List<string>(4)
        {
            $"{PurpleLight("CPU")} {Text($"{cpu,4:F0}%")}",
            $"{PurpleLight("RAM")} {Text($"{sysUsed:F1}/{sysTot:F1} GB")} {Dim($"({sysPct:F0}%, App {appRamMb:F0} MB)")}"
        };

        var dGpu = devices.FirstOrDefault(d => d.DxgiIndex == 0);
        if (dGpu != null)
        {
            var v = DeviceEnumerator.QueryDedicatedVramStatus(dGpu.DxgiIndex);
            if (v.HasValue)
            {
                double pct = v.Value.BudgetMb > 0 ? v.Value.CurrentUsageMb * 100.0 / v.Value.BudgetMb : 0;
                PushHistory(s_vramHistory, pct);
                string vramText = pct >= 90.0
                    ? Red($"{v.Value.CurrentUsageMb:N0}/{v.Value.BudgetMb:N0} MB")
                    : PumpkinLight($"{v.Value.CurrentUsageMb:N0}/{v.Value.BudgetMb:N0} MB");
                parts.Add($"{Pumpkin("dGPU")} {vramText} {Dim($"(Sh:{v.Value.NonLocalUsageMb:N0})")}");
            }
        }

        var iGpu = devices.FirstOrDefault(d => d.DxgiIndex >= 1);
        if (iGpu != null)
        {
            var iv = DeviceEnumerator.QueryDedicatedVramStatus(iGpu.DxgiIndex);
            if (iv.HasValue)
                parts.Add($"{PurpleLight("iGPU")} {Text($"{iv.Value.CurrentUsageMb:N0}/{iv.Value.BudgetMb:N0} MB")}");
        }

        return string.Join(sep, parts);
    }

    public static void WriteProgressLine(string label, double percent, IReadOnlyList<DeviceEnumerator.DeviceInfo>? devices = null)
    {
        EnableVirtualTerminal();
        string spin = PumpkinLight(NextSpinner().ToString(), bold: true);
        string lbl = Pumpkin($"{label,-14}", bold: true);
        string bar = RenderBar(percent, 22);
        string pct = percent >= 100.0 ? Green($"{percent,5:F1}%", bold: true) : Text($"{percent,5:F1}%", bold: true);
        string tel = devices != null ? $"  {FormatInlineTelemetry(devices)}" : "";
        Console.Write($"\r{spin} {lbl} {bar} {pct}{tel}   ");
    }

    public static async Task<int> RunMonitorAsync(int intervalMs, CancellationToken ct)
    {
        EnableVirtualTerminal();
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
            string Row(string visible, string? styled = null)
            {
                int pad = Math.Max(0, (w - 2) - visible.Length);
                return $"{Purple(v)} {styled ?? Text(visible)}{new string(' ', pad)} {Purple(v)}";
            }

            sb.AppendLine(Purple($"{tl}{hr}{tr}"));
            string hdrVis = $"{NextSpinner()} LOCAL AI UPSCALER (LAIU) — LIVE MONITOR   [Ctrl+C to exit]";
            string hdrSty = $"{PumpkinLight(NextSpinner().ToString(), bold: true)} {Pumpkin("LOCAL AI UPSCALER (LAIU)", bold: true)} {Dim("—")} {PurpleLight("LIVE MONITOR", bold: true)}   {Dim("[Ctrl+C to exit]")}";
            sb.AppendLine(Row(hdrVis, hdrSty));
            sb.AppendLine(Purple($"{ml}{hr}{mr}"));

            string cpuSparkPlain = new string('.', s_cpuHistory.Count);
            string cpuVis = $"CPU   [{new string('#', 18)}] {cpu,5:F1}%  {cpuSparkPlain}";
            string cpuSty = $"{Pumpkin("CPU  ", bold: true)} {RenderBar(cpu, 18)} {Text($"{cpu,5:F1}%", bold: true)}  {RenderSparkline(s_cpuHistory)}";
            sb.AppendLine(Row(cpuVis, cpuSty));

            string ramVis = $"RAM   [{new string('#', 18)}] {sysPct,5:F1}%  {sysUsed:F1}/{sysTot:F1} GB (App {appRamMb:F0} MB)";
            string ramSty = $"{PurpleLight("RAM  ", bold: true)} {RenderBar(sysPct, 18)} {Text($"{sysPct,5:F1}%", bold: true)}  {Text($"{sysUsed:F1}/{sysTot:F1} GB")} {Dim($"(App {appRamMb:F0} MB)")}";
            sb.AppendLine(Row(ramVis, ramSty));

            string topoInfo = $"{(topo.IsHybrid ? $"Hybrid P={topo.PCoreLogicalCount} / E={topo.ECoreLogicalCount}" : $"{topo.PhysicalCoreCount}P / {topo.LogicalCoreCount}T")}  •  {SimdMatrix.Capabilities.Architecture}";
            sb.AppendLine(Row($"TOPO  {topoInfo}", $"{PumpkinLight("TOPO ", bold: true)} {Text(topoInfo)}"));
            sb.AppendLine(Purple($"{ml}{hr}{mr}"));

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
                        string gpuVis = $"[{role}] {d.VendorName,-6} [{new string('#', 14)}] {vp,4:F0}%  {st.Value.CurrentUsageMb:N0}/{st.Value.BudgetMb:N0} MB (Sh:{st.Value.NonLocalUsageMb:N0})";
                        string roleTag = d.DxgiIndex == 0 ? Pumpkin($"[{role}]", bold: true) : PurpleLight($"[{role}]", bold: true);
                        string vpText = vp >= 90.0 ? Red($"{vp,4:F0}%", bold: true) : Text($"{vp,4:F0}%", bold: true);
                        string gpuSty = $"{roleTag} {Text($"{d.VendorName,-6}")} {RenderBar(vp, 14)} {vpText}  {PumpkinLight($"{st.Value.CurrentUsageMb:N0}/{st.Value.BudgetMb:N0} MB")} {Dim($"(Sh:{st.Value.NonLocalUsageMb:N0})")}";
                        sb.AppendLine(Row(gpuVis, gpuSty));
                    }
                    else
                    {
                        sb.AppendLine(Row(Pad($"[{role}] {d.Name}  (VRAM telemetry unavailable)")));
                    }
                }
                else if (d.DxgiIndex == -2)
                {
                    // NPU (Intel AI Boost / Qualcomm Hexagon) uses shared system memory pool
                    string npuVis = $"[NPU ] {d.Name}  (Shared RAM: {sysUsed:F1}/{sysTot:F1} GB)";
                    string npuSty = $"{Green("[NPU ]", bold: true)} {Text(d.Name)}  {Dim($"(Shared RAM: {sysUsed:F1}/{sysTot:F1} GB)")}";
                    sb.AppendLine(Row(npuVis, npuSty));
                }
            }

            sb.AppendLine(Purple($"{bl}{hr}{br}"));
            Console.Write(sb.ToString());

            if (Console.IsOutputRedirected)
                break;

            await Task.Delay(intervalMs, ct);
        }

        return 0;
    }
}
