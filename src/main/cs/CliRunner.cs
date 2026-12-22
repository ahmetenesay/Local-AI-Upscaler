using System.Diagnostics;
using System.Drawing;
using System.Reflection;
using System.Runtime.InteropServices;

namespace LocalAIUpscaler;

/// <summary>
/// Headless CLI engine running via the "LAIU" command on PowerShell 5.1 / 7+ and CMD.
/// Environment variables (LAIU_*) are read as defaults; command-line flags take precedence.
/// </summary>
public static class CliRunner
{
    private const int ATTACH_PARENT_PROCESS = -1;
    private const int STD_OUTPUT_HANDLE = -11;
    private const int STD_ERROR_HANDLE = -12;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AttachConsole(int dwProcessId);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AllocConsole();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern nint GetStdHandle(int nStdHandle);

    [DllImport("kernel32.dll")]
    private static extern uint GetFileType(nint hFile);

    private static readonly HashSet<string> s_cliCommands = new(StringComparer.OrdinalIgnoreCase)
    {
        "--help", "-h", "help", "/?",
        "--version", "-v", "version",
        "devices", "models", "info",
        "image", "video", "audio", "batch",
        "telemetry", "monitor", "logs", "env", "install-path", "download-models", "download-binaries", "update"
    };

    public static bool ShouldRunCli(string[] args)
    {
        if (args.Length > 0 && s_cliCommands.Contains(args[0]))
            return true;
        if (args.Any(a => a.Equals("--cli", StringComparison.OrdinalIgnoreCase)
                       || a.Equals("--help", StringComparison.OrdinalIgnoreCase)
                       || a.Equals("-h", StringComparison.OrdinalIgnoreCase)
                       || a.Equals("--version", StringComparison.OrdinalIgnoreCase)
                       || a.Equals("-v", StringComparison.OrdinalIgnoreCase)))
            return true;
        return IsEnvTrue("LAIU_CLI");
    }

    public static void AttachParentConsoleIfNeeded()
    {
        try
        {
            nint hOut = GetStdHandle(STD_OUTPUT_HANDLE);
            // FILE_TYPE_DISK (1) or FILE_TYPE_PIPE (3) means stdout is genuinely redirected (e.g. | Out-String, > file)
            uint fileType = (hOut != 0 && hOut != -1) ? GetFileType(hOut) : 0;
            bool isActuallyRedirected = fileType == 1 || fileType == 3;
            if (isActuallyRedirected)
                return;

            if (hOut == 0 || hOut == -1 || fileType == 0)
            {
                if (!AttachConsole(ATTACH_PARENT_PROCESS))
                    AllocConsole();
            }

            var noBomUtf8 = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            Console.SetOut(new StreamWriter(Console.OpenStandardOutput(), noBomUtf8) { AutoFlush = true });
            Console.SetError(new StreamWriter(Console.OpenStandardError(), noBomUtf8) { AutoFlush = true });
            Console.OutputEncoding = noBomUtf8;
            CliUi.EnableVirtualTerminal();
        }
        catch { }
    }

    public static async Task<int> RunAsync(string[] args)
    {
        CliUi.EnableVirtualTerminal();
        bool quiet = IsEnvTrue("LAIU_QUIET") || HasFlag(args, "--quiet") || HasFlag(args, "-Q");
        bool verbose = HasFlag(args, "--verbose");
        AppLogger.Verbose = verbose;
        AppLogger.ConsoleOutputEnabled = verbose;
        AppLogger.FileLoggingEnabled = true;
        AppLogger.Info("CLI invoked: {0}", string.Join(' ', args));

        if (args.Length == 0 || IsHelpArg(args[0]) || HasFlag(args, "--help") || HasFlag(args, "-h"))
        {
            PrintHelp();
            return 0;
        }

        string cmd = args[0].ToLowerInvariant();
        if (cmd is "--cli" && args.Length > 1)
        {
            args = args.Skip(1).ToArray();
            cmd = args[0].ToLowerInvariant();
        }

        using var cts = new CancellationTokenSource();
        ConsoleCancelEventHandler cancelHandler = (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
            if (!quiet) Console.Error.WriteLine($"\n{CliUi.PumpkinLight("[İptal]", bold: true)} {CliUi.Text("İşlem durduruluyor...")}");
        };
        Console.CancelKeyPress += cancelHandler;

        try
        {
            return cmd switch
            {
                "--version" or "-v" or "version" => RunVersion(),
                "devices" => RunDevices(),
                "models" => RunModels(args),
                "info" => RunInfo(args),
                "env" => RunEnv(),
                "logs" => RunLogs(args),
                "telemetry" => RunTelemetry(args),
                "monitor" => await CliUi.RunMonitorAsync(ResolveIntOption(args, "--interval", "-n", null, 500, 200, 5000), cts.Token),
                "install-path" => RunInstallPath(),
                "download-models" => await RunDownloadModelsAsync(args, quiet, cts.Token),
                "download-binaries" => await RunDownloadBinariesAsync(args, quiet, cts.Token),
                "update" => await RunUpdateAsync(args, quiet, cts.Token),
                "image" => await RunImageAsync(args, quiet, cts.Token),
                "video" => await RunVideoAsync(args, quiet, cts.Token),
                "audio" => await RunAudioAsync(args, quiet, cts.Token),
                "batch" => await RunBatchAsync(args, quiet, cts.Token),
                _ => UnknownCommand(cmd)
            };
        }
        catch (OperationCanceledException)
        {
            TelemetryStore.RecordCancelled();
            AppLogger.Warn("CLI operation cancelled.");
            Console.Error.WriteLine(CliUi.PumpkinLight(Loc.T("cli.cancelled"), bold: true));
            return 130;
        }
        catch (Exception ex)
        {
            TelemetryStore.RecordFailed();
            AppLogger.Error(ex, "CLI error");
            Console.Error.WriteLine(CliUi.Red($"✗ {Loc.F("cli.error", ex.Message)}", bold: true));
            if (HasFlag(args, "--verbose"))
                Console.Error.WriteLine(CliUi.Dim(ex.ToString()));
            return 1;
        }
        finally
        {
            Console.CancelKeyPress -= cancelHandler;
            try { Console.Out.Flush(); Console.Error.Flush(); } catch { }
            AppLogger.FlushAndClose();
        }
    }

    private static bool IsHelpArg(string a) =>
        a.Equals("--help", StringComparison.OrdinalIgnoreCase)
        || a.Equals("-h", StringComparison.OrdinalIgnoreCase)
        || a.Equals("help", StringComparison.OrdinalIgnoreCase)
        || a == "/?";

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine(CliUi.Red($"✗ {Loc.F("cli.unknown_cmd", cmd)}", bold: true));
        return 2;
    }

    private static void WriteStyledHelpBlock(string block)
    {
        foreach (string rawLine in block.Replace("\r\n", "\n").Split('\n'))
        {
            if (string.IsNullOrWhiteSpace(rawLine))
            {
                Console.WriteLine();
                continue;
            }
            // Highlight left command/flag column in Witch Purple Light and description in Ghost White
            int split = rawLine.IndexOf("  ", Math.Min(rawLine.Length, 4), StringComparison.Ordinal);
            if (split > 2 && split < rawLine.Length - 2)
            {
                string left = rawLine[..split];
                string right = rawLine[split..];
                Console.WriteLine($"{CliUi.PurpleLight(left, bold: true)}{CliUi.Text(right)}");
            }
            else
            {
                Console.WriteLine(CliUi.Text(rawLine));
            }
        }
    }

    public static void PrintHelp()
    {
        CliUi.EnableVirtualTerminal();
        string ver = Assembly.GetExecutingAssembly().GetName().Version?.ToString(3) ?? "1.2.0";
        string headerText = Loc.F("cli.help.header", ver);
        Console.WriteLine(CliUi.RenderBannerBox($"LOCAL AI UPSCALER (LAIU) CLI v{ver}", headerText, width: 72));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.usage_title"), bold: true));
        Console.WriteLine($"  {CliUi.PurpleLight("LAIU", bold: true)} {CliUi.PumpkinLight("<command>")} {CliUi.Dim("[options]")}");
        Console.WriteLine($"  {CliUi.PurpleLight("LAIU", bold: true)} {CliUi.Dim("--help | -h | --version | -v")}");
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.commands_title"), bold: true));
        WriteStyledHelpBlock(string.Join('\n', new[]
        {
            Loc.T("cli.help.cmd.image"),
            Loc.T("cli.help.cmd.video"),
            Loc.T("cli.help.cmd.audio"),
            Loc.T("cli.help.cmd.batch"),
            Loc.T("cli.help.cmd.models"),
            Loc.T("cli.help.cmd.devices"),
            Loc.T("cli.help.cmd.info"),
            Loc.T("cli.help.cmd.telemetry"),
            "  monitor        Canlı CPU / RAM / dGPU / iGPU / NPU bellek izleme paneli (--interval 500)",
            Loc.T("cli.help.cmd.download_models"),
            Loc.T("cli.help.cmd.logs"),
            Loc.T("cli.help.cmd.env"),
            Loc.T("cli.help.cmd.install_path")
        }));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.common_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.common_body"));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.image_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.image_body"));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.video_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.video_body"));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.audio_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.audio_body"));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.batch_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.batch_body"));
        Console.WriteLine();
        Console.WriteLine(CliUi.Pumpkin(Loc.T("cli.help.env_title"), bold: true));
        WriteStyledHelpBlock(Loc.T("cli.help.env_body"));
    }

    private static int RunVersion()
    {
        string ver = Assembly.GetExecutingAssembly().GetName().Version?.ToString(3) ?? "1.0.0";
        Console.WriteLine(CliUi.RenderBannerBox($"Local AI Upscaler (LAIU) v{ver}", $"Runtime: .NET {Environment.Version} • {(Environment.Is64BitProcess ? "64-bit" : "32-bit")}", width: 68));
        Console.WriteLine($"{CliUi.Pumpkin("OS  :", bold: true)} {CliUi.Text(RuntimeInformation.OSDescription)}");
        var topo = CpuTopologyScheduler.Topology;
        Console.WriteLine($"{CliUi.Pumpkin("CPU :", bold: true)} {CliUi.Text(topo.IsHybrid ? $"Hibrit (P={topo.PCoreLogicalCount}, E={topo.ECoreLogicalCount})" : $"{topo.PhysicalCoreCount}P / {topo.LogicalCoreCount}T")}");
        Console.WriteLine($"{CliUi.PurpleLight("SIMD:", bold: true)} {CliUi.Text(SimdMatrix.DescribeMatrix())}");
        return 0;
    }

    private static int RunDevices()
    {
        var devices = DeviceEnumerator.EnumerateDevices();
        Console.WriteLine(CliUi.Pumpkin(Loc.F("cli.devices.header", devices.Count), bold: true));
        for (int i = 0; i < devices.Count; i++)
        {
            var d = devices[i];
            Console.WriteLine($"  {CliUi.PurpleLight($"[{i}]", bold: true)} {CliUi.Text(d.DisplayName, bold: true)}  {CliUi.Dim($"(DXGI={d.DxgiIndex}, Vendor={d.VendorName}, OV={d.OvDeviceId})")}");
        }
        return 0;
    }

    private static int RunModels(string[] args)
    {
        string typeFilter = (GetOption(args, "--type", "-t") ?? "all").ToLowerInvariant();
        var models = DiscoverModels();

        IEnumerable<(string File, string Path, ModelItem Entry)> filtered = models;
        filtered = typeFilter switch
        {
            "audio" or "ses" => filtered.Where(m => ModelCatalog.IsAudioModel(m.Entry)),
            "interp" or "fps" => filtered.Where(m => ModelCatalog.IsFrameInterpolationModel(m.Entry)),
            "matting" or "bg" or "cutout" => filtered.Where(m => string.Equals(m.Entry.ModelType, "Matting", StringComparison.OrdinalIgnoreCase)),
            "image" or "video" or "upscale" => filtered.Where(m => !ModelCatalog.IsAudioModel(m.Entry) && !ModelCatalog.IsFrameInterpolationModel(m.Entry)),
            _ => filtered
        };

        var list = filtered.ToList();
        Console.WriteLine(CliUi.Pumpkin(Loc.F("cli.models.header", list.Count, typeFilter), bold: true));
        foreach (var m in list)
        {
            string kind = ModelCatalog.IsAudioModel(m.Entry) ? "Ses"
                        : ModelCatalog.IsFrameInterpolationModel(m.Entry) ? "FPS"
                        : string.Equals(m.Entry.ModelType, "Matting", StringComparison.OrdinalIgnoreCase) ? "Matting"
                        : "Görsel/Video";
            string kindStyled = kind == "Ses" ? CliUi.Green($"[{kind,-12}]", bold: true)
                              : kind == "Matting" ? CliUi.PurpleLight($"[{kind,-12}]", bold: true)
                              : CliUi.PumpkinLight($"[{kind,-12}]", bold: true);
            Console.WriteLine($"  {kindStyled} {CliUi.Text($"{m.Entry.DisplayName,-36}")} {CliUi.Dim($"({m.File})")}");
        }
        return 0;
    }

    private static int RunInfo(string[] args)
    {
        if (args.Length < 2 || !File.Exists(args[1]))
        {
            Console.Error.WriteLine("Kullanım: LAIU info <dosya_yolu>");
            return 2;
        }
        string path = Path.GetFullPath(args[1]);
        string ext = Path.GetExtension(path).ToLowerInvariant();
        var fi = new FileInfo(path);
        Console.WriteLine($"Dosya: {fi.Name} ({fi.Length / 1024.0 / 1024.0:F2} MB)");

        if (BatchDirectoryScanner.GetExtensionsForEngine("Image").Contains(ext, StringComparer.OrdinalIgnoreCase))
        {
            using var img = Image.FromFile(path);
            Console.WriteLine($"Tür: Görsel | Çözünürlük: {img.Width}×{img.Height} | Format: {img.PixelFormat}");
            return 0;
        }
        if (BatchDirectoryScanner.GetExtensionsForEngine("Video").Contains(ext, StringComparer.OrdinalIgnoreCase))
        {
            using var dummy = new OnnxDirectMlUpscaler();
            var vp = new VideoProcessor(dummy);
            var vi = vp.GetVideoInfo(path);
            if (vi == null) { Console.Error.WriteLine("Video bilgisi okunamadı."); return 1; }
            Console.WriteLine($"Tür: Video | Çözünürlük: {vi.Width}×{vi.Height} | FPS: {vi.FrameRate:F2} | Kare: {vi.TotalFrames} | Süre: {vi.Duration:hh\\:mm\\:ss} | Codec: {vi.Codec}");
            return 0;
        }
        if (BatchDirectoryScanner.GetExtensionsForEngine("Audio").Contains(ext, StringComparer.OrdinalIgnoreCase))
        {
            var ai = AudioProcessor.GetAudioInfo(path);
            if (ai == null) { Console.Error.WriteLine("Ses bilgisi okunamadı."); return 1; }
            Console.WriteLine($"Tür: Ses | Örnekleme: {ai.SampleRate} Hz | Kanal: {ai.Channels} | Süre: {ai.Duration:mm\\:ss} | Codec: {ai.CodecName}");
            return 0;
        }

        Console.Error.WriteLine($"Desteklenmeyen uzantı: {ext}");
        return 1;
    }

    private static int RunEnv()
    {
        string[] keys =
        {
            "LAIU_MODEL", "LAIU_DEVICE", "LAIU_BACKEND", "LAIU_OUTPUT",
            "LAIU_SCALE", "LAIU_ALPHA_CUTOUT", "LAIU_MATTING_BLEED", "LAIU_PNG_MODE",
            "LAIU_NO_TILE", "LAIU_NO_AI_ALPHA", "LAIU_NO_SUFFIX",
            "LAIU_AUDIO_SR", "LAIU_AUDIO_BITS", "LAIU_AUDIO_FMT",
            "LAIU_AUDIO_HF_BLEND", "LAIU_AUDIO_NO_NORMALIZE",
            "LAIU_SKIP_EXISTING", "LAIU_AUTO_RENAME", "LAIU_NO_META",
            "LAIU_QUIET", "LAIU_CLI"
        };
        Console.WriteLine(Loc.T("cli.env.header"));
        foreach (var k in keys)
        {
            string? v = Environment.GetEnvironmentVariable(k);
            Console.WriteLine($"  {k,-20} = {(string.IsNullOrEmpty(v) ? Loc.T("cli.env.unset") : v)}");
        }
        return 0;
    }

    private static int RunLogs(string[] args)
    {
        AppLogger.Flush();
        Directory.CreateDirectory(AppLogger.LogDirectory);
        int count = Directory.EnumerateFiles(AppLogger.LogDirectory, "laiu-*.log").Count();
        Console.WriteLine(Loc.F("cli.logs.header", AppLogger.LogDirectory));
        Console.WriteLine(Loc.F("cli.logs.current", string.IsNullOrEmpty(AppLogger.CurrentLogFilePath) ? "-" : AppLogger.CurrentLogFilePath));
        Console.WriteLine(Loc.F("cli.logs.count", count));
        if (HasFlag(args, "--open"))
        {
            Process.Start(new ProcessStartInfo("explorer.exe", $"\"{AppLogger.LogDirectory}\"") { UseShellExecute = true });
        }
        return 0;
    }

    private static int RunTelemetry(string[] args)
    {
        if (HasFlag(args, "--reset"))
        {
            TelemetryStore.Reset();
            Console.WriteLine(Loc.T("cli.telemetry.reset_done"));
            return 0;
        }
        var s = TelemetryStore.GetSnapshot();
        Console.WriteLine(Loc.T("cli.telemetry.header"));
        Console.WriteLine($"Görsel Yükseltme    : {s.TotalImagesUpscaled}");
        Console.WriteLine($"Video Yükseltme     : {s.TotalVideosUpscaled}");
        Console.WriteLine($"Frame Interpolation : {s.TotalFrameInterpolations}");
        Console.WriteLine($"Ses İyileştirme     : {s.TotalAudioProcessed}");
        Console.WriteLine($"Toplu İşlem (Batch) : {s.TotalBatchJobs}");
        Console.WriteLine($"Atlanan / Hata / İpt: {s.TotalSkippedFiles} / {s.TotalFailedJobs} / {s.TotalCancelledJobs}");
        Console.WriteLine($"Toplam AI Süresi    : {TimeSpan.FromSeconds(s.TotalProcessingSeconds):hh\\:mm\\:ss}");
        Console.WriteLine($"Video Kare / Ses dk : {s.TotalVideoFramesProcessed:N0} / {s.TotalAudioMinutesProcessed:F1} dk");
        Console.WriteLine($"En Çok Kullanılan   : {s.GetTopModel()}");
        Console.WriteLine($"Arka Uçlar          : {(s.BackendUsage.Count == 0 ? "—" : string.Join(", ", s.BackendUsage.Select(kv => $"{kv.Key}={kv.Value}")))}");
        Console.WriteLine($"Dosya               : {TelemetryStore.StoragePath}");
        return 0;
    }

    public static int RunInstallPath()
    {
        string exeDir = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        string exePath = Path.Combine(exeDir, "LocalAIUpscaler.exe");
        string shimPath = Path.Combine(exeDir, "LAIU.cmd");

        // Wrapper script providing synchronous output for PowerShell 5.1 / 7+ and CMD
        string shimContent = $"@echo off\r\n\"{exePath}\" %*\r\nexit /b %ERRORLEVEL%\r\n";
        File.WriteAllText(shimPath, shimContent, System.Text.Encoding.ASCII);

        string currentPath = Environment.GetEnvironmentVariable("PATH", EnvironmentVariableTarget.User) ?? string.Empty;
        var parts = currentPath.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        bool alreadyInPath = parts.Any(p => string.Equals(p.TrimEnd('\\'), exeDir, StringComparison.OrdinalIgnoreCase));

        if (!alreadyInPath)
        {
            string updated = string.IsNullOrEmpty(currentPath) ? exeDir : $"{currentPath.TrimEnd(';')};{exeDir}";
            Environment.SetEnvironmentVariable("PATH", updated, EnvironmentVariableTarget.User);
            Console.WriteLine(Loc.F("cli.install.added", exeDir));
        }
        else
        {
            Console.WriteLine(Loc.F("cli.install.exists", exeDir));
        }
        Console.WriteLine(Loc.F("cli.install.shim", shimPath));
        Console.WriteLine(Loc.T("cli.install.hint"));
        return 0;
    }

    private const string HfModelsRepo = "chiretallyn/Local-AI-Upscaler-Models";
    private const string HfBinariesArchiveName = "laiu_binaries.tar.zst";
    private const long MaxBinariesArchiveExpandedBytes = 16L * 1024 * 1024 * 1024; // 16 GB decompression ceiling (CUDA/TensorRT/FFmpeg DLLs)
    private const long MaxSingleDllBytes = 2L * 1024 * 1024 * 1024;

    private static string ResolveWritableStorageDir(string preferredDir, string localAppDataSubdir, bool quiet)
    {
        try
        {
            Directory.CreateDirectory(preferredDir);
            string probe = Path.Combine(preferredDir, $".laiu_write_probe_{Environment.ProcessId}.tmp");
            File.WriteAllText(probe, "ok");
            File.Delete(probe);
            return preferredDir;
        }
        catch (UnauthorizedAccessException)
        {
            string fallback = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "LocalAIUpscaler",
                localAppDataSubdir);
            Directory.CreateDirectory(fallback);
            if (!quiet)
                Console.WriteLine($"[UAC] '{preferredDir}' yazma korumalı; kullanıcı dizini kullanılıyor: {fallback}");
            return fallback;
        }
    }

    private static string? TryExtractHfSha256(System.Text.Json.JsonElement item)
    {
        if (item.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == System.Text.Json.JsonValueKind.Object
            && lfs.TryGetProperty("oid", out var oidEl) && oidEl.ValueKind == System.Text.Json.JsonValueKind.String)
        {
            string? oid = oidEl.GetString();
            if (!string.IsNullOrWhiteSpace(oid) && oid.Length == 64)
                return oid.Trim();
        }
        return null;
    }

    private static async Task DownloadFileVerifiedAsync(
        System.Net.Http.HttpClient http,
        string url,
        string tmpPath,
        string? expectedSha256,
        int bufferSize,
        CancellationToken ct,
        string? progressLabel = null,
        long expectedSize = 0)
    {
        using var sha256 = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        using var resp = await http.GetAsync(url, System.Net.Http.HttpCompletionOption.ResponseHeadersRead, ct);
        resp.EnsureSuccessStatusCode();
        long total = resp.Content.Headers.ContentLength ?? expectedSize;
        await using var src = await resp.Content.ReadAsStreamAsync(ct);
        await using var dst = File.Create(tmpPath);
        byte[] buf = new byte[bufferSize];
        long done = 0;
        long lastReportTick = 0;
        int read;
        while ((read = await src.ReadAsync(buf, ct)) > 0)
        {
            sha256.AppendData(buf, 0, read);
            await dst.WriteAsync(buf.AsMemory(0, read), ct);
            done += read;
            if (!string.IsNullOrEmpty(progressLabel) && total > 0)
            {
                long now = Environment.TickCount64;
                if (now - lastReportTick >= 200 || done == total)
                {
                    lastReportTick = now;
                    double pct = Math.Clamp(done * 100.0 / total, 0.0, 100.0);
                    CliUi.WriteProgressLine($"{progressLabel}", pct);
                }
            }
        }
        if (!string.IsNullOrEmpty(progressLabel) && total > 0)
            Console.WriteLine();

        if (!string.IsNullOrWhiteSpace(expectedSha256))
        {
            string actual = Convert.ToHexString(sha256.GetHashAndReset()).ToLowerInvariant();
            if (!string.Equals(actual, expectedSha256, StringComparison.OrdinalIgnoreCase))
            {
                dst.Close();
                try { File.Delete(tmpPath); } catch { }
                throw new InvalidOperationException($"SHA-256 bütünlük doğrulaması başarısız! Beklenen={expectedSha256}, Alınan={actual}");
            }
        }
    }

    public static (bool HasModels, bool HasBinaries) CheckInstalledAssets()
    {
        string userRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler");
        string[] modelDirs =
        {
            Path.Combine(AppContext.BaseDirectory, "models-onnx"),
            Path.Combine(userRoot, "models-onnx"),
            Path.Combine(Environment.CurrentDirectory, "src", "main", "models-onnx"),
            Path.Combine(Environment.CurrentDirectory, "models-onnx")
        };
        bool hasModels = modelDirs.Any(d => Directory.Exists(d) && Directory.EnumerateFiles(d, "*.onnx", SearchOption.TopDirectoryOnly).Any());

        string[] binDirs =
        {
            Path.Combine(AppContext.BaseDirectory, "binaries"),
            Path.Combine(userRoot, "binaries"),
            Path.Combine(Environment.CurrentDirectory, "src", "main", "binaries")
        };
        bool hasBinaries = binDirs.Any(d => Directory.Exists(d) && File.Exists(Path.Combine(d, "avcodec-61.dll")));
        return (hasModels, hasBinaries);
    }

    public static bool CanWriteDirectory(string dir)
    {
        try
        {
            Directory.CreateDirectory(dir);
            string probe = Path.Combine(dir, $".laiu_write_probe_{Environment.ProcessId}.tmp");
            File.WriteAllText(probe, "ok");
            File.Delete(probe);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static async Task<int> DownloadAndExtractBinariesArchiveAsync(
        System.Net.Http.HttpClient http,
        string repo,
        string archiveRelPath,
        long archiveSize,
        string? archiveSha256,
        string targetBinDir,
        string? filter,
        bool quiet,
        CancellationToken ct)
    {
        Directory.CreateDirectory(targetBinDir);
        string url = $"https://huggingface.co/{repo}/resolve/main/{Uri.EscapeDataString(archiveRelPath).Replace("%2F", "/")}";
        string tmpArchive = Path.Combine(targetBinDir, $"{HfBinariesArchiveName}.downloading");

        if (!quiet)
        {
            string sizeText = archiveSize > 0 ? $" ({archiveSize / 1024.0 / 1024.0:F1} MB)" : "";
            Console.WriteLine($"[Binaries] İndiriliyor: {archiveRelPath}{sizeText}...");
        }

        try
        {
            await DownloadFileVerifiedAsync(
                http, url, tmpArchive, archiveSha256, 131072, ct,
                progressLabel: quiet ? null : "Binaries.zst",
                expectedSize: archiveSize);

            if (!quiet) Console.WriteLine($"[Binaries] Zstandard (.tar.zst) arşivi ayıklanıyor -> {targetBinDir}");

            int extracted = 0;
            long totalExtractedBytes = 0;
            byte[] copyBuf = new byte[131072];
            await using (var archiveFs = File.OpenRead(tmpArchive))
            await using (var zstdStream = new System.IO.Compression.ZstandardStream(archiveFs, System.IO.Compression.CompressionMode.Decompress))
            await using (var tarReader = new System.Formats.Tar.TarReader(zstdStream))
            {
                while (await tarReader.GetNextEntryAsync(copyData: false, ct) is { } entry)
                {
                    ct.ThrowIfCancellationRequested();
                    if (entry.EntryType is not (System.Formats.Tar.TarEntryType.RegularFile or System.Formats.Tar.TarEntryType.V7RegularFile))
                        continue;

                    string fileName = Path.GetFileName(entry.Name.Replace('\\', '/'));
                    if (string.IsNullOrWhiteSpace(fileName) || !fileName.EndsWith(".dll", StringComparison.OrdinalIgnoreCase))
                        continue;
                    if (!string.IsNullOrWhiteSpace(filter) && !fileName.Contains(filter, StringComparison.OrdinalIgnoreCase))
                        continue;

                    string destPath = Path.Combine(targetBinDir, fileName);
                    string tmpDll = destPath + ".extracting";
                    if (entry.DataStream != null)
                    {
                        long entryBytes = 0;
                        await using (var outFs = File.Create(tmpDll))
                        {
                            int r;
                            while ((r = await entry.DataStream.ReadAsync(copyBuf, ct)) > 0)
                            {
                                entryBytes += r;
                                totalExtractedBytes += r;
                                if (entryBytes > MaxSingleDllBytes || totalExtractedBytes > MaxBinariesArchiveExpandedBytes)
                                    throw new InvalidOperationException("Arşiv güvenlik sınırı aşıldı (decompression bomb koruması).");
                                await outFs.WriteAsync(copyBuf.AsMemory(0, r), ct);
                            }
                        }
                        File.Move(tmpDll, destPath, overwrite: true);
                        extracted++;
                        if (!quiet) Console.WriteLine($"  ✓ {fileName}");
                    }
                }
            }

            if (!quiet) Console.WriteLine($"✓ Binaries tamamlandı: {extracted} DLL ayıklandı ({targetBinDir}).");
            return extracted;
        }
        finally
        {
            try { if (File.Exists(tmpArchive)) File.Delete(tmpArchive); } catch { }
        }
    }

    private static async Task<int> RunDownloadModelsAsync(string[] args, bool quiet, CancellationToken ct)
    {
        bool requireProgramFiles = HasFlag(args, "--program-files", "--elevated");
        string preferredModelsDir = Path.Combine(AppContext.BaseDirectory, "models-onnx");
        string preferredBinDir = Path.Combine(AppContext.BaseDirectory, "binaries");
        string targetDir = requireProgramFiles
            ? preferredModelsDir
            : ResolveWritableStorageDir(preferredModelsDir, "models-onnx", quiet);
        string binDir = requireProgramFiles
            ? preferredBinDir
            : ResolveWritableStorageDir(preferredBinDir, "binaries", quiet);
        Directory.CreateDirectory(targetDir);
        Directory.CreateDirectory(binDir);
        bool forceBinaries = HasFlag(args, "--force-binaries");
        string repo = GetOption(args, "--repo") ?? HfModelsRepo;
        if (!string.Equals(repo, HfModelsRepo, StringComparison.OrdinalIgnoreCase) && !HasFlag(args, "--allow-untrusted-repo"))
        {
            Console.Error.WriteLine($"Güvenlik: Özel repo ('{repo}') için '--allow-untrusted-repo' bayrağı gereklidir.");
            return 2;
        }
        string? filter = GetOption(args, "--filter", "-f");
        bool skipBinaries = HasFlag(args, "--no-binaries");

        using var http = new System.Net.Http.HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("LocalAIUpscaler/1.2.0");

        if (!quiet) Console.WriteLine($"[HuggingFace] {repo} listesi alınıyor...");
        string apiUrl = $"https://huggingface.co/api/models/{repo}/tree/main?recursive=true";
        string json = await http.GetStringAsync(apiUrl, ct);
        using var doc = System.Text.Json.JsonDocument.Parse(json);

        var onnxFiles = new List<(string Path, long Size, string? Sha256)>();
        (string Path, long Size, string? Sha256)? binariesArchive = null;
        foreach (var item in doc.RootElement.EnumerateArray())
        {
            if (item.TryGetProperty("type", out var typeEl) && !string.Equals(typeEl.GetString(), "file", StringComparison.OrdinalIgnoreCase))
                continue;
            if (item.TryGetProperty("path", out var pEl))
            {
                string p = pEl.GetString() ?? "";
                long sz = item.TryGetProperty("size", out var sEl) ? sEl.GetInt64() : 0;
                string? sha = TryExtractHfSha256(item);
                if (string.Equals(Path.GetFileName(p), HfBinariesArchiveName, StringComparison.OrdinalIgnoreCase))
                {
                    binariesArchive = (p, sz, sha);
                    continue;
                }
                bool isModelAsset = p.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase)
                    || p.EndsWith(".onnx.data", StringComparison.OrdinalIgnoreCase)
                    || (p.StartsWith("audiosr/", StringComparison.OrdinalIgnoreCase)
                        && (p.EndsWith(".npy", StringComparison.OrdinalIgnoreCase) || p.EndsWith("manifest.json", StringComparison.OrdinalIgnoreCase)));
                if (!isModelAsset) continue;
                if (!string.IsNullOrWhiteSpace(filter) && !p.Contains(filter, StringComparison.OrdinalIgnoreCase)) continue;
                onnxFiles.Add((p, sz, sha));
            }
        }

        bool binariesPresent = File.Exists(Path.Combine(binDir, "avcodec-61.dll"))
            || File.Exists(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler", "binaries", "avcodec-61.dll"));
        if (!skipBinaries && binariesArchive.HasValue && string.IsNullOrWhiteSpace(filter) && (forceBinaries || !binariesPresent))
        {
            await DownloadAndExtractBinariesArchiveAsync(
                http, repo, binariesArchive.Value.Path, binariesArchive.Value.Size, binariesArchive.Value.Sha256, binDir, filter: null, quiet, ct);
        }
        else if (!skipBinaries && binariesPresent && !quiet && string.IsNullOrWhiteSpace(filter))
        {
            Console.WriteLine($"[Binaries] ✓ Runtime DLL'leri zaten mevcut ({binDir}).");
        }

        if (onnxFiles.Count == 0)
        {
            Console.WriteLine("İndirilecek uygun .onnx modeli bulunamadı.");
            return 0;
        }

        int downloaded = 0, skipped = 0;
        for (int i = 0; i < onnxFiles.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var (relPath, size, sha256) = onnxFiles[i];
            string normalizedRel = relPath.Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
            string destPath = Path.Combine(targetDir, normalizedRel);
            string? destParent = Path.GetDirectoryName(destPath);
            if (!string.IsNullOrEmpty(destParent)) Directory.CreateDirectory(destParent);

            if (File.Exists(destPath) && (size <= 0 || new FileInfo(destPath).Length == size))
            {
                skipped++;
                continue;
            }

            string url = $"https://huggingface.co/{repo}/resolve/main/{Uri.EscapeDataString(relPath).Replace("%2F", "/")}";
            if (!quiet) Console.WriteLine($"[{i + 1}/{onnxFiles.Count}] İndiriliyor: {relPath} ({size / 1024.0 / 1024.0:F1} MB)...");

            string tmpPath = destPath + ".downloading";
            await DownloadFileVerifiedAsync(
                http, url, tmpPath, sha256, 81920, ct,
                progressLabel: quiet ? null : $"Model {i + 1}/{onnxFiles.Count}",
                expectedSize: size);
            if (File.Exists(destPath)) File.Delete(destPath);
            File.Move(tmpPath, destPath);
            downloaded++;
        }

        if (!quiet) Console.WriteLine($"✓ Tamamlandı: {downloaded} indirildi, {skipped} zaten mevcut ({targetDir}).");
        return 0;
    }

    private static async Task<int> RunDownloadBinariesAsync(string[] args, bool quiet, CancellationToken ct)
    {
        string targetDir = ResolveWritableStorageDir(Path.Combine(AppContext.BaseDirectory, "binaries"), "binaries", quiet);
        string repo = GetOption(args, "--repo") ?? HfModelsRepo;
        if (!string.Equals(repo, HfModelsRepo, StringComparison.OrdinalIgnoreCase) && !HasFlag(args, "--allow-untrusted-repo"))
        {
            Console.Error.WriteLine($"Güvenlik: Özel repo ('{repo}') için '--allow-untrusted-repo' bayrağı gereklidir.");
            return 2;
        }
        string? filter = GetOption(args, "--filter", "-f");

        using var http = new System.Net.Http.HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("LocalAIUpscaler/1.2.0");

        if (!quiet) Console.WriteLine($"[HuggingFace] {repo} içinde {HfBinariesArchiveName} aranıyor...");
        try
        {
            string rootJson = await http.GetStringAsync($"https://huggingface.co/api/models/{repo}/tree/main", ct);
            using var rootDoc = System.Text.Json.JsonDocument.Parse(rootJson);
            foreach (var item in rootDoc.RootElement.EnumerateArray())
            {
                if (item.TryGetProperty("path", out var pEl))
                {
                    string p = pEl.GetString() ?? "";
                    if (string.Equals(Path.GetFileName(p), HfBinariesArchiveName, StringComparison.OrdinalIgnoreCase))
                    {
                        long sz = item.TryGetProperty("size", out var sEl) ? sEl.GetInt64() : 0;
                        string? sha = TryExtractHfSha256(item);
                        await DownloadAndExtractBinariesArchiveAsync(http, repo, p, sz, sha, targetDir, filter, quiet, ct);
                        return 0;
                    }
                }
            }
        }
        catch (System.Net.Http.HttpRequestException) { }

        if (!quiet) Console.WriteLine($"[HuggingFace] {repo}/binaries listesi alınıyor...");
        string apiUrl = $"https://huggingface.co/api/models/{repo}/tree/main/binaries";
        string json;
        try
        {
            json = await http.GetStringAsync(apiUrl, ct);
        }
        catch (System.Net.Http.HttpRequestException ex)
        {
            Console.Error.WriteLine($"{HfBinariesArchiveName} veya binaries/ klasörü '{repo}' reposunda bulunamadı: {ex.Message}");
            return 1;
        }

        using var doc = System.Text.Json.JsonDocument.Parse(json);
        var dllFiles = new List<(string Path, long Size)>();
        foreach (var item in doc.RootElement.EnumerateArray())
        {
            if (item.TryGetProperty("path", out var pEl))
            {
                string p = pEl.GetString() ?? "";
                if (!p.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)) continue;
                if (!string.IsNullOrWhiteSpace(filter) && !p.Contains(filter, StringComparison.OrdinalIgnoreCase)) continue;
                long sz = item.TryGetProperty("size", out var sEl) ? sEl.GetInt64() : 0;
                dllFiles.Add((p, sz));
            }
        }

        if (dllFiles.Count == 0)
        {
            Console.WriteLine("İndirilecek uygun .dll dosyası bulunamadı.");
            return 0;
        }

        int downloaded = 0, skipped = 0;
        for (int i = 0; i < dllFiles.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var (relPath, size) = dllFiles[i];
            string fileName = Path.GetFileName(relPath);
            string destPath = Path.Combine(targetDir, fileName);

            if (File.Exists(destPath) && (size <= 0 || new FileInfo(destPath).Length == size))
            {
                skipped++;
                continue;
            }

            string url = $"https://huggingface.co/{repo}/resolve/main/{Uri.EscapeDataString(relPath).Replace("%2F", "/")}";
            if (!quiet) Console.WriteLine($"[{i + 1}/{dllFiles.Count}] İndiriliyor: {fileName} ({size / 1024.0 / 1024.0:F1} MB)...");

            string tmpPath = destPath + ".downloading";
            using (var resp = await http.GetAsync(url, System.Net.Http.HttpCompletionOption.ResponseHeadersRead, ct))
            {
                resp.EnsureSuccessStatusCode();
                await using var src = await resp.Content.ReadAsStreamAsync(ct);
                await using var dst = File.Create(tmpPath);
                await src.CopyToAsync(dst, ct);
            }
            if (File.Exists(destPath)) File.Delete(destPath);
            File.Move(tmpPath, destPath);
            downloaded++;
        }

        if (!quiet) Console.WriteLine($"Tamamlandı: {downloaded} DLL indirildi, {skipped} dosya zaten güncel ({targetDir}).");
        return 0;
    }

    private static async Task<int> RunUpdateAsync(string[] args, bool quiet, CancellationToken ct)
    {
        bool checkOnly = HasFlag(args, "--check");
        if (!quiet) Console.WriteLine($"Güncelleme kontrol ediliyor ({AutoUpdater.RepoOwner}/{AutoUpdater.RepoName})...");
        var res = await AutoUpdater.CheckForUpdatesAsync(ct);

        if (res.LatestVersion == null)
        {
            Console.WriteLine($"Güncelleme kontrolü yapılamadı (çevrimdışı olabilir). Mevcut sürüm: v{res.CurrentVersion.ToString(3)}");
            return 0;
        }

        if (!res.IsUpdateAvailable)
        {
            Console.WriteLine($"✓ Güncelsiniz: v{res.CurrentVersion.ToString(3)} (Son sürüm: {res.TagName})");
            return 0;
        }

        Console.WriteLine($"Yeni sürüm bulundu: {res.TagName} (Mevcut: v{res.CurrentVersion.ToString(3)}, MSI: {res.MsiSizeBytes / 1024.0 / 1024.0:F1} MB)");
        if (checkOnly)
            return 0;

        string msiPath = await AutoUpdater.DownloadMsiAsync(res, new Progress<double>(p =>
        {
            if (!quiet) Console.Write($"\r  İndiriliyor: {p:F0}%   ");
        }), ct);
        if (!quiet) Console.WriteLine($"\n✓ İndirildi: {msiPath}");
        Console.WriteLine("MSI yükseltmesi başlatılıyor (mevcut sürüm kaldırılıp ayarlar korunarak yeni sürüm kurulacak)...");
        AutoUpdater.LaunchMsiUpgradeAndExit(msiPath, exitCurrentApp: false);
        return 0;
    }

    private static async Task<int> RunImageAsync(
        string[] args,
        bool quiet,
        CancellationToken ct,
        OnnxDirectMlUpscaler? sharedUpscaler = null,
        string? overrideOutputDir = null)
    {
        string? input = GetOption(args, "--input", "-i");
        if (string.IsNullOrWhiteSpace(input) || !File.Exists(input))
        {
            Console.Error.WriteLine("Hata: Geçerli bir girdi görseli belirtin (-i <dosya>).");
            return 2;
        }
        input = Path.GetFullPath(input);
        string outDir = !string.IsNullOrWhiteSpace(overrideOutputDir) ? overrideOutputDir : ResolveOutputDir(args, input);
        Directory.CreateDirectory(outDir);
        string modelPath = ResolveModelPath(args, expectAudio: false);
        var device = ResolveDevice(args);
        string backend = ResolveBackend(args);
        var modelItem = ModelCatalog.Classify(Path.GetFileName(modelPath), modelPath);
        int scale = ModelCatalog.IsRestorationOrMattingModel(modelItem)
            ? 1
            : ResolveIntOption(args, "--scale", "-s", "LAIU_SCALE", 4, 1, 8);
        bool skipExisting = ResolveBool(args, "--skip-existing", "LAIU_SKIP_EXISTING");
        bool autoRename = ResolveBool(args, "--auto-rename", "LAIU_AUTO_RENAME");
        ApplyAdvancedRuntimeOptions(args);
        bool preserveMeta = AdvancedOptionsForm.PreserveMetadata;
        bool lossy = HasFlag(args, "--lossy");
        bool lossless = !lossy;
        int quality = ResolveIntOption(args, "--quality", "-q", null, 90, 1, 100);
        string format = (GetOption(args, "--format") ?? "auto").ToLowerInvariant();

        ImageProcessor.PreferredOutputFormat = format;

        string outBase = AppSettingsStore.BuildOutputBasePath(input, outDir, $"upscaled_{scale}x", AdvancedOptionsForm.AppendUpscaledSuffix);
        string probeExt = format == "auto" ? (lossy ? ".jpg" : ".png") : (format == "jpg" ? ".jpg" : $".{format}");
        string resolved = AppSettingsStore.ResolveOutputConflict(outBase + probeExt, skipExisting, autoRename, out bool skipped);
        if (skipped)
        {
            TelemetryStore.RecordSkipped();
            if (!quiet) Console.WriteLine(Loc.F("cli.skipped", resolved));
            return 0;
        }
        string targetBase = Path.Combine(Path.GetDirectoryName(resolved) ?? outDir, Path.GetFileNameWithoutExtension(resolved));

        var sw = Stopwatch.StartNew();
        OnnxDirectMlUpscaler? ownedUpscaler = null;
        try
        {
            OnnxDirectMlUpscaler upscaler;
            if (sharedUpscaler != null)
            {
                upscaler = sharedUpscaler;
            }
            else
            {
                ownedUpscaler = new OnnxDirectMlUpscaler();
                if (!quiet) Console.WriteLine($"[Görsel] Model yükleniyor: {Path.GetFileName(modelPath)} ({backend} / {device.Name})");
                ownedUpscaler.LoadModel(device, modelPath, backend);
                upscaler = ownedUpscaler;
            }

            using var src = new Bitmap(input);
            var devicesForImgUi = new[] { device };
            IProgress<(int currentTile, int totalTiles)>? imgProg = quiet ? null : new Progress<(int cur, int tot)>(p =>
            {
                double pct = p.tot > 0 ? p.cur * 100.0 / p.tot : 0;
                CliUi.WriteProgressLine($"Image {p.cur}/{p.tot}", pct, devicesForImgUi);
            });
            using var res = upscaler.UpscaleImageTiled(src, scale, 0, 0, imgProg, ct, isVideo: false);
            if (!quiet) Console.WriteLine();
            string saved = ImageProcessor.SaveWithOptions(res, targetBase, lossless, lossy, quality, preserveMeta ? input : null);
            sw.Stop();

            TelemetryStore.RecordImageCompleted(Path.GetFileNameWithoutExtension(modelPath), backend, sw.Elapsed.TotalSeconds);
            if (!quiet) Console.WriteLine(Loc.F("cli.saved_image", saved, res.Width, res.Height, sw.Elapsed.TotalSeconds));
            return 0;
        }
        finally
        {
            ownedUpscaler?.Dispose();
        }
    }

    private static async Task<int> RunVideoAsync(
        string[] args,
        bool quiet,
        CancellationToken ct,
        OnnxDirectMlUpscaler? sharedUpscaler = null,
        string? overrideOutputDir = null)
    {
        string? input = GetOption(args, "--input", "-i");
        if (string.IsNullOrWhiteSpace(input) || !File.Exists(input))
        {
            Console.Error.WriteLine("Hata: Geçerli bir girdi videosu belirtin (-i <dosya>).");
            return 2;
        }
        input = Path.GetFullPath(input);
        string outDir = !string.IsNullOrWhiteSpace(overrideOutputDir) ? overrideOutputDir : ResolveOutputDir(args, input);
        Directory.CreateDirectory(outDir);
        string modelPath = ResolveModelPath(args, expectAudio: false);
        var device = ResolveDevice(args);
        string backend = ResolveBackend(args);
        int scale = ResolveIntOption(args, "--scale", "-s", "LAIU_SCALE", 2, 1, 8);
        bool skipExisting = ResolveBool(args, "--skip-existing", "LAIU_SKIP_EXISTING");
        bool autoRename = ResolveBool(args, "--auto-rename", "LAIU_AUTO_RENAME");
        ApplyAdvancedRuntimeOptions(args);

        var encSettings = ResolveVideoEncoderSettings(args);
        string container = encSettings.ContainerFormat;

        string outBase = AppSettingsStore.BuildOutputBasePath(input, outDir, $"upscaled_{scale}x", AdvancedOptionsForm.AppendUpscaledSuffix);
        string outPath = $"{outBase}.{container}";
        outPath = AppSettingsStore.ResolveOutputConflict(outPath, skipExisting, autoRename, out bool skipped);
        if (skipped)
        {
            TelemetryStore.RecordSkipped();
            if (!quiet) Console.WriteLine($"[Atlandı] Mevcut dosya korundu: {outPath}");
            return 0;
        }

        var sw = Stopwatch.StartNew();
        OnnxDirectMlUpscaler? ownedUpscaler = null;
        try
        {
            OnnxDirectMlUpscaler upscaler;
            if (sharedUpscaler != null)
            {
                upscaler = sharedUpscaler;
            }
            else
            {
                ownedUpscaler = new OnnxDirectMlUpscaler();
                if (!quiet) Console.WriteLine($"[Video] Model yükleniyor: {Path.GetFileName(modelPath)} ({backend} / {device.Name})");
                ownedUpscaler.LoadModel(device, modelPath, backend);
                upscaler = ownedUpscaler;
            }

            var vp = new VideoProcessor(upscaler);
            var vi = vp.GetVideoInfo(input);
            long totalFrames = vi?.TotalFrames ?? 0;
            var entry = ModelCatalog.Classify(Path.GetFileName(modelPath), modelPath);
            bool isInterp = entry.ModelType == "Frame Interpolate";

            var devicesForUi = new[] { device };
            int lastPct = -1;
            var prog = new Progress<VideoProcessor.VideoProcessingProgress>(p =>
            {
                if (quiet) return;
                int pct = (int)Math.Clamp(p.Percentage, 0, 100);
                if (pct != lastPct)
                {
                    lastPct = pct;
                    CliUi.WriteProgressLine($"Video {p.CurrentFrame}/{p.TotalFrames}", pct, devicesForUi);
                }
            });

            int doneFrames = await vp.UpscaleVideoAsync(input, outPath, scale, 0, 0, encSettings, null, prog, ct);
            if (!quiet) Console.WriteLine();
            sw.Stop();

            TelemetryStore.RecordVideoCompleted(Path.GetFileNameWithoutExtension(modelPath), backend, sw.Elapsed.TotalSeconds, doneFrames > 0 ? doneFrames : totalFrames, isInterp);
            if (!quiet) Console.WriteLine(Loc.F("cli.saved_video", outPath, sw.Elapsed.TotalSeconds));
            return 0;
        }
        finally
        {
            ownedUpscaler?.Dispose();
        }
    }

    private static async Task<int> RunAudioAsync(
        string[] args,
        bool quiet,
        CancellationToken ct,
        string? overrideOutputDir = null)
    {
        string? input = GetOption(args, "--input", "-i");
        if (string.IsNullOrWhiteSpace(input) || !File.Exists(input))
        {
            Console.Error.WriteLine("Hata: Geçerli bir girdi ses/video dosyası belirtin (-i <dosya>).");
            return 2;
        }
        input = Path.GetFullPath(input);
        string outDir = !string.IsNullOrWhiteSpace(overrideOutputDir) ? overrideOutputDir : ResolveOutputDir(args, input);
        Directory.CreateDirectory(outDir);
        string modelPath = ResolveModelPath(args, expectAudio: true);
        var device = ResolveDevice(args);
        string backend = ResolveBackend(args);
        bool skipExisting = ResolveBool(args, "--skip-existing", "LAIU_SKIP_EXISTING");
        bool autoRename = ResolveBool(args, "--auto-rename", "LAIU_AUTO_RENAME");
        ApplyAdvancedRuntimeOptions(args);
        var settings = ResolveAudioSettings(args);
        int sr = settings.TargetSampleRate;
        int bits = settings.BitDepth;
        string format = settings.OutputFormat;

        string ext = format switch
        {
            "wavpack" => ".wv",
            "alac" or "aac" => ".m4a",
            _ => $".{format}"
        };
        string outBase = AppSettingsStore.BuildOutputBasePath(input, outDir, $"ai_{sr / 1000}k", AdvancedOptionsForm.AppendUpscaledSuffix);
        string outPath = $"{outBase}{ext}";
        outPath = AppSettingsStore.ResolveOutputConflict(outPath, skipExisting, autoRename, out bool skipped);
        if (skipped)
        {
            TelemetryStore.RecordSkipped();
            if (!quiet) Console.WriteLine($"[Atlandı] Mevcut dosya korundu: {outPath}");
            return 0;
        }

        var sw = Stopwatch.StartNew();
        if (!quiet) Console.WriteLine($"[Ses] Model: {Path.GetFileName(modelPath)} | Hedef: {sr} Hz • {bits}-bit • {format} • HF={settings.HighFreqBlend:P0}");
        var devicesForAudioUi = new[] { device };
        int lastPct = -1;
        var prog = new Progress<(double percent, string status)>(p =>
        {
            if (quiet) return;
            int pct = (int)Math.Clamp(p.percent, 0, 100);
            if (pct != lastPct)
            {
                lastPct = pct;
                CliUi.WriteProgressLine("Audio AI", p.percent, devicesForAudioUi);
            }
        });

        var res = await AudioProcessor.ProcessAudioFileAsync(input, outPath, modelPath, device, backend, settings, prog, ct);
        if (!quiet) Console.WriteLine();
        sw.Stop();

        TelemetryStore.RecordAudioCompleted(Path.GetFileNameWithoutExtension(modelPath), backend, sw.Elapsed.TotalSeconds, res.Duration.TotalSeconds);
        if (!quiet) Console.WriteLine(Loc.F("cli.saved_audio", res.OutputPath, res.AfterSampleRate, sw.Elapsed.TotalSeconds));
        return 0;
    }

    public static List<string> CollectBatchFiles(
        string folder,
        string mode,
        bool recursive,
        IReadOnlyList<string>? excludePatterns = null)
    {
        string rootFull = Path.GetFullPath(folder);
        var files = BatchDirectoryScanner.EnumerateSupportedFiles(rootFull, mode, excludedFiles: null, recursive: recursive);
        if (excludePatterns == null || excludePatterns.Count == 0)
            return files;

        var filtered = new List<string>(files.Count);
        foreach (string f in files)
        {
            string fileName = Path.GetFileName(f);
            string relPath = Path.GetRelativePath(rootFull, f).Replace('\\', '/');
            bool excluded = false;
            foreach (string rawPat in excludePatterns)
            {
                string pat = rawPat.Trim().Replace('\\', '/');
                if (string.IsNullOrEmpty(pat)) continue;
                if (System.IO.Enumeration.FileSystemName.MatchesSimpleExpression(pat, fileName, ignoreCase: true)
                    || System.IO.Enumeration.FileSystemName.MatchesSimpleExpression(pat, relPath, ignoreCase: true)
                    || relPath.Split('/').Any(seg => System.IO.Enumeration.FileSystemName.MatchesSimpleExpression(pat, seg, ignoreCase: true)))
                {
                    excluded = true;
                    break;
                }
            }
            if (!excluded)
                filtered.Add(f);
        }
        return filtered;
    }

    private static List<string> GetMultiOptionValues(string[] args, params string[] keys)
    {
        var values = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            foreach (var k in keys)
            {
                string? raw = null;
                if (args[i].Equals(k, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    raw = args[i + 1];
                    i++;
                }
                else if (args[i].StartsWith(k + "=", StringComparison.OrdinalIgnoreCase))
                {
                    raw = args[i].Substring(k.Length + 1);
                }

                if (!string.IsNullOrWhiteSpace(raw))
                {
                    foreach (var part in raw.Split(new[] { ',', ';' }, StringSplitOptions.RemoveEmptyEntries))
                        values.Add(part.Trim());
                }
            }
        }
        return values;
    }

    private static async Task<int> RunBatchAsync(string[] args, bool quiet, CancellationToken ct)
    {
        string? folder = GetOption(args, "--input", "-i");
        if (string.IsNullOrWhiteSpace(folder) || !Directory.Exists(folder))
        {
            Console.Error.WriteLine("Hata: Geçerli bir girdi klasörü belirtin (-i <klasör>).");
            return 2;
        }
        folder = Path.GetFullPath(folder);

        string typeRaw = (GetOption(args, "--type", "-t") ?? "image").ToLowerInvariant();
        string mode = typeRaw switch
        {
            "audio" or "ses" => "Audio",
            "video" => "Video",
            _ => "Image"
        };

        bool recursive = HasFlag(args, "--recursive", "-r");
        var excludes = GetMultiOptionValues(args, "--exclude", "-x");
        var files = CollectBatchFiles(folder, mode, recursive, excludes);
        if (files.Count == 0)
        {
            Console.WriteLine(Loc.T("cli.batch.empty"));
            return 0;
        }

        string? explicitOutRoot = GetOption(args, "--output", "-o") ?? Environment.GetEnvironmentVariable("LAIU_OUTPUT");
        if (!string.IsNullOrWhiteSpace(explicitOutRoot))
            explicitOutRoot = Path.GetFullPath(explicitOutRoot);

        if (!quiet) Console.WriteLine(CliUi.Pumpkin(Loc.F("cli.batch.start", mode, files.Count), bold: true));

        // Load visual/video ONNX model ONCE for continuous zero-reload batch execution (matches GUI)
        OnnxDirectMlUpscaler? sharedUpscaler = null;
        try
        {
            if (mode is "Image" or "Video")
            {
                string modelPath = ResolveModelPath(args, expectAudio: false);
                var device = ResolveDevice(args);
                string backend = ResolveBackend(args);
                ApplyAdvancedRuntimeOptions(args);

                sharedUpscaler = new OnnxDirectMlUpscaler();
                if (!quiet) Console.WriteLine(CliUi.PurpleLight($"[Toplu {mode}] Model tek oturum için yükleniyor: {Path.GetFileName(modelPath)} ({backend} / {device.Name})", bold: true));
                sharedUpscaler.LoadModel(device, modelPath, backend);
            }

            int ok = 0, fail = 0;
            for (int i = 0; i < files.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                string file = files[i];
                if (!quiet) Console.WriteLine($"\n{CliUi.PumpkinLight($"[{i + 1}/{files.Count}]", bold: true)} {CliUi.Text(Path.GetRelativePath(folder, file))}");

                string? fileOutDir = null;
                if (!string.IsNullOrWhiteSpace(explicitOutRoot))
                {
                    string relDir = Path.GetRelativePath(folder, Path.GetDirectoryName(file) ?? folder);
                    fileOutDir = (recursive && relDir != "." && !string.IsNullOrEmpty(relDir))
                        ? Path.Combine(explicitOutRoot, relDir)
                        : explicitOutRoot;
                }

                var subArgs = ReplaceInputArg(args.Skip(1).ToArray(), file);
                int rc = mode switch
                {
                    "Audio" => await RunAudioAsync(subArgs, quiet, ct, fileOutDir),
                    "Video" => await RunVideoAsync(subArgs, quiet, ct, sharedUpscaler, fileOutDir),
                    _ => await RunImageAsync(subArgs, quiet, ct, sharedUpscaler, fileOutDir)
                };
                if (rc == 0) ok++; else fail++;
            }

            TelemetryStore.RecordBatchCompleted();
            if (!quiet) Console.WriteLine(CliUi.Green(Loc.F("cli.batch.done", ok, fail), bold: true));
            return fail == 0 ? 0 : 1;
        }
        finally
        {
            sharedUpscaler?.Dispose();
        }
    }

    // ==================== HELPER PARSERS ====================

    public static void ApplyAdvancedRuntimeOptions(string[] args)
    {
        AdvancedOptionsForm.TileProcessing = !ResolveBool(args, "--no-tile", "LAIU_NO_TILE");
        AdvancedOptionsForm.AiAlphaUpscale = !ResolveBool(args, "--no-ai-alpha", "LAIU_NO_AI_ALPHA");
        AdvancedOptionsForm.AppendUpscaledSuffix = !ResolveBool(args, "--no-suffix", "LAIU_NO_SUFFIX");
        AdvancedOptionsForm.PreserveMetadata = !ResolveBool(args, "--no-meta", "LAIU_NO_META");

        string? cutoutRaw = (GetOption(args, "--alpha-cutout") ?? Environment.GetEnvironmentVariable("LAIU_ALPHA_CUTOUT"))?.Trim().ToLowerInvariant();
        if (!string.IsNullOrEmpty(cutoutRaw))
        {
            AdvancedOptionsForm.AlphaCutoutMode = cutoutRaw switch
            {
                "off" or "0" or "false" or "none" => 0,
                "force" or "2" => 2,
                _ => 1 // auto
            };
        }

        if (GetOption(args, "--matting-bleed") != null || Environment.GetEnvironmentVariable("LAIU_MATTING_BLEED") != null)
            AdvancedOptionsForm.MattingBleedThresholdPercent = ResolveIntOption(args, "--matting-bleed", null, "LAIU_MATTING_BLEED", 30, 0, 100);

        string? pngRaw = (GetOption(args, "--png-mode") ?? Environment.GetEnvironmentVariable("LAIU_PNG_MODE"))?.Trim().ToLowerInvariant();
        if (!string.IsNullOrEmpty(pngRaw))
        {
            ImageProcessor.PngMode = pngRaw switch
            {
                "fast" or "0" => PngCompressionMode.Fast,
                "max" or "maximum" or "2" => PngCompressionMode.Maximum,
                _ => PngCompressionMode.Balanced
            };
        }
    }

    public static VideoProcessor.EncoderSettings ResolveVideoEncoderSettings(string[] args)
    {
        string codec = VideoProcessor.ResolveEncoderName(GetOption(args, "--codec") ?? "libx265");
        string container = (GetOption(args, "--container") ?? "mp4").TrimStart('.').ToLowerInvariant();
        int crf = ResolveIntOption(args, "--crf", null, null, 18, 0, 51);
        int? crfMax = ResolveNullableIntOption(args, "--crf-max", 0, 51);
        string pixFmt = GetOption(args, "--pix-fmt") ?? "yuv420p10le";

        var preset = FFMediaToolkit.Encoding.EncoderPreset.Slow;
        string? presetRaw = GetOption(args, "--preset");
        if (!string.IsNullOrWhiteSpace(presetRaw) && Enum.TryParse<FFMediaToolkit.Encoding.EncoderPreset>(presetRaw, ignoreCase: true, out var parsedPreset))
            preset = parsedPreset;

        int bitrate = ParseBitrateBps(GetOption(args, "--bitrate"));
        int gop = ResolveIntOption(args, "--gop", null, null, 250, 1, 10000);
        int? bframes = ResolveNullableIntOption(args, "--bframes", 0, 16);
        string tune = GetOption(args, "--tune") ?? string.Empty;
        string profile = GetOption(args, "--profile") ?? string.Empty;
        string level = GetOption(args, "--level") ?? string.Empty;
        int? minQp = ResolveNullableIntOption(args, "--min-qp", 0, 51);
        int? maxQp = ResolveNullableIntOption(args, "--max-qp", 0, 51);
        int? qp = ResolveNullableIntOption(args, "--qp", 0, 51);
        int? sceneCut = ResolveNullableIntOption(args, "--scene-cut", 0, 255);
        int? refs = ResolveNullableIntOption(args, "--refs", 1, 64);

        return VideoProcessor.EncoderSettings.HighQuality with
        {
            CodecName = codec,
            ContainerFormat = container,
            Crf = crf,
            CrfMax = crfMax,
            Bitrate = bitrate,
            Preset = preset,
            PixelFormat = pixFmt,
            GopSize = gop,
            MaxBFrames = bframes ?? VideoProcessor.EncoderSettings.HighQuality.MaxBFrames,
            Tune = tune,
            Profile = profile,
            Level = level,
            MinQp = minQp,
            MaxQp = maxQp,
            Qp = qp,
            SceneDetection = sceneCut ?? VideoProcessor.EncoderSettings.HighQuality.SceneDetection,
            ReferenceFrames = refs ?? VideoProcessor.EncoderSettings.HighQuality.ReferenceFrames
        };
    }

    public static AudioProcessingSettings ResolveAudioSettings(string[] args)
    {
        int sr = ResolveIntOption(args, "--sr", null, "LAIU_AUDIO_SR", 96000, 48000, 192000);
        int bits = ResolveIntOption(args, "--bits", null, "LAIU_AUDIO_BITS", 24, 16, 32);
        string format = (GetOption(args, "--format") ?? Environment.GetEnvironmentVariable("LAIU_AUDIO_FMT") ?? "flac").ToLowerInvariant();
        bool useSoxr = !HasFlag(args, "--no-soxr");
        float hfBlend = ResolveFloatOption(args, "--hf-blend", "LAIU_AUDIO_HF_BLEND", 1.0f, 0.0f, 1.0f);
        bool normalizePeak = !ResolveBool(args, "--no-normalize", "LAIU_AUDIO_NO_NORMALIZE");

        return new AudioProcessingSettings(
            TargetSampleRate: sr,
            BitDepth: bits,
            OutputFormat: format,
            UseLibSoxr: useSoxr,
            SoxrPrecision: useSoxr ? 28.0 : 20.0,
            HighFreqBlend: hfBlend,
            NormalizePeak: normalizePeak);
    }

    private static int? ResolveNullableIntOption(string[] args, string flag, int min, int max)
    {
        string? raw = GetOption(args, flag);
        return int.TryParse(raw, out int v) ? Math.Clamp(v, min, max) : null;
    }

    private static float ResolveFloatOption(string[] args, string flag, string? envKey, float fallback, float min, float max)
    {
        string? raw = GetOption(args, flag);
        if (string.IsNullOrWhiteSpace(raw) && !string.IsNullOrEmpty(envKey))
            raw = Environment.GetEnvironmentVariable(envKey);
        return float.TryParse(raw, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v)
            ? Math.Clamp(v, min, max)
            : fallback;
    }

    private static int ParseBitrateBps(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return 0;
        string s = raw.Trim().ToLowerInvariant();
        long mult = 1;
        if (s.EndsWith("m")) { mult = 1_000_000; s = s[..^1]; }
        else if (s.EndsWith("k")) { mult = 1_000; s = s[..^1]; }
        return double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double val) && val > 0
            ? (int)Math.Clamp(val * mult, 0, 200_000_000)
            : 0;
    }

    private static List<(string File, string Path, ModelItem Entry)> DiscoverModels()
    {
        var dirs = new[]
        {
            Path.Combine(AppContext.BaseDirectory, "models-onnx"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler", "models-onnx"),
            Path.Combine(Environment.CurrentDirectory, "models-onnx"),
            Path.Combine(Environment.CurrentDirectory, "src", "main", "models-onnx"),
            Path.Combine(AppContext.BaseDirectory, "onnx"),
            Path.Combine(Environment.CurrentDirectory, "onnx")
        }.Distinct(StringComparer.OrdinalIgnoreCase);

        var result = new List<(string File, string Path, ModelItem Entry)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var d in dirs)
        {
            if (!Directory.Exists(d)) continue;
            foreach (var f in Directory.EnumerateFiles(d, "*.onnx", SearchOption.AllDirectories))
            {
                string name = Path.GetFileName(f);
                if (ModelCatalog.IsHiddenCompanionModel(name)) continue;
                if (!seen.Add(name)) continue;
                result.Add((name, f, ModelCatalog.Classify(name, f)));
            }
        }
        return result.OrderBy(m => m.Entry.DisplayName, StringComparer.OrdinalIgnoreCase).ToList();
    }

    private static string ResolveModelPath(string[] args, bool expectAudio)
    {
        string? raw = GetOption(args, "--model", "-m") ?? Environment.GetEnvironmentVariable("LAIU_MODEL");
        if (!string.IsNullOrWhiteSpace(raw) && File.Exists(raw))
            return Path.GetFullPath(raw);

        var models = DiscoverModels()
            .Where(m => expectAudio ? ModelCatalog.IsAudioModel(m.Entry) : !ModelCatalog.IsAudioModel(m.Entry))
            .ToList();

        if (!string.IsNullOrWhiteSpace(raw))
        {
            var match = models.FirstOrDefault(m =>
                m.File.Contains(raw, StringComparison.OrdinalIgnoreCase)
                || m.Entry.DisplayName.Contains(raw, StringComparison.OrdinalIgnoreCase));
            if (match.Path != null) return match.Path;
            throw new FileNotFoundException($"Model bulunamadı: '{raw}' (listelemek için: LAIU models)");
        }

        if (models.Count > 0) return models[0].Path;
        throw new FileNotFoundException("models-onnx/ klasöründe uygun ONNX modeli bulunamadı.");
    }

    private static DeviceEnumerator.DeviceInfo ResolveDevice(string[] args)
    {
        var devices = DeviceEnumerator.EnumerateDevices();
        string? raw = GetOption(args, "--device", "-d") ?? Environment.GetEnvironmentVariable("LAIU_DEVICE");
        if (!string.IsNullOrWhiteSpace(raw))
        {
            if (int.TryParse(raw, out int idx) && idx >= 0 && idx < devices.Count)
                return devices[idx];
            var byName = devices.FirstOrDefault(d => d.Name.Contains(raw, StringComparison.OrdinalIgnoreCase)
                                                  || d.DisplayName.Contains(raw, StringComparison.OrdinalIgnoreCase));
            if (byName != null) return byName;
            throw new InvalidOperationException($"Cihaz bulunamadı: '{raw}' (listelemek için: LAIU devices)");
        }
        return DeviceEnumerator.SelectBestDevice(devices)
            ?? throw new InvalidOperationException("Kullanılabilir hesaplama cihazı bulunamadı.");
    }

    private static string ResolveBackend(string[] args) =>
        GetOption(args, "--backend", "-b")
        ?? Environment.GetEnvironmentVariable("LAIU_BACKEND")
        ?? "TensorRT";

    private static string ResolveOutputDir(string[] args, string inputPath)
    {
        string? raw = GetOption(args, "--output", "-o") ?? Environment.GetEnvironmentVariable("LAIU_OUTPUT");
        string dir = string.IsNullOrWhiteSpace(raw)
            ? (Path.GetDirectoryName(inputPath) ?? Environment.CurrentDirectory)
            : Path.GetFullPath(raw);
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static int ResolveIntOption(string[] args, string longFlag, string? shortFlag, string? envKey, int fallback, int min, int max)
    {
        string? raw = shortFlag != null ? GetOption(args, longFlag, shortFlag) : GetOption(args, longFlag);
        if (string.IsNullOrWhiteSpace(raw) && !string.IsNullOrEmpty(envKey))
            raw = Environment.GetEnvironmentVariable(envKey);
        return int.TryParse(raw, out int val) ? Math.Clamp(val, min, max) : fallback;
    }

    private static bool ResolveBool(string[] args, string flag, string envKey) =>
        HasFlag(args, flag) || IsEnvTrue(envKey);

    private static bool IsEnvTrue(string key)
    {
        string? v = Environment.GetEnvironmentVariable(key);
        return v != null && (v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase) || v.Equals("yes", StringComparison.OrdinalIgnoreCase));
    }

    private static bool HasFlag(string[] args, params string[] flags) =>
        args.Any(a => flags.Any(f => a.Equals(f, StringComparison.OrdinalIgnoreCase)));

    private static string? GetOption(string[] args, params string[] keys)
    {
        for (int i = 0; i < args.Length; i++)
        {
            foreach (var k in keys)
            {
                if (args[i].Equals(k, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    return args[i + 1];
                if (args[i].StartsWith(k + "=", StringComparison.OrdinalIgnoreCase))
                    return args[i].Substring(k.Length + 1);
            }
        }
        return null;
    }

    private static string[] ReplaceInputArg(string[] args, string newInput)
    {
        var list = new List<string>();
        bool replaced = false;
        for (int i = 0; i < args.Length; i++)
        {
            if ((args[i].Equals("-i", StringComparison.OrdinalIgnoreCase) || args[i].Equals("--input", StringComparison.OrdinalIgnoreCase)) && i + 1 < args.Length)
            {
                list.Add("-i");
                list.Add(newInput);
                i++;
                replaced = true;
            }
            else if (args[i].StartsWith("--input=", StringComparison.OrdinalIgnoreCase))
            {
                list.Add("-i");
                list.Add(newInput);
                replaced = true;
            }
            else
            {
                list.Add(args[i]);
            }
        }
        if (!replaced) { list.Add("-i"); list.Add(newInput); }
        return list.ToArray();
    }
}
