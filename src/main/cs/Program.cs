using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace LocalAIUpscaler;

/// <summary>
/// Central localization manager that auto-detects the OS language and loads
/// all UI strings from src/main/languages/*.json files.
/// </summary>
public static class Loc
{
    private static readonly Dictionary<string, string> _strings = new(StringComparer.OrdinalIgnoreCase);
    public static string CurrentLanguage { get; private set; } = "en";

    public static void Initialize(string? forceLang = null)
    {
        _strings.Clear();

        string osLang = string.IsNullOrWhiteSpace(forceLang)
            ? CultureInfo.CurrentUICulture.TwoLetterISOLanguageName.ToLowerInvariant()
            : forceLang.ToLowerInvariant();

        // Load the English base dictionary first (safe fallback for missing keys)
        LoadLanguageFile("en");

        if (osLang != "en" && LoadLanguageFile(osLang))
        {
            CurrentLanguage = osLang;
        }
        else
        {
            CurrentLanguage = "en";
        }

        AppLogger.Info("Lokalizasyon yüklendi: OS='{0}' -> Aktif Dil='{1}' ({2} anahtar)",
            CultureInfo.CurrentUICulture.Name, CurrentLanguage, _strings.Count);
    }

    private static bool LoadLanguageFile(string langCode)
    {
        try
        {
            string? json = null;

            string[] candidatePaths =
            {
                Path.Combine(AppContext.BaseDirectory, "languages", $"{langCode}.json"),
                Path.Combine(Environment.CurrentDirectory, "src", "main", "languages", $"{langCode}.json")
            };

            foreach (var p in candidatePaths)
            {
                if (File.Exists(p))
                {
                    json = File.ReadAllText(p);
                    break;
                }
            }

            if (json == null)
            {
                var asm = Assembly.GetExecutingAssembly();
                string resName = $"LocalAIUpscaler.languages.{langCode}.json";
                using var stream = asm.GetManifestResourceStream(resName);
                if (stream != null)
                {
                    using var reader = new StreamReader(stream);
                    json = reader.ReadToEnd();
                }
            }

            if (string.IsNullOrWhiteSpace(json))
                return false;

            var dict = JsonSerializer.Deserialize<Dictionary<string, string>>(json);
            if (dict == null || dict.Count == 0)
                return false;

            foreach (var kv in dict)
                _strings[kv.Key] = kv.Value;

            return true;
        }
        catch (Exception ex)
        {
            AppLogger.Warn("Dil dosyası yüklenemedi ({0}): {1}", langCode, ex.Message);
            return false;
        }
    }

    public static string T(string key) => _strings.TryGetValue(key, out var val) ? val : key;

    public static string F(string key, params object[] args)
    {
        string fmt = T(key);
        try { return string.Format(fmt, args); }
        catch { return fmt; }
    }
}

static class Program
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AddDllDirectory(string newDirectory);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool SetDllDirectory(string lpPathName);

    private static bool IsSystemNvidiaSdkPath(string dir)
    {
        string norm = dir.Replace('/', '\\');
        return norm.Contains("\\NVIDIA GPU Computing Toolkit\\CUDA", StringComparison.OrdinalIgnoreCase)
            || norm.Contains("\\NVIDIA\\CUDNN", StringComparison.OrdinalIgnoreCase)
            || norm.Contains("\\NVIDIA\\TensorRT", StringComparison.OrdinalIgnoreCase);
    }

    private static void RegisterNvidiaNativePaths()
    {
        try
        {
            // Strictly lock native DLL resolution to the app's own binaries folder
            // (do NOT pull DLLs from system-installed CUDA/cuDNN/TensorRT SDKs).
            string localBin = Path.Combine(AppContext.BaseDirectory, "binaries");
            string userBin = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "LocalAIUpscaler",
                "binaries");
            string srcBin = Path.Combine(Environment.CurrentDirectory, "src", "main", "binaries");
            string? targetBin = Directory.Exists(localBin) && Directory.EnumerateFiles(localBin, "*.dll").Any()
                ? localBin
                : (Directory.Exists(userBin) && Directory.EnumerateFiles(userBin, "*.dll").Any()
                    ? userBin
                    : (Directory.Exists(localBin) ? localBin : (Directory.Exists(srcBin) ? srcBin : null)));

            string curPath = Environment.GetEnvironmentVariable("PATH", EnvironmentVariableTarget.Process) ?? string.Empty;
            var filteredParts = curPath
                .Split(';', StringSplitOptions.RemoveEmptyEntries)
                .Where(d => !IsSystemNvidiaSdkPath(d))
                .ToList();

            if (targetBin != null)
            {
                filteredParts.RemoveAll(d => string.Equals(d, targetBin, StringComparison.OrdinalIgnoreCase));
                filteredParts.Insert(0, targetBin);
                Environment.SetEnvironmentVariable("PATH", string.Join(";", filteredParts), EnvironmentVariableTarget.Process);

                try { SetDllDirectory(targetBin); } catch { }
                try { AddDllDirectory(targetBin); } catch { }

                AppLogger.Info("Yerel binaries dizini kilitlendi (sistem SDK yolları dışlandı): {0}", targetBin);
            }
            else
            {
                Environment.SetEnvironmentVariable("PATH", string.Join(";", filteredParts), EnvironmentVariableTarget.Process);
                AppLogger.Warn("Yerel 'binaries' dizini bulunamadı; sistem SDK yolları yine de dışlandı.");
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Yerel binaries yolu kilitleme uyarısı: {0}", ex.Message);
        }
    }

    [STAThread]
    static int Main(string[] args)
    {
        if (CliRunner.ShouldRunCli(args))
        {
            CliRunner.AttachParentConsoleIfNeeded();
            try { Console.OutputEncoding = System.Text.Encoding.UTF8; } catch { }
            RegisterNvidiaNativePaths();
            Loc.Initialize();
            return CliRunner.RunAsync(args).GetAwaiter().GetResult();
        }

        try { Console.OutputEncoding = System.Text.Encoding.UTF8; } catch { }

        // First-run / self-healing asset check: if ONNX models or runtime binaries are missing,
        // open the Halloween console instead of the main window and install directly into the app folder (via UAC if needed).
        if (!string.Equals(Environment.GetEnvironmentVariable("LAIU_SKIP_AUTO_DOWNLOAD"), "1", StringComparison.Ordinal))
        {
            var (hasModels, hasBinaries) = CliRunner.CheckInstalledAssets();
            if (!hasModels || !hasBinaries)
            {
                bool canWriteAppDir = CliRunner.CanWriteDirectory(AppContext.BaseDirectory);
                string? exePath = Environment.ProcessPath;
                if (!canWriteAppDir && !string.IsNullOrEmpty(exePath) && File.Exists(exePath))
                {
                    try
                    {
                        var proc = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(exePath, "download-models --elevated")
                        {
                            UseShellExecute = true,
                            Verb = "runas"
                        });
                        proc?.WaitForExit();
                    }
                    catch
                    {
                        // User declined UAC — fall back to %LOCALAPPDATA% download in console
                        CliRunner.AttachParentConsoleIfNeeded();
                        Loc.Initialize();
                        CliRunner.RunAsync(new[] { "download-models" }).GetAwaiter().GetResult();
                    }
                }
                else
                {
                    CliRunner.AttachParentConsoleIfNeeded();
                    Loc.Initialize();
                    CliRunner.RunAsync(new[] { "download-models" }).GetAwaiter().GetResult();
                }
            }
        }

        RegisterNvidiaNativePaths();

        // Initialize logger — verbose logs in Debug mode
        AppLogger.Verbose = true;
        AppLogger.Section("Local AI Upscaler Başlatılıyor");
        AppLogger.Info(".NET Sürümü: {0}", Environment.Version);
        AppLogger.Info("Platform: {0}", Environment.Is64BitProcess ? "x64" : "x86");
        CpuTopologyScheduler.LogTopology();
        CpuTopologyScheduler.PinCurrentThreadToECores();

        Loc.Initialize();

        ApplicationConfiguration.Initialize();
        Application.Run(new MainForm());
        return 0;
    }
}
