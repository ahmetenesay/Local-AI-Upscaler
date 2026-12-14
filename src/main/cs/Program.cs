using System.Globalization;
using System.Reflection;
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
    [STAThread]
    static int Main(string[] args)
    {
        if (CliRunner.ShouldRunCli(args))
        {
            CliRunner.AttachParentConsoleIfNeeded();
            try { Console.OutputEncoding = System.Text.Encoding.UTF8; } catch { }
            Loc.Initialize();
            return CliRunner.RunAsync(args).GetAwaiter().GetResult();
        }

        try { Console.OutputEncoding = System.Text.Encoding.UTF8; } catch { }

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
