using System.Diagnostics;
using System.Text;

namespace LocalAIUpscaler;

/// <summary>
/// Central, low-level event logging system used across the application.
/// Manages both optional console output and daily rolling, thread-ID-tagged,
/// low-overhead log files under %LOCALAPPDATA%\LocalAIUpscaler\logs\.
/// </summary>
public static class AppLogger
{
    private const long MaxFileSizeBytes = 8L * 1024 * 1024; // 8 MB / file
    private const int RetentionDays = 14;

    private static readonly object s_lock = new();
    private static bool s_verbose;
    private static bool s_consoleEnabled = true;
    private static bool s_fileEnabled = true;
    private static string s_logDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAIUpscaler",
        "logs");
    private static StreamWriter? s_writer;
    private static string s_currentDateKey = string.Empty;
    private static string s_currentFilePath = string.Empty;
    private static long s_currentFileSize;
    private static bool s_cleanupDone;

    static AppLogger()
    {
        AppDomain.CurrentDomain.ProcessExit += (_, _) => FlushAndClose();
    }

    public static bool Verbose
    {
        get => s_verbose;
        set => s_verbose = value;
    }

    public static bool ConsoleOutputEnabled
    {
        get => s_consoleEnabled;
        set => s_consoleEnabled = value;
    }

    public static bool FileLoggingEnabled
    {
        get => s_fileEnabled;
        set => s_fileEnabled = value;
    }

    public static string LogDirectory => s_logDir;

    public static string CurrentLogFilePath
    {
        get
        {
            lock (s_lock)
                return s_currentFilePath;
        }
    }

    public static void UseCustomDirectoryForTests(string directory)
    {
        lock (s_lock)
        {
            FlushAndCloseLocked();
            s_logDir = directory;
            s_cleanupDone = false;
            s_currentDateKey = string.Empty;
            s_currentFilePath = string.Empty;
            s_currentFileSize = 0;
        }
    }

    public static void Info(string message) => WriteLine("INFO", message, flush: false);
    public static void Info(string format, params object[] args) => Info(string.Format(format, args));

    public static void Warn(string message) => WriteLine("WARN", message, flush: true);
    public static void Warn(string format, params object[] args) => Warn(string.Format(format, args));

    public static void Error(string message) => WriteLine("ERROR", message, flush: true);
    public static void Error(string format, params object[] args) => Error(string.Format(format, args));

    public static void Error(Exception ex, string context = "")
    {
        string msg = string.IsNullOrEmpty(context) ? ex.Message : $"{context}: {ex.Message}";
        WriteLine("ERROR", msg, flush: true);
        if (!string.IsNullOrEmpty(ex.StackTrace))
            WriteLine("ERROR", ex.StackTrace, flush: true, fileOnly: !s_verbose);
    }

    public static void Debug(string message)
    {
        if (s_verbose)
            WriteLine("DEBUG", message, flush: false);
    }

    public static void Debug(string format, params object[] args)
    {
        if (s_verbose)
            WriteLine("DEBUG", string.Format(format, args), flush: false);
    }

    public static void Section(string title) => WriteLine("====", $"=== {title} ===", flush: true);

    public static Stopwatch StartTimer(string label)
    {
        var sw = Stopwatch.StartNew();
        Debug("⏱ {0} başladı", label);
        return sw;
    }

    public static void StopTimer(Stopwatch sw, string label)
    {
        sw.Stop();
        Info("⏱ {0}: {1:F2} ms", label, sw.ElapsedMilliseconds);
    }

    public static void Flush()
    {
        lock (s_lock)
        {
            try { s_writer?.Flush(); } catch { }
        }
    }

    public static void FlushAndClose()
    {
        lock (s_lock)
            FlushAndCloseLocked();
    }

    private static void FlushAndCloseLocked()
    {
        try
        {
            s_writer?.Flush();
            s_writer?.Dispose();
        }
        catch { }
        finally
        {
            s_writer = null;
        }
    }

    private static void WriteLine(string level, string message, bool flush, bool fileOnly = false)
    {
        var now = DateTime.Now;
        int tid = Environment.CurrentManagedThreadId;

        lock (s_lock)
        {
            if (s_consoleEnabled && !fileOnly)
            {
                try
                {
                    Console.WriteLine($"[{now:HH:mm:ss.fff}] [{level}]: {message}");
                }
                catch { }
            }

            if (!s_fileEnabled)
                return;

            try
            {
                EnsureWriterLocked(now);
                if (s_writer == null)
                    return;

                string fileLine = $"{now:yyyy-MM-dd HH:mm:ss.fff} [T{tid:00}] [{level,-5}] {message}";
                s_writer.WriteLine(fileLine);
                s_currentFileSize += Encoding.UTF8.GetByteCount(fileLine) + 2;

                if (flush)
                    s_writer.Flush();
            }
            catch { }
        }
    }

    private static void EnsureWriterLocked(DateTime now)
    {
        string dateKey = now.ToString("yyyy-MM-dd");
        bool needNew = s_writer == null
            || dateKey != s_currentDateKey
            || s_currentFileSize >= MaxFileSizeBytes;

        if (!needNew)
            return;

        FlushAndCloseLocked();
        Directory.CreateDirectory(s_logDir);

        if (!s_cleanupDone)
        {
            s_cleanupDone = true;
            CleanupOldLogsLocked(now);
        }

        s_currentDateKey = dateKey;
        string path = Path.Combine(s_logDir, $"laiu-{dateKey}.log");
        int suffix = 2;
        while (File.Exists(path) && new FileInfo(path).Length >= MaxFileSizeBytes)
        {
            path = Path.Combine(s_logDir, $"laiu-{dateKey}_{suffix}.log");
            suffix++;
        }

        s_currentFilePath = path;
        s_currentFileSize = File.Exists(path) ? new FileInfo(path).Length : 0;
        var fs = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
        s_writer = new StreamWriter(fs, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false))
        {
            AutoFlush = false
        };
    }

    private static void CleanupOldLogsLocked(DateTime now)
    {
        try
        {
            var cutoff = now.AddDays(-RetentionDays);
            foreach (var file in Directory.EnumerateFiles(s_logDir, "laiu-*.log"))
            {
                try
                {
                    if (File.GetLastWriteTime(file) < cutoff)
                        File.Delete(file);
                }
                catch { }
            }
        }
        catch { }
    }
}
