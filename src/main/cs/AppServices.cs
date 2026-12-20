using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Security;
using System.Text.Json;
using FFMediaToolkit.Encoding;
using Windows.Data.Xml.Dom;
using Windows.UI.Notifications;

namespace LocalAIUpscaler;

/// <summary>
/// Persistently stores user preferences under %LOCALAPPDATA%\LocalAIUpscaler\settings.json.
/// </summary>
public static class AppSettingsStore
{
    public sealed record EncoderDto(
        string CodecName,
        int Crf,
        int? CrfMax,
        long Bitrate,
        string Preset,
        string PixelFormat,
        int GopSize,
        int? MaxBFrames,
        string? Tune,
        int? MinQp,
        int? MaxQp,
        int? Qp,
        int? SceneDetection,
        int? ReferenceFrames,
        string? Profile,
        string? Level,
        string ContainerFormat = "mp4");

    public sealed record AppUserSettings(
        string? ModelPath = null,
        string Backend = "TensorRT",
        string? DeviceName = null,
        string EngineType = "Image",
        int ScaleFactor = 4,
        string? OutputDirectory = null,
        bool LosslessCompression = true,
        bool TileProcessing = true,
        bool LossyCompression = false,
        bool AiAlphaUpscale = true,
        int LossyQuality = 90,
        EncoderDto? Encoder = null,
        string? AudioModelPath = null,
        int AudioSampleRate = 96000,
        int AudioBitDepth = 28,
        string AudioOutputFormat = "flac",
        bool AudioNormalizePeak = true,
        string ImageOutputFormat = "auto",
        bool SkipExistingFiles = false,
        bool AutoRenameOnConflict = false,
        bool PreserveMetadata = true,
        bool OpenOutputOnFinish = false,
        bool ReleaseMemoryAfterFinish = true,
        int PostCompletionPowerAction = 0,
        bool AppendUpscaledSuffix = true,
        int AlphaCutoutMode = 1,
        int MattingBleedThresholdPercent = 30);

    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    private static string SettingsPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAIUpscaler",
        "settings.json");

    public static AppUserSettings Load()
    {
        try
        {
            if (File.Exists(SettingsPath))
            {
                string json = File.ReadAllText(SettingsPath);
                return JsonSerializer.Deserialize<AppUserSettings>(json, JsonOpts) ?? new AppUserSettings();
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Ayarlar okunamadı: {0}", ex.Message);
        }
        return new AppUserSettings();
    }

    public static void Save(
        string? modelPath,
        string backend,
        string? deviceName,
        string engineType,
        int scaleFactor,
        string? outputDirectory,
        VideoProcessor.EncoderSettings enc,
        string? audioModelPath = null,
        AudioProcessingSettings? audioSettings = null)
    {
        try
        {
            string? dir = Path.GetDirectoryName(SettingsPath);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);

            var data = new AppUserSettings(
                ModelPath: modelPath,
                Backend: backend,
                DeviceName: deviceName,
                EngineType: engineType,
                ScaleFactor: scaleFactor,
                OutputDirectory: outputDirectory,
                LosslessCompression: AdvancedOptionsForm.LosslessCompression,
                TileProcessing: AdvancedOptionsForm.TileProcessing,
                LossyCompression: AdvancedOptionsForm.LossyCompression,
                AiAlphaUpscale: AdvancedOptionsForm.AiAlphaUpscale,
                LossyQuality: AdvancedOptionsForm.LossyQuality,
                Encoder: new EncoderDto(
                    enc.CodecName,
                    enc.Crf,
                    enc.CrfMax,
                    enc.Bitrate,
                    enc.Preset.ToString(),
                    enc.PixelFormat,
                    enc.GopSize,
                    enc.MaxBFrames,
                    enc.Tune,
                    enc.MinQp,
                    enc.MaxQp,
                    enc.Qp,
                    enc.SceneDetection,
                    enc.ReferenceFrames,
                    enc.Profile,
                    enc.Level,
                    enc.ContainerFormat),
                AudioModelPath: audioModelPath,
                AudioSampleRate: audioSettings?.TargetSampleRate ?? 96000,
                AudioBitDepth: audioSettings?.BitDepth ?? 28,
                AudioOutputFormat: audioSettings?.OutputFormat ?? "flac",
                AudioNormalizePeak: audioSettings?.NormalizePeak ?? true,
                ImageOutputFormat: ImageProcessor.PreferredOutputFormat,
                SkipExistingFiles: AdvancedOptionsForm.SkipExistingFiles,
                AutoRenameOnConflict: AdvancedOptionsForm.AutoRenameOnConflict,
                PreserveMetadata: AdvancedOptionsForm.PreserveMetadata,
                OpenOutputOnFinish: AdvancedOptionsForm.OpenOutputOnFinish,
                ReleaseMemoryAfterFinish: AdvancedOptionsForm.ReleaseMemoryAfterFinish,
                PostCompletionPowerAction: AdvancedOptionsForm.PostCompletionPowerAction,
                AppendUpscaledSuffix: AdvancedOptionsForm.AppendUpscaledSuffix,
                AlphaCutoutMode: AdvancedOptionsForm.AlphaCutoutMode,
                MattingBleedThresholdPercent: AdvancedOptionsForm.MattingBleedThresholdPercent);

            File.WriteAllText(SettingsPath, JsonSerializer.Serialize(data, JsonOpts));
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Ayarlar kaydedilemedi: {0}", ex.Message);
        }
    }

    /// <summary>
    /// Overwrite protection for existing files:
    /// skipExisting = true and autoRename = false -> shouldSkip = true (skip if target already exists).
    /// skipExisting = true and autoRename = true -> returns a unique "_2, _3..." path.
    /// </summary>

    /// <summary>
    /// Builds the output base path (without extension). When appendSuffix is disabled and the output directory
    /// differs from the source file's directory (zero collision risk), preserves the exact 1:1 original filename.
    /// </summary>
    public static string BuildOutputBasePath(string sourceFilePath, string targetDir, string suffix, bool appendSuffix)
    {
        string stem = Path.GetFileNameWithoutExtension(sourceFilePath);
        if (!appendSuffix)
        {
            try
            {
                string srcDir = Path.GetFullPath(Path.GetDirectoryName(sourceFilePath) ?? string.Empty)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                string dstDir = Path.GetFullPath(targetDir)
                    .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                if (!string.Equals(srcDir, dstDir, StringComparison.OrdinalIgnoreCase))
                    return Path.Combine(targetDir, stem);
            }
            catch { }
        }
        return Path.Combine(targetDir, $"{stem}_{suffix}");
    }

    public static string ResolveOutputConflict(string desiredPath, bool skipExisting, bool autoRename, out bool shouldSkip)
    {
        shouldSkip = false;
        if (!skipExisting || !File.Exists(desiredPath))
            return desiredPath;

        if (!autoRename)
        {
            shouldSkip = true;
            return desiredPath;
        }

        string dir = Path.GetDirectoryName(desiredPath) ?? string.Empty;
        string stem = Path.GetFileNameWithoutExtension(desiredPath);
        string ext = Path.GetExtension(desiredPath);
        int idx = 2;
        while (true)
        {
            string cand = Path.Combine(dir, $"{stem}_{idx}{ext}");
            if (!File.Exists(cand))
                return cand;
            idx++;
        }
    }

    public static VideoProcessor.EncoderSettings ToEncoderSettings(EncoderDto? dto)
    {
        if (dto == null)
            return VideoProcessor.EncoderSettings.HighQuality;

        var preset = Enum.TryParse<EncoderPreset>(dto.Preset, ignoreCase: true, out var parsed)
            ? parsed
            : EncoderPreset.Slow;

        return new VideoProcessor.EncoderSettings
        {
            CodecName = VideoProcessor.ResolveEncoderName(dto.CodecName),
            Crf = dto.Crf,
            CrfMax = dto.CrfMax,
            Bitrate = (int)dto.Bitrate,
            Preset = preset,
            PixelFormat = string.IsNullOrWhiteSpace(dto.PixelFormat) ? "yuv420p" : dto.PixelFormat,
            GopSize = Math.Max(1, dto.GopSize),
            MaxBFrames = dto.MaxBFrames,
            Tune = dto.Tune ?? string.Empty,
            MinQp = dto.MinQp,
            MaxQp = dto.MaxQp,
            Qp = dto.Qp,
            SceneDetection = dto.SceneDetection,
            ReferenceFrames = dto.ReferenceFrames,
            Profile = dto.Profile ?? string.Empty,
            Level = dto.Level ?? string.Empty,
            ContainerFormat = string.IsNullOrWhiteSpace(dto.ContainerFormat) ? "mp4" : dto.ContainerFormat
        };
    }
}

public enum NotificationKind
{
    Started,
    Completed,
    Cancelled,
    Failed
}

/// <summary>
/// Sends high-priority system notifications via Windows 10/11 Action Center (Toast Priority.High + Start Menu AppUserModelID shortcut +
/// appLogoOverride app icon) and NotifyIcon fallback.
/// </summary>
public sealed class WindowsNotifier : IDisposable
{
    private const string AppId = "LocalAIUpscaler.Desktop";
    private const string AppDisplayName = "Local AI Upscaler";

    private readonly NotifyIcon _trayIcon;
    private readonly Control _uiInvoker;
    private volatile string? _iconPngPath;
    private volatile string? _lastActionPath;
    private volatile bool _toastShortcutReady;

    public WindowsNotifier(Control uiInvoker)
    {
        _uiInvoker = uiInvoker;

        var appIcon = HalloweenTheme.LoadEmbeddedIcon();
        _trayIcon = new NotifyIcon
        {
            Icon = appIcon ?? SystemIcons.Application,
            Text = AppDisplayName,
            Visible = true
        };
        _trayIcon.BalloonTipClicked += (_, _) => OpenLastTarget();
        _trayIcon.DoubleClick += (_, _) => BringAppToFront();

        try
        {
            SetCurrentProcessExplicitAppUserModelID(AppId);
            Icon? iconClone = null;
            try { iconClone = appIcon != null ? (Icon)appIcon.Clone() : null; } catch { }
            _ = CpuTopologyScheduler.RunOnGuiAsync(() =>
            {
                try
                {
                    using (iconClone)
                    {
                        _iconPngPath = EnsureAppIconPng(iconClone);
                    }
                    _toastShortcutReady = EnsureStartMenuShortcut();
                }
                catch (Exception ex)
                {
                    AppLogger.Debug("Bildirim kısayol hazırlığı uyarısı: {0}", ex.Message);
                }
            });
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Bildirim başlatma uyarısı: {0}", ex.Message);
        }
    }

    public void NotifyHighPriority(string title, string message, NotificationKind kind, string? openPathOnClick = null)
    {
        _lastActionPath = openPathOnClick;
        _ = CpuTopologyScheduler.RunOnGuiAsync(() => SendNotificationCore(title, message, kind, openPathOnClick));
    }

    private void SendNotificationCore(string title, string message, NotificationKind kind, string? openPathOnClick)
    {

        try
        {
            if (_toastShortcutReady)
            {
                string escTitle = SecurityElement.Escape(title) ?? title;
                string escMsg = SecurityElement.Escape(message) ?? message;
                string iconXml = !string.IsNullOrEmpty(_iconPngPath) && File.Exists(_iconPngPath)
                    ? $"<image placement=\"appLogoOverride\" hint-crop=\"circle\" src=\"file:///{SecurityElement.Escape(_iconPngPath.Replace('\\', '/'))}\"/>"
                    : string.Empty;

                string soundName = kind switch
                {
                    NotificationKind.Failed => "ms-winsoundevent:Notification.Looping.Alarm",
                    NotificationKind.Completed => "ms-winsoundevent:Notification.Reminder",
                    _ => "ms-winsoundevent:Notification.Default"
                };

                string xmlStr = $@"<toast scenario=""reminder"">
  <visual>
    <binding template=""ToastGeneric"">
      {iconXml}
      <text>{escTitle}</text>
      <text>{escMsg}</text>
    </binding>
  </visual>
  <audio src=""{soundName}""/>
</toast>";

                var xmlDoc = new XmlDocument();
                xmlDoc.LoadXml(xmlStr);
                var toast = new ToastNotification(xmlDoc)
                {
                    Priority = ToastNotificationPriority.High
                };
                string? targetCopy = openPathOnClick;
                toast.Activated += (_, _) =>
                {
                    _lastActionPath = targetCopy;
                    SafeInvokeUi(() => OpenLastTarget());
                };
                ToastNotificationManager.CreateToastNotifier(AppId).Show(toast);
                return;
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("WinRT Toast gönderilemedi, NotifyIcon kullanılıyor: {0}", ex.Message);
        }

        // Safe system tray fallback (with application icon)
        SafeInvokeUi(() =>
        {
            var tipIcon = kind switch
            {
                NotificationKind.Failed => ToolTipIcon.Error,
                NotificationKind.Cancelled => ToolTipIcon.Warning,
                _ => ToolTipIcon.Info
            };
            _trayIcon.ShowBalloonTip(5000, title, message, tipIcon);
        });
    }

    private void SafeInvokeUi(Action action)
    {
        try
        {
            if (_uiInvoker.IsDisposed) return;
            if (_uiInvoker.InvokeRequired) _uiInvoker.BeginInvoke(action);
            else action();
        }
        catch { }
    }

    private void BringAppToFront()
    {
        if (_uiInvoker is Form f && !f.IsDisposed)
        {
            if (f.WindowState == FormWindowState.Minimized)
                f.WindowState = FormWindowState.Normal;
            f.Activate();
        }
    }

    private void OpenLastTarget()
    {
        BringAppToFront();
        if (string.IsNullOrEmpty(_lastActionPath)) return;
        try
        {
            if (File.Exists(_lastActionPath))
                Process.Start(new ProcessStartInfo("explorer.exe", $"/select,\"{_lastActionPath}\"") { UseShellExecute = true });
            else if (Directory.Exists(_lastActionPath))
                Process.Start(new ProcessStartInfo("explorer.exe", $"\"{_lastActionPath}\"") { UseShellExecute = true });
        }
        catch { }
    }

    private static string? EnsureAppIconPng(Icon? icon)
    {
        if (icon == null) return null;
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler");
        Directory.CreateDirectory(dir);
        string pngPath = Path.Combine(dir, "app_icon.png");
        using Bitmap bmp = icon.ToBitmap();
        bmp.Save(pngPath, ImageFormat.Png);
        return pngPath;
    }

    private static bool EnsureStartMenuShortcut()
    {
        string? exePath = Environment.ProcessPath;
        if (string.IsNullOrEmpty(exePath) || !File.Exists(exePath))
            return false;

        string shortcutPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
            "Microsoft", "Windows", "Start Menu", "Programs", $"{AppDisplayName}.lnk");

        string? parent = Path.GetDirectoryName(shortcutPath);
        if (!string.IsNullOrEmpty(parent))
            Directory.CreateDirectory(parent);

        var shellLink = (IShellLinkW)new CShellLink();
        shellLink.SetPath(exePath);
        shellLink.SetWorkingDirectory(Path.GetDirectoryName(exePath) ?? AppContext.BaseDirectory);
        shellLink.SetIconLocation(exePath, 0);

        var propStore = (IPropertyStore)shellLink;
        var pv = PropVariant.FromString(AppId);
        try
        {
            var key = new PropertyKey(new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), 5); // System.AppUserModel.ID
            propStore.SetValue(ref key, ref pv);
            propStore.Commit();
        }
        finally
        {
            pv.Dispose();
        }

        ((IPersistFile)shellLink).Save(shortcutPath, true);
        return true;
    }

    public void Dispose()
    {
        _trayIcon.Visible = false;
        _trayIcon.Dispose();
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern int SetCurrentProcessExplicitAppUserModelID(string appId);

    [ComImport, Guid("00021401-0000-0000-C000-000000000046"), ClassInterface(ClassInterfaceType.None)]
    private class CShellLink { }

    [ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszFile, int cchMaxPath, IntPtr pfd, uint fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszName, int cchMaxName);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszDir, int cchMaxPath);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] System.Text.StringBuilder pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, uint dwReserved);
        void Resolve(IntPtr hwnd, uint fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyStore
    {
        void GetCount(out uint propertyCount);
        void GetAt(uint propertyIndex, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropVariant pv);
        void SetValue(ref PropertyKey key, ref PropVariant pv);
        void Commit();
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct PropertyKey
    {
        public Guid fmtid;
        public uint pid;
        public PropertyKey(Guid g, uint p) { fmtid = g; pid = p; }
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct PropVariant : IDisposable
    {
        [FieldOffset(0)] private ushort vt;
        [FieldOffset(8)] private IntPtr ptr;
        [FieldOffset(16)] private ulong pad;

        public static PropVariant FromString(string value) => new()
        {
            vt = 31, // VT_LPWSTR
            ptr = Marshal.StringToCoTaskMemUni(value)
        };

        public void Dispose()
        {
            if (ptr != IntPtr.Zero)
            {
                Marshal.FreeCoTaskMem(ptr);
                ptr = IntPtr.Zero;
            }
            vt = 0;
        }
    }
}
