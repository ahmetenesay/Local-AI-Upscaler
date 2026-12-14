using System.Drawing.Drawing2D;
using System.Text.Json;

namespace LocalAIUpscaler;

public sealed class TelemetrySnapshot
{
    public int TotalImagesUpscaled { get; set; }
    public int TotalVideosUpscaled { get; set; }
    public int TotalFrameInterpolations { get; set; }
    public int TotalAudioProcessed { get; set; }
    public int TotalBatchJobs { get; set; }
    public int TotalSkippedFiles { get; set; }
    public int TotalFailedJobs { get; set; }
    public int TotalCancelledJobs { get; set; }
    public long TotalTilesProcessed { get; set; }
    public long TotalVideoFramesProcessed { get; set; }
    public double TotalAudioMinutesProcessed { get; set; }
    public double TotalProcessingSeconds { get; set; }
    public double LastJobSeconds { get; set; }
    public string LastJobKind { get; set; } = "-";
    public Dictionary<string, int> BackendUsage { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public Dictionary<string, int> ModelUsage { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public DateTime FirstRecordedUtc { get; set; } = DateTime.UtcNow;
    public DateTime LastUpdatedUtc { get; set; } = DateTime.UtcNow;

    public int TotalCompletedOperations =>
        TotalImagesUpscaled + TotalVideosUpscaled + TotalFrameInterpolations + TotalAudioProcessed;

    public string GetTopModel()
    {
        if (ModelUsage.Count == 0)
            return "—";
        var best = ModelUsage.OrderByDescending(kv => kv.Value).First();
        return $"{best.Key} ({best.Value})";
    }

    public TelemetrySnapshot Clone()
    {
        return new TelemetrySnapshot
        {
            TotalImagesUpscaled = TotalImagesUpscaled,
            TotalVideosUpscaled = TotalVideosUpscaled,
            TotalFrameInterpolations = TotalFrameInterpolations,
            TotalAudioProcessed = TotalAudioProcessed,
            TotalBatchJobs = TotalBatchJobs,
            TotalSkippedFiles = TotalSkippedFiles,
            TotalFailedJobs = TotalFailedJobs,
            TotalCancelledJobs = TotalCancelledJobs,
            TotalTilesProcessed = TotalTilesProcessed,
            TotalVideoFramesProcessed = TotalVideoFramesProcessed,
            TotalAudioMinutesProcessed = TotalAudioMinutesProcessed,
            TotalProcessingSeconds = TotalProcessingSeconds,
            LastJobSeconds = LastJobSeconds,
            LastJobKind = LastJobKind,
            BackendUsage = new Dictionary<string, int>(BackendUsage, StringComparer.OrdinalIgnoreCase),
            ModelUsage = new Dictionary<string, int>(ModelUsage, StringComparer.OrdinalIgnoreCase),
            FirstRecordedUtc = FirstRecordedUtc,
            LastUpdatedUtc = LastUpdatedUtc
        };
    }
}

public static class TelemetryStore
{
    private static readonly object s_lock = new();
    private static readonly JsonSerializerOptions s_jsonOptions = new() { WriteIndented = true };
    private static string s_filePath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LocalAIUpscaler",
        "telemetry.json");
    private static TelemetrySnapshot? s_cached;

    public static event Action? Changed;

    public static string StoragePath => s_filePath;

    public static void UseCustomPathForTests(string path)
    {
        lock (s_lock)
        {
            s_filePath = path;
            s_cached = null;
        }
    }

    private static TelemetrySnapshot EnsureLoadedLocked()
    {
        if (s_cached != null)
            return s_cached;

        try
        {
            if (File.Exists(s_filePath))
            {
                string json = File.ReadAllText(s_filePath);
                var parsed = JsonSerializer.Deserialize<TelemetrySnapshot>(json, s_jsonOptions);
                if (parsed != null)
                {
                    parsed.BackendUsage ??= new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                    parsed.ModelUsage ??= new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
                    s_cached = parsed;
                    return s_cached;
                }
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Telemetry okunamadı: {0}", ex.Message);
        }

        s_cached = new TelemetrySnapshot();
        return s_cached;
    }

    private static void SaveLocked(TelemetrySnapshot snap)
    {
        try
        {
            snap.LastUpdatedUtc = DateTime.UtcNow;
            string? dir = Path.GetDirectoryName(s_filePath);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);
            string json = JsonSerializer.Serialize(snap, s_jsonOptions);
            File.WriteAllText(s_filePath, json);
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Telemetry kaydedilemedi: {0}", ex.Message);
        }
    }

    public static TelemetrySnapshot GetSnapshot()
    {
        lock (s_lock)
        {
            return EnsureLoadedLocked().Clone();
        }
    }

    public static void RecordImageCompleted(string modelName, string backend, double elapsedSeconds, int tileCount = 0)
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalImagesUpscaled++;
            s.TotalTilesProcessed += Math.Max(0, tileCount);
            s.TotalProcessingSeconds += Math.Max(0, elapsedSeconds);
            s.LastJobSeconds = Math.Max(0, elapsedSeconds);
            s.LastJobKind = "Görsel";
            IncrementDict(s.BackendUsage, backend);
            IncrementDict(s.ModelUsage, modelName);
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordVideoCompleted(
        string modelName,
        string backend,
        double elapsedSeconds,
        long framesProcessed,
        bool isFrameInterpolation)
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            if (isFrameInterpolation)
                s.TotalFrameInterpolations++;
            else
                s.TotalVideosUpscaled++;
            s.TotalVideoFramesProcessed += Math.Max(0, framesProcessed);
            s.TotalProcessingSeconds += Math.Max(0, elapsedSeconds);
            s.LastJobSeconds = Math.Max(0, elapsedSeconds);
            s.LastJobKind = isFrameInterpolation ? "Frame Interp" : "Video";
            IncrementDict(s.BackendUsage, backend);
            IncrementDict(s.ModelUsage, modelName);
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordAudioCompleted(string modelName, string backend, double elapsedSeconds, double audioDurationSeconds)
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalAudioProcessed++;
            s.TotalAudioMinutesProcessed += Math.Max(0, audioDurationSeconds) / 60.0;
            s.TotalProcessingSeconds += Math.Max(0, elapsedSeconds);
            s.LastJobSeconds = Math.Max(0, elapsedSeconds);
            s.LastJobKind = "Ses";
            IncrementDict(s.BackendUsage, backend);
            IncrementDict(s.ModelUsage, modelName);
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordBatchCompleted()
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalBatchJobs++;
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordSkipped(int count = 1)
    {
        if (count <= 0) return;
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalSkippedFiles += count;
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordFailed()
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalFailedJobs++;
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void RecordCancelled()
    {
        lock (s_lock)
        {
            var s = EnsureLoadedLocked();
            s.TotalCancelledJobs++;
            SaveLocked(s);
        }
        Changed?.Invoke();
    }

    public static void Reset()
    {
        lock (s_lock)
        {
            s_cached = new TelemetrySnapshot();
            SaveLocked(s_cached);
        }
        Changed?.Invoke();
    }

    private static void IncrementDict(Dictionary<string, int> dict, string key)
    {
        string normalized = string.IsNullOrWhiteSpace(key) ? "Bilinmiyor" : key.Trim();
        dict[normalized] = dict.TryGetValue(normalized, out int cur) ? cur + 1 : 1;
    }
}

/// <summary>
/// Halloween-themed telemetry drawer anchored to the right edge of the main window,
/// sliding smoothly to the left when the 3-dot (⋮) handle is clicked.
/// </summary>
public sealed class TelemetryDrawerPanel : Panel
{
    public const int HandleWidth = 24;
    public const int ExpandedWidth = 480;
    private const int FixedContentWidth = ExpandedWidth - HandleWidth;

    private bool _isExpanded;
    private bool _handleHovered;
    private int _currentWidth = HandleWidth;
    private readonly System.Windows.Forms.Timer _animTimer;
    private readonly System.Windows.Forms.Timer _liveTimer;
    private readonly Panel _contentHost;
    private readonly AdvancedOptionsForm.ScrollbarHiddenPanel _scrollPanel;
    private readonly HalloweenScrollBar _scrollBar;
    private readonly Func<DeviceEnumerator.DeviceInfo?> _getSelectedDevice;
    private readonly ToolTip _toolTip = new();

    private readonly Label _valImages = CreateValueLabel();
    private readonly Label _valVideos = CreateValueLabel();
    private readonly Label _valInterp = CreateValueLabel();
    private readonly Label _valAudio = CreateValueLabel();
    private readonly Label _valBatch = CreateValueLabel();

    private readonly Label _valSuccess = CreateValueLabel();
    private readonly Label _valSkipped = CreateValueLabel();
    private readonly Label _valFailed = CreateValueLabel();
    private readonly Label _valCancelled = CreateValueLabel();

    private readonly Label _valTotalTime = CreateValueLabel();
    private readonly Label _valLastJob = CreateValueLabel();
    private readonly Label _valFrames = CreateValueLabel();
    private readonly Label _valAudioMins = CreateValueLabel();

    private readonly Label _valTopModel = CreateValueLabel();
    private readonly Label _valBackends = CreateValueLabel();

    private readonly Label _valVram = CreateValueLabel();
    private readonly Label _valRam = CreateValueLabel();
    private readonly Label _valCpu = CreateValueLabel();
    private readonly Label _valUpdated = CreateValueLabel();

    public bool IsExpanded => _isExpanded;

    public TelemetryDrawerPanel(Func<DeviceEnumerator.DeviceInfo?> getSelectedDevice)
    {
        _getSelectedDevice = getSelectedDevice;
        DoubleBuffered = true;
        BackColor = Color.Transparent;
        Width = HandleWidth;
        Dock = DockStyle.Right;

        // Content area is kept at fixed width — inner elements do not rescale while the panel slides (opens like a curtain)
        _contentHost = new Panel
        {
            Dock = DockStyle.None,
            Location = new Point(HandleWidth, 0),
            Size = new Size(FixedContentWidth, Math.Max(100, Height)),
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(0)
        };

        var handleStrip = new Panel
        {
            Dock = DockStyle.Left,
            Width = HandleWidth,
            BackColor = Color.Transparent,
            Cursor = Cursors.Hand
        };
        handleStrip.Paint += OnHandlePaint;
        handleStrip.Click += (_, _) => Toggle();
        handleStrip.MouseEnter += (_, _) => { _handleHovered = true; handleStrip.Invalidate(); };
        handleStrip.MouseLeave += (_, _) => { _handleHovered = false; handleStrip.Invalidate(); };
        _toolTip.SetToolTip(handleStrip, Loc.T("telemetry.tooltip"));

        // Top header
        var header = new Panel
        {
            Dock = DockStyle.Top,
            Height = 58,
            BackColor = HalloweenTheme.BgCard,
            Padding = new Padding(16, 10, 14, 10)
        };
        var lblTitle = new Label
        {
            Text = Loc.T("telemetry.title"),
            UseMnemonic = false,
            Font = new Font("Segoe UI", 12.5f, FontStyle.Bold),
            ForeColor = HalloweenTheme.Pumpkin,
            AutoSize = true,
            Location = new Point(16, 15)
        };
        var btnReset = new HalloweenButton
        {
            Text = Loc.T("telemetry.reset"),
            Variant = HalloweenButtonVariant.Purple,
            Size = new Size(100, 36),
            Anchor = AnchorStyles.Top | AnchorStyles.Right,
            Location = new Point(FixedContentWidth - 114, 11),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
        };
        btnReset.Click += (_, _) =>
        {
            if (MessageBox.Show(
                    Loc.T("telemetry.reset_confirm"),
                    Loc.T("telemetry.reset_title"),
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question) == DialogResult.Yes)
            {
                TelemetryStore.Reset();
                RefreshData();
            }
        };
        header.Controls.Add(lblTitle);
        header.Controls.Add(btnReset);
        header.Resize += (_, _) =>
        {
            btnReset.Location = new Point(Math.Max(180, header.ClientSize.Width - btnReset.Width - 14), 11);
        };

        // Scrollable card area (with custom Halloween scrollbar)
        _scrollPanel = new AdvancedOptionsForm.ScrollbarHiddenPanel
        {
            Dock = DockStyle.Fill,
            AutoScroll = true,
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(16, 14, 12, 16)
        };
        _scrollBar = new HalloweenScrollBar
        {
            Dock = DockStyle.Right,
            Width = 8,
            Visible = false
        };

        var stack = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            BackColor = Color.Transparent
        };
        stack.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        stack.Controls.Add(CreateCard(Loc.T("telemetry.card.types"), new (string, Label)[]
        {
            (Loc.T("telemetry.images"), _valImages),
            (Loc.T("telemetry.videos"), _valVideos),
            (Loc.T("telemetry.interp"), _valInterp),
            (Loc.T("telemetry.audio"), _valAudio),
            (Loc.T("telemetry.batch"), _valBatch)
        }), 0, 0);

        stack.Controls.Add(CreateCard(Loc.T("telemetry.card.results"), new (string, Label)[]
        {
            (Loc.T("telemetry.success"), _valSuccess),
            (Loc.T("telemetry.skipped"), _valSkipped),
            (Loc.T("telemetry.failed"), _valFailed),
            (Loc.T("telemetry.cancelled"), _valCancelled)
        }), 0, 1);

        stack.Controls.Add(CreateCard(Loc.T("telemetry.card.throughput"), new (string, Label)[]
        {
            (Loc.T("telemetry.total_time"), _valTotalTime),
            (Loc.T("telemetry.last_job"), _valLastJob),
            (Loc.T("telemetry.frames"), _valFrames),
            (Loc.T("telemetry.audio_mins"), _valAudioMins)
        }), 0, 2);

        stack.Controls.Add(CreateCard(Loc.T("telemetry.card.models"), new (string, Label)[]
        {
            (Loc.T("telemetry.top_model"), _valTopModel),
            (Loc.T("telemetry.backends"), _valBackends)
        }), 0, 3);

        stack.Controls.Add(CreateCard(Loc.T("telemetry.card.hardware"), new (string, Label)[]
        {
            (Loc.T("telemetry.vram"), _valVram),
            (Loc.T("telemetry.ram"), _valRam),
            (Loc.T("telemetry.cpu"), _valCpu),
            (Loc.T("telemetry.updated"), _valUpdated)
        }), 0, 4);

        Resize += (_, _) =>
        {
            _contentHost.Location = new Point(HandleWidth, 0);
            _contentHost.Size = new Size(FixedContentWidth, Math.Max(100, Height));
        };

        _scrollPanel.Controls.Add(stack);
        _scrollPanel.AttachCustomScrollBar(_scrollBar);

        _contentHost.Controls.Add(_scrollPanel);
        _contentHost.Controls.Add(_scrollBar);
        _contentHost.Controls.Add(header);

        Controls.Add(_contentHost);
        Controls.Add(handleStrip);
        _contentHost.Visible = false;

        _animTimer = new System.Windows.Forms.Timer { Interval = 16 };
        _animTimer.Tick += OnAnimTick;

        _liveTimer = new System.Windows.Forms.Timer { Interval = 1500 };
        _liveTimer.Tick += (_, _) => RefreshData();

        TelemetryStore.Changed += OnStoreChanged;
        RefreshData();
    }

    private void OnStoreChanged()
    {
        if (IsDisposed) return;
        if (InvokeRequired)
        {
            try { BeginInvoke(RefreshData); } catch { }
            return;
        }
        RefreshData();
    }

    public void Toggle() => SetExpanded(!_isExpanded);

    public void SetExpanded(bool expanded)
    {
        if (_isExpanded == expanded) return;
        _isExpanded = expanded;
        if (expanded)
        {
            _contentHost.Visible = true;
            RefreshData();
            _liveTimer.Start();
        }
        else
        {
            _liveTimer.Stop();
        }
        _animTimer.Start();
    }

    private void OnAnimTick(object? sender, EventArgs e)
    {
        int target = _isExpanded ? ExpandedWidth : HandleWidth;
        int diff = target - _currentWidth;
        if (Math.Abs(diff) <= 2)
        {
            _currentWidth = target;
            Width = _currentWidth;
            _animTimer.Stop();
            if (!_isExpanded)
                _contentHost.Visible = false;
            return;
        }

        int step = (int)Math.Round(diff * 0.28);
        if (step == 0) step = Math.Sign(diff);
        _currentWidth += step;
        Width = _currentWidth;
    }

    private void OnHandlePaint(object? sender, PaintEventArgs e)
    {
        if (sender is not Control c) return;
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        var rect = new Rectangle(0, 0, c.Width, c.Height);
        using var bg = new SolidBrush(_handleHovered
            ? Color.FromArgb(46, 26, 62)
            : Color.FromArgb(24, 16, 36));
        g.FillRectangle(bg, rect);

        using var borderPen = new Pen(_handleHovered ? HalloweenTheme.Pumpkin : HalloweenTheme.BorderDark, 1f);
        g.DrawLine(borderPen, 0, 0, 0, c.Height);

        // Center 3 vertical dots (⋮) handle
        int cy = c.Height / 2;
        int cx = c.Width / 2;
        using var dotBrush = new SolidBrush(_handleHovered ? HalloweenTheme.PumpkinLight : HalloweenTheme.Pumpkin);
        for (int i = -1; i <= 1; i++)
        {
            int dy = cy + i * 11;
            g.FillEllipse(dotBrush, cx - 3, dy - 3, 6, 6);
        }

        // Open/closed direction indicator arrow
        using var arrowPen = new Pen(HalloweenTheme.TextDim, 1.5f);
        int ay = cy + 28;
        if (_isExpanded)
        {
            g.DrawLine(arrowPen, cx - 3, ay - 4, cx + 2, ay);
            g.DrawLine(arrowPen, cx + 2, ay, cx - 3, ay + 4);
        }
        else
        {
            g.DrawLine(arrowPen, cx + 2, ay - 4, cx - 3, ay);
            g.DrawLine(arrowPen, cx - 3, ay, cx + 2, ay + 4);
        }
    }

    public void RefreshData()
    {
        var s = TelemetryStore.GetSnapshot();
        _valImages.Text = s.TotalImagesUpscaled.ToString("N0");
        _valVideos.Text = s.TotalVideosUpscaled.ToString("N0");
        _valInterp.Text = s.TotalFrameInterpolations.ToString("N0");
        _valAudio.Text = s.TotalAudioProcessed.ToString("N0");
        _valBatch.Text = s.TotalBatchJobs.ToString("N0");

        _valSuccess.Text = s.TotalCompletedOperations.ToString("N0");
        _valSkipped.Text = s.TotalSkippedFiles.ToString("N0");
        _valFailed.Text = s.TotalFailedJobs.ToString("N0");
        _valCancelled.Text = s.TotalCancelledJobs.ToString("N0");

        _valTotalTime.Text = FormatDuration(s.TotalProcessingSeconds);
        _valLastJob.Text = s.LastJobSeconds > 0
            ? $"{s.LastJobKind} ({FormatDuration(s.LastJobSeconds)})"
            : "—";
        _valFrames.Text = s.TotalVideoFramesProcessed.ToString("N0");
        _valAudioMins.Text = $"{s.TotalAudioMinutesProcessed:F1} dk";

        _valTopModel.Text = s.GetTopModel();
        _valBackends.Text = s.BackendUsage.Count == 0
            ? "—"
            : string.Join(" • ", s.BackendUsage.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key}: {kv.Value}"));

        // Live hardware information
        var dev = _getSelectedDevice();
        if (dev != null && dev.DxgiIndex >= 0)
        {
            var vram = DeviceEnumerator.QueryDedicatedVramStatus(dev.DxgiIndex);
            _valVram.Text = vram.HasValue
                ? $"{vram.Value.CurrentUsageMb:N0} / {vram.Value.BudgetMb:N0} MB (Payl: {vram.Value.NonLocalUsageMb:N0})"
                : "Ölçülemedi";
        }
        else
        {
            _valVram.Text = "GPU seçili değil";
        }

        double ramMb = Environment.WorkingSet / (1024.0 * 1024.0);
        _valRam.Text = $"{ramMb:N0} MB";

        var topo = CpuTopologyScheduler.Topology;
        _valCpu.Text = topo.IsHybrid
            ? $"Hibrit P={topo.PCoreLogicalCount} / E={topo.ECoreLogicalCount}"
            : $"{topo.PhysicalCoreCount}P / {topo.LogicalCoreCount}T";

        _valUpdated.Text = s.LastUpdatedUtc.ToLocalTime().ToString("HH:mm:ss");
    }

    private static string FormatDuration(double totalSeconds)
    {
        if (totalSeconds < 1.0) return $"{totalSeconds:F1} sn";
        var ts = TimeSpan.FromSeconds(totalSeconds);
        if (ts.TotalHours >= 1)
            return $"{(int)ts.TotalHours}sa {ts.Minutes}dk {ts.Seconds}sn";
        if (ts.TotalMinutes >= 1)
            return $"{ts.Minutes}dk {ts.Seconds}sn";
        return $"{ts.TotalSeconds:F1} sn";
    }

    private static Label CreateValueLabel() => new()
    {
        Text = "0",
        UseMnemonic = false,
        Font = new Font("Segoe UI", 10.25f, FontStyle.Bold),
        ForeColor = HalloweenTheme.TextPrimary,
        AutoSize = true,
        MaximumSize = new Size(230, 0),
        TextAlign = ContentAlignment.MiddleRight,
        Dock = DockStyle.Right
    };

    private static Control CreateCard(string title, (string Label, Label Value)[] rows)
    {
        var card = new Panel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            BackColor = HalloweenTheme.BgCard,
            Padding = new Padding(14, 12, 14, 12),
            Margin = new Padding(0, 0, 0, 12)
        };
        card.Paint += (_, e) =>
        {
            using var pen = new Pen(HalloweenTheme.BorderDark, 1f);
            e.Graphics.DrawRectangle(pen, 0, 0, card.Width - 1, card.Height - 1);
        };

        var tbl = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 2,
            BackColor = Color.Transparent
        };
        tbl.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50f));
        tbl.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50f));

        var hdr = new Label
        {
            Text = title,
            UseMnemonic = false,
            Font = new Font("Segoe UI", 10.75f, FontStyle.Bold),
            ForeColor = HalloweenTheme.PumpkinLight,
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 10)
        };
        tbl.Controls.Add(hdr, 0, 0);
        tbl.SetColumnSpan(hdr, 2);

        for (int i = 0; i < rows.Length; i++)
        {
            var keyLbl = new Label
            {
                Text = rows[i].Label,
                UseMnemonic = false,
                Font = new Font("Segoe UI", 9.75f),
                ForeColor = HalloweenTheme.TextSecondary,
                AutoSize = true,
                Margin = new Padding(0, 5, 6, 5)
            };
            rows[i].Value.Margin = new Padding(6, 5, 0, 5);
            tbl.Controls.Add(keyLbl, 0, i + 1);
            tbl.Controls.Add(rows[i].Value, 1, i + 1);
        }

        card.Controls.Add(tbl);
        return card;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            TelemetryStore.Changed -= OnStoreChanged;
            _animTimer.Stop();
            _animTimer.Dispose();
            _liveTimer.Stop();
            _liveTimer.Dispose();
            _toolTip.Dispose();
        }
        base.Dispose(disposing);
    }
}
