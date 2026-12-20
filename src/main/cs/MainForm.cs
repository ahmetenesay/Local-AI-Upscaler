using System.Diagnostics;
using System.Drawing;
using System.Runtime;
using System.Runtime.InteropServices;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Reflection;

namespace LocalAIUpscaler;

/// <summary>
/// Halloween-themed Main Form in Upscayl layout (Left control panel + Right preview area),
/// using real PNG pumpkin button textures (Orange and rarest Purple).
/// </summary>
public sealed class MainForm : Form
{
    private readonly OnnxDirectMlUpscaler _upscaler = new();
    private readonly VideoProcessor _videoProcessor;
    private readonly WindowsNotifier _notifier;
#pragma warning disable CS0649
    private CancellationTokenSource? _cts;
#pragma warning restore CS0649

    // Device and Model state
    private List<DeviceEnumerator.DeviceInfo> _devices = new();
    private DeviceEnumerator.DeviceInfo? _selectedDevice;
    private string _selectedBackend = "TensorRT";
    private string _engineType = "Image";
    private string? _modelPath;
    private string? _loadedBackend;
    private string? _selectedFilePath;
    private string? _selectedBatchInputFolder;
    private readonly HashSet<string> _batchExcludedFiles = new(StringComparer.OrdinalIgnoreCase);
    private string? _outputDirectory;
    private Bitmap? _sourceBitmap;
    private Bitmap? _resultBitmap;
    private readonly List<ModelItem> _visualModels = new();
    private readonly List<ModelItem> _audioModels = new();
    private string? _lastVisualModelPath;
    private string? _lastAudioModelPath;

    // FFMedia Encoder Settings
    private VideoProcessor.EncoderSettings _encoderSettings = VideoProcessor.EncoderSettings.HighQuality;

    // Left Panel Controls
    private readonly HalloweenToggleSwitch _batchSwitch = new();
    private readonly HalloweenLabel _batchLabel = new() { Text = Loc.T("main.batch_process"), AutoSize = true };
    private readonly Button _batchTreeBtn = new()
    {
        Text = Loc.T("main.batch_tree_btn"),
        FlatStyle = FlatStyle.Flat,
        BackColor = HalloweenTheme.BgCard,
        ForeColor = HalloweenTheme.PumpkinLight,
        Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
        Cursor = Cursors.Hand,
        Visible = false
    };
    private readonly HalloweenComboBox _engineTypeCombo = new();
    private readonly HalloweenButton _selectInputBtn = new() { Text = Loc.T("main.select_image"), Variant = HalloweenButtonVariant.Orange, Font = HalloweenTheme.GetFontButtons(17.5f) };
    private readonly Label _selectedInputInfoLabel = new() { AutoSize = false, Height = 20 };
    private readonly HalloweenComboBox _modelCombo = new();
    private readonly ModelDroprightPanel _modelDroprightPanel = new();
    private readonly HalloweenComboBox _backendCombo = new();
    private readonly HalloweenComboBox _deviceCombo = new();
    private readonly HalloweenLabel _scaleTitleLabel = new() { Text = Loc.F("main.multiply_factor", 4), AutoSize = true };
    private readonly HalloweenSlider _scaleSlider = new() { Minimum = 1, Maximum = 8, Value = 4 };
    private readonly Label _outputHintLabel = new() { Text = Loc.T("main.output_default_hint"), AutoSize = false, Height = 18 };
    private readonly HalloweenButton _outputDirBtn = new() { Text = Loc.T("main.set_output_folder"), Variant = HalloweenButtonVariant.Orange, Font = HalloweenTheme.GetFontButtons(17.5f) };
    private readonly HalloweenButton _advancedBtn = new() { Text = Loc.T("adv.title"), Variant = HalloweenButtonVariant.Orange, Font = HalloweenTheme.GetFontButtons(17.5f) };
    
    // START BUTTON: Rare Purple variant + Rocket emoji reserved exclusively for starting processing
    private readonly HalloweenButton _startBtn = new()
    {
        Text = Loc.T("main.launch_btn"),
        Variant = HalloweenButtonVariant.Purple,
        Font = HalloweenTheme.GetFontButtons(21f),
        Enabled = false
    };

    private readonly HalloweenButton _cancelBtn = new()
    {
        Text = Loc.T("main.cancel_btn"),
        Variant = HalloweenButtonVariant.Orange,
        Font = HalloweenTheme.GetFontButtons(10.5f),
        Visible = false
    };

    private readonly HalloweenButton _pauseBtn = new()
    {
        Text = "⏸ Duraklat",
        Variant = HalloweenButtonVariant.Purple,
        Font = HalloweenTheme.GetFontButtons(10.5f),
        Visible = false
    };

    private readonly HalloweenComboBox _videoQualityCombo = new() { Visible = false };
    private readonly HalloweenButton _livePreviewBtn = new()
    {
        Text = "⚡ Canlı AI (1 Kare)",
        Variant = HalloweenButtonVariant.Orange,
        Font = HalloweenTheme.GetFontButtons(10.5f),
        Visible = false
    };

    private readonly ManualResetEventSlim _pauseGate = new(true);
    private bool _isPaused;
    private Bitmap? _livePreviewBeforeBitmap;
    private Bitmap? _livePreviewAfterBitmap;
    private Bitmap? _audioBeforeSpectrum;
    private Bitmap? _audioAfterSpectrum;

    // Audio Mode Controls (Visible only when Engine Type == Audio)
    private readonly HalloweenLabel _audioParamsLabel = new()
    {
        Text = "🎵 Ses Çıktı & SoX Ayarları",
        AutoSize = true,
        Visible = false
    };
    private readonly HalloweenComboBox _audioSampleRateCombo = new() { Visible = false };
    private readonly HalloweenComboBox _audioBitDepthCombo = new() { Visible = false };
    private readonly HalloweenComboBox _audioFormatCombo = new() { Visible = false };
    private readonly HalloweenCheckBox _audioNormalizeCheck = new()
    {
        Text = "Tepe -1 dBTP",
        Checked = true,
        Visible = false,
        Font = new Font("Segoe UI", 8.5f, FontStyle.Bold)
    };

    private readonly HalloweenPanel _bottomProgressHost = new();
    private readonly HalloweenProgressBar _progressBar = new() { Height = 24, Maximum = 1000 };
    private readonly Label _statusLabel = new() { Text = Loc.T("main.status.ready"), AutoSize = false, Height = 20 };
    private readonly ProcessingProgressTracker _progressTracker = new();

    // Right Preview Area
    private readonly HalloweenPanel _viewportPanel = new();
    private TelemetryDrawerPanel _telemetryDrawer = null!;
    private long _lastProcessedVideoFrames;
    private double _lastProcessedAudioSeconds;
    private readonly InteractiveComparisonBox _previewPictureBox = new();
    private readonly VideoPreviewTransportBar.WmpVideoHost _wmpVideoHost = new();
    private readonly VideoPreviewTransportBar _videoTransportBar = new();
    private readonly Panel _emptyStateCard = new();
    private readonly HalloweenLabel _emptyTitleLabel = new();
    private readonly Label _emptySubLabel = new();
    private readonly HalloweenLabel _emptyBadgeLabel = new();
    private readonly HalloweenPanel _sidebarHost = new(); // responsive left panel
    private Action? _adjustSidebarLayout;

    // Tam Ekran & Borderless Fullscreen Durumu
    private bool _isBorderlessFullscreen;
    private FormBorderStyle _previousBorderStyle = FormBorderStyle.Sizable;
    private FormWindowState _previousWindowState = FormWindowState.Normal;
    private Rectangle _previousBounds;

    public MainForm()
    {
        _videoProcessor = new VideoProcessor(_upscaler);
        _notifier = new WindowsNotifier(this);

        Text = "Local AI Upqualify";
        Width = 1260;
        Height = 860;
        MinimumSize = new Size(960, 700);
        StartPosition = FormStartPosition.CenterScreen;
        WindowState = FormWindowState.Maximized; // Start maximized on launch
        BackColor = HalloweenTheme.BgDeep;
        ForeColor = HalloweenTheme.TextPrimary;
        Font = new Font("Segoe UI", 9.5f);
        Icon = HalloweenTheme.LoadEmbeddedIcon();
        FormBorderStyle = FormBorderStyle.Sizable;
        MaximizeBox = true;
        KeyPreview = true;
        AllowDrop = true;

        SetStyle(ControlStyles.OptimizedDoubleBuffer | ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint, true);

        _devices = DeviceEnumerator.EnumerateDevices();
        _selectedDevice = DeviceEnumerator.SelectBestDevice(_devices);
        if (_selectedDevice != null)
        {
            var rec = DeviceEnumerator.GetRecommendedCodec(_selectedDevice);
            _encoderSettings = _encoderSettings with { CodecName = rec };
        }

        BuildLayout();
        PopulateDevicesAndBackends();
        PopulateModels();
        ApplySavedSettings();

        Shown += OnFormShown;
        KeyDown += OnFormKeyDown;
        DragEnter += OnFormDragEnter;
        DragDrop += OnFormDragDrop;
        Resize += OnFormResize;
    }

    private void BuildLayout()
    {
        // Sidebar width will adapt on resize – keep a minimum.
        const int leftX = 32; // left padding inside the sidebar
        const int ctrlWidth = 385; // base width for controls (will be stretched by Anchor)

        // ==================== LEFT SIDEBAR ====================
        // Use the field _sidebarHost for the left panel, so we can resize its children later.
        _sidebarHost.Dock = DockStyle.Left;
        _sidebarHost.Width = 450;
        _sidebarHost.BackColor = HalloweenTheme.BgPanel;
        _sidebarHost.Padding = new Padding(0);

        var sidebarBorder = new Panel
        {
            Dock = DockStyle.Right,
            Width = 1,
            BackColor = HalloweenTheme.BorderDark
        };

        var sidebarScroll = new Panel
        {
            Dock = DockStyle.Fill,
            AutoScroll = false, // completely remove scrollbar
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(leftX, 16, leftX, 24)
        };

        int y = 14;

        // 1. ICON AND TITLE: Logo panel (16px left padding, 28pt, centered)
        var headerHeight = 96;
        var headerPanel = new Panel
        {
            Location = new Point(16, y),
            Size = new Size(ctrlWidth + 20, headerHeight),
            BackColor = Color.Transparent
        };

        var iconBox = new PictureBox
        {
            Location = new Point(0, (headerHeight - 64) / 2),
            Size = new Size(64, 64),
            SizeMode = PictureBoxSizeMode.CenterImage,
            BackColor = Color.Transparent
        };
        var appIcon = HalloweenTheme.LoadEmbeddedIcon();
        if (appIcon != null)
        {
            var iconBmp = HalloweenTheme.ExtractIconSize(appIcon, 64);
            iconBox.Image = iconBmp;
        }
        else
        {
            iconBox.Image = HalloweenTheme.CreateFallbackIcon();
        }
        headerPanel.Controls.Add(iconBox);

        // "Local AI Upscaler" text — 28pt, vertically centered
        var lblBrand = new HalloweenLabel
        {
            Text = Loc.T("app.title"),
            Font = HalloweenTheme.GetFontLogo(28f),
            ForeColor = HalloweenTheme.Pumpkin,
            AutoSize = true,
            Location = new Point(74, 6)
        };
        headerPanel.Controls.Add(lblBrand);

        var lblForWindows = new HalloweenLabel
        {
            Text = Loc.T("app.for_windows"),
            Font = HalloweenTheme.GetFontLogo(11.5f),
            ForeColor = HalloweenTheme.TextSecondary,
            AutoSize = true,
            Location = new Point(76, 50)
        };
        headerPanel.Controls.Add(lblForWindows);

        var lblSubBrand = new Label
        {
            Text = Loc.T("app.subbrand"),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
            ForeColor = HalloweenTheme.TextDim,
            AutoSize = true,
            Location = new Point(headerPanel.Width - 96, headerHeight - 22)
        };
        headerPanel.Controls.Add(lblSubBrand);

        sidebarScroll.Controls.Add(headerPanel);
        y += headerHeight + 10;

        // 2. BATCH PROCESS SWITCH BUTTON + HALLOWEEN DIRECTORY TREE BUTTON
        var batchRow = new Panel
        {
            Location = new Point(leftX, y),
            Size = new Size(ctrlWidth, 30),
            BackColor = Color.Transparent
        };
        _batchSwitch.Location = new Point(0, 3);
        _batchLabel.Location = new Point(54, 5);
        _batchLabel.Font = HalloweenTheme.GetFontHeaders(12f);
        _batchLabel.ForeColor = HalloweenTheme.TextSecondary;
        _batchLabel.Cursor = Cursors.Hand;
        _batchLabel.Click += (s, e) => _batchSwitch.IsChecked = !_batchSwitch.IsChecked;
        _batchTreeBtn.Size = new Size(124, 26);
        _batchTreeBtn.Location = new Point(ctrlWidth - _batchTreeBtn.Width, 2);
        _batchTreeBtn.Anchor = AnchorStyles.Top | AnchorStyles.Right;
        _batchTreeBtn.FlatAppearance.BorderColor = HalloweenTheme.WitchPurpleDark;
        _batchTreeBtn.FlatAppearance.BorderSize = 1;
        _batchTreeBtn.FlatAppearance.MouseOverBackColor = HalloweenTheme.WitchPurpleDark;
        _batchTreeBtn.Click += OnOpenBatchTreeClick;
        batchRow.Controls.Add(_batchSwitch);
        batchRow.Controls.Add(_batchLabel);
        batchRow.Controls.Add(_batchTreeBtn);
        sidebarScroll.Controls.Add(batchRow);
        y += 38;

        // 3. ENGINE TYPE DROPDOWN (Image / Video / Audio)
        var step0Header = CreateStepHeader(Loc.T("main.engine_type"), leftX, ref y);
        sidebarScroll.Controls.Add(step0Header);
        _engineTypeCombo.Location = new Point(leftX, y);
        _engineTypeCombo.Size = new Size(ctrlWidth, 32);
        _engineTypeCombo.Items.AddRange(new object[]
        {
            Loc.T("main.engine.image"),
            Loc.T("main.engine.video"),
            Loc.T("main.engine.audio")
        });
        _engineTypeCombo.SelectedIndex = 0;
        sidebarScroll.Controls.Add(_engineTypeCombo);
        y += 40;

        // 4. SELECT IMAGE / VIDEO
        var step1Header = CreateStepHeader(Loc.T("main.step1"), leftX, ref y);
        sidebarScroll.Controls.Add(step1Header);
        _selectInputBtn.Location = new Point(leftX, y);
        _selectInputBtn.Size = new Size(ctrlWidth, 85);
        sidebarScroll.Controls.Add(_selectInputBtn);
        y += 95;

        _selectedInputInfoLabel.Location = new Point(leftX, y);
        _selectedInputInfoLabel.Size = new Size(ctrlWidth, 18);
        _selectedInputInfoLabel.Font = new Font("Segoe UI", 8.25f);
        _selectedInputInfoLabel.ForeColor = HalloweenTheme.TextDim;
        _selectedInputInfoLabel.Text = Loc.T("main.no_file_selected");
        _selectedInputInfoLabel.AutoEllipsis = true;
        sidebarScroll.Controls.Add(_selectedInputInfoLabel);
        y += 24;

        // 5. MODEL SELECTION (ONNX), BACKEND SELECTION (DML / OpenVINO), DEVICE SELECTION
        var step2Header = CreateStepHeader(Loc.T("main.step2"), leftX, ref y);
        sidebarScroll.Controls.Add(step2Header);

        var lblModelSub = CreateSubCaption(Loc.T("main.ai_model"), leftX, ref y);
        sidebarScroll.Controls.Add(lblModelSub);

        _modelCombo.Location = new Point(leftX, y);
        _modelCombo.Size = new Size(ctrlWidth, 30);
        _modelCombo.Dropright = true;
        sidebarScroll.Controls.Add(_modelCombo);

        // Dropright panel: wide vertical catalog in phone screen format
        _modelDroprightPanel.Size = new Size(460, 680);
        this.Controls.Add(_modelDroprightPanel);

        _modelCombo.DroprightToggle += (s, e) => ToggleModelDropright();

        _modelDroprightPanel.ModelSelected += (s, item) =>
        {
            int idx = _modelCombo.Items.IndexOf(item);
            if (idx < 0)
            {
                for (int i = 0; i < _modelCombo.Items.Count; i++)
                {
                    if (_modelCombo.Items[i] is ModelItem mi &&
                        string.Equals(mi.FullPath, item.FullPath, StringComparison.OrdinalIgnoreCase) &&
                        string.Equals(mi.DisplayName, item.DisplayName, StringComparison.OrdinalIgnoreCase))
                    {
                        idx = i;
                        break;
                    }
                }
            }

            if (idx >= 0)
            {
                _modelCombo.SelectedIndex = idx;
            }
            else
            {
                _modelCombo.Items.Insert(0, item);
                _modelCombo.SelectedIndex = 0;
            }

            CloseModelDropright();
            _modelCombo.Invalidate(true);
            _modelCombo.Update();
            AppLogger.Info("Model seçildi: {0} (idx={1}, ComboIdx={2}, ComboItem={3})",
                item.DisplayName,
                idx,
                _modelCombo.SelectedIndex,
                (_modelCombo.SelectedItem as ModelItem)?.DisplayName ?? "null");
        };

        _modelDroprightPanel.BrowseModelRequested += (s, e) =>
        {
            CloseModelDropright();
            OnBrowseModelClick(s, e);
        };

        _modelDroprightPanel.CloseRequested += (s, e) =>
        {
            CloseModelDropright();
        };

        this.Deactivate += (s, e) => CloseModelDropright();
        this.ResizeBegin += (s, e) => CloseModelDropright();
        sidebarScroll.MouseWheel += (s, e) => CloseModelDropright();

        y += 36;

        var lblBackendSub = CreateSubCaption(Loc.T("main.backend"), leftX, ref y);
        sidebarScroll.Controls.Add(lblBackendSub);

        _backendCombo.Location = new Point(leftX, y);
        _backendCombo.Size = new Size(ctrlWidth, 30);
        sidebarScroll.Controls.Add(_backendCombo);
        y += 36;

        var lblDeviceSub = CreateSubCaption(Loc.T("main.compute_device"), leftX, ref y);
        sidebarScroll.Controls.Add(lblDeviceSub);

        _deviceCombo.Location = new Point(leftX, y);
        _deviceCombo.Size = new Size(ctrlWidth, 30);
        sidebarScroll.Controls.Add(_deviceCombo);
        y += 42;

        // 6. SCALE FACTOR (Slider and dot)
        _scaleTitleLabel.Location = new Point(leftX, y);
        _scaleTitleLabel.Font = HalloweenTheme.GetFontHeaders(12f);
        _scaleTitleLabel.ForeColor = HalloweenTheme.PumpkinLight;
        sidebarScroll.Controls.Add(_scaleTitleLabel);
        y += 22;

        _scaleSlider.Location = new Point(leftX, y);
        _scaleSlider.Size = new Size(ctrlWidth, 30);
        sidebarScroll.Controls.Add(_scaleSlider);
        y += 38;

        // 6.5 AUDIO OUTPUT SETTINGS (Visible instead of image scale factor when Audio engine is selected)
        _audioParamsLabel.Font = HalloweenTheme.GetFontHeaders(11.5f);
        _audioParamsLabel.ForeColor = HalloweenTheme.PumpkinLight;
        _audioSampleRateCombo.Items.AddRange(new object[]
        {
            "48 kHz (Doğal AI)",
            "96 kHz (SoX 28-bit)",
            "192 kHz (SoX 28-bit)"
        });
        _audioSampleRateCombo.SelectedIndex = 1;
        _audioBitDepthCombo.Items.AddRange(new object[]
        {
            "24-bit PCM",
            "28-bit SoX (32-bit)",
            "32-bit Float"
        });
        _audioBitDepthCombo.SelectedIndex = 1;
        _audioFormatCombo.Items.AddRange(new object[]
        {
            "FLAC (24-bit Kayıpsız)",
            "WavPack (32f Kayıpsız)",
            "WAV (PCM 24/32f)",
            "ALAC (.m4a Kayıpsız)",
            "MP3 (320k CBR)",
            "AAC (.m4a 320k)",
            "Opus (320k)"
        });
        _audioFormatCombo.SelectedIndex = 0;
        sidebarScroll.Controls.Add(_audioParamsLabel);
        sidebarScroll.Controls.Add(_audioSampleRateCombo);
        sidebarScroll.Controls.Add(_audioBitDepthCombo);
        sidebarScroll.Controls.Add(_audioFormatCombo);
        sidebarScroll.Controls.Add(_audioNormalizeCheck);

        // 7. OUTPUT DIRECTORY DIALOG
        var step3Header = CreateStepHeader(Loc.T("main.step3"), leftX, ref y);
        sidebarScroll.Controls.Add(step3Header);

        _outputHintLabel.Location = new Point(leftX, y);
        _outputHintLabel.Size = new Size(ctrlWidth, 18);
        _outputHintLabel.Font = new Font("Segoe UI", 8.25f);
        _outputHintLabel.ForeColor = HalloweenTheme.TextDim;
        _outputHintLabel.AutoEllipsis = true;
        sidebarScroll.Controls.Add(_outputHintLabel);
        y += 20;

        _outputDirBtn.Location = new Point(leftX, y);
        _outputDirBtn.Size = new Size(ctrlWidth, 85);
        sidebarScroll.Controls.Add(_outputDirBtn);
        y += 95;

        // 8. ADVANCED OPTIONS BUTTON (Advanced Options Window)
        _advancedBtn.Location = new Point(leftX, y);
        _advancedBtn.Size = new Size(ctrlWidth, 85);
        sidebarScroll.Controls.Add(_advancedBtn);
        y += 95;

        // 8.5 Quick Video Quality/Compression + Single Frame Live AI Preview (Visible only in Video mode)
        _videoQualityCombo.Items.AddRange(new object[]
        {
            "Kayıpsız (CRF 0)",
            "Ultra Kalite (CRF 16)",
            "Dengeli (CRF 18)",
            "Küçük Dosya (CRF 24)"
        });
        _videoQualityCombo.SelectedIndex = 2;
        _videoQualityCombo.SelectedIndexChanged += OnVideoQualityQuickChanged;
        _livePreviewBtn.Click += OnLiveVideoPreviewClick;
        sidebarScroll.Controls.Add(_videoQualityCombo);
        sidebarScroll.Controls.Add(_livePreviewBtn);

        // 9. STEP 4: START BUTTON (Purple rare variant + Rocket)
        var step4Header = CreateStepHeader(Loc.T("main.step4"), leftX, ref y);
        sidebarScroll.Controls.Add(step4Header);

        _startBtn.Location = new Point(leftX, y);
        _startBtn.Size = new Size(ctrlWidth, 128); // Most prominent and stylish button
        sidebarScroll.Controls.Add(_startBtn);
        y += 144;

        void AdjustSidebarLayout()
        {
            int w = Math.Max(320, sidebarScroll.ClientSize.Width - (leftX * 2));
            int clientH = sidebarScroll.ClientSize.Height;

            // 1. Logo & Title Scaling (Proportional scaling on fullscreen / large windows)
            int headerH;
            int iconSize;
            float brandFontSize;
            float forWinFontSize;
            float subBrandFontSize;

            if (clientH >= 1050)
            {
                headerH = 114;
                iconSize = 78;
                brandFontSize = 32f;
                forWinFontSize = 13.5f;
                subBrandFontSize = 10.5f;
            }
            else if (clientH >= 900)
            {
                headerH = 102;
                iconSize = 70;
                brandFontSize = 29.5f;
                forWinFontSize = 12.5f;
                subBrandFontSize = 10f;
            }
            else
            {
                headerH = 88;
                iconSize = 58;
                brandFontSize = 26f;
                forWinFontSize = 11f;
                subBrandFontSize = 9f;
            }

            headerPanel.Width = w + (leftX - 16);
            headerPanel.Height = headerH;

            iconBox.Size = new Size(iconSize, iconSize);
            iconBox.Location = new Point(0, (headerH - iconSize) / 2);
            if (appIcon != null)
            {
                iconBox.Image?.Dispose();
                iconBox.Image = HalloweenTheme.ExtractIconSize(appIcon, iconSize);
            }

            lblBrand.Font = HalloweenTheme.GetFontLogo(brandFontSize);
            // The lowercase body of the title (x-height midline) is aligned to the imaginary line passing through the vertical center of the icon
            lblBrand.Location = new Point(iconSize + 10, 0);
            {
                var fam = lblBrand.Font.FontFamily;
                float emPx = lblBrand.Font.Size * 96f / 72f;
                float ascentPx = fam.GetCellAscent(lblBrand.Font.Style) * emPx / fam.GetEmHeight(lblBrand.Font.Style);
                float xMidFromBaseline = emPx * 0.26f; // approx. half height of lowercase letters
                int top = (int)Math.Round(headerH / 2f - (ascentPx - xMidFromBaseline));
                lblBrand.Location = new Point(iconSize + 10, top);
            }

            lblForWindows.Font = HalloweenTheme.GetFontLogo(forWinFontSize);
            lblForWindows.Location = new Point(iconSize + 12, lblBrand.Bottom - 2);

            lblSubBrand.Font = new Font("Segoe UI", subBrandFontSize, FontStyle.Bold);
            lblSubBrand.Location = new Point(Math.Max(120, headerPanel.Width - 105), headerH - 24);

            batchRow.Width = w;
            _engineTypeCombo.Width = w;
            _selectInputBtn.Width = w;
            _selectedInputInfoLabel.Width = w;
            _modelCombo.Width = w;
            _backendCombo.Width = w;
            _deviceCombo.Width = w;
            _scaleSlider.Width = w;
            _outputHintLabel.Width = w;
            _outputDirBtn.Width = w;
            _advancedBtn.Width = w;
            _startBtn.Width = w;

            // Dynamic vertical layout (Complete and seamless fit without scrollbar)
            int btnHeight = 85;
            int gap = 8;
            if (clientH < 860)
            {
                btnHeight = Math.Clamp((clientH - 520) / 5, 46, 70);
                gap = Math.Clamp((clientH - 600) / 45, 3, 6);
            }
            else if (clientH < 1050)
            {
                btnHeight = 70 + Math.Clamp((int)((clientH - 860) * 0.08f), 0, 18);
                gap = 6 + Math.Clamp((int)((clientH - 860) * 0.03f), 0, 6);
            }
            else
            {
                int extraH = clientH - 1050;
                btnHeight = 88 + Math.Clamp((int)(extraH * 0.04f), 0, 25);
                gap = 10 + Math.Clamp((int)(extraH * 0.02f), 0, 10);
            }

            _selectInputBtn.Height = btnHeight;
            _outputDirBtn.Height = btnHeight;
            _advancedBtn.Height = btnHeight;

            int curY = 14;
            headerPanel.Location = new Point(16, curY);
            curY += headerH + gap;

            batchRow.Location = new Point(leftX, curY);
            curY += 30 + gap;

            step0Header.Location = new Point(leftX, curY);
            curY += 22;
            _engineTypeCombo.Location = new Point(leftX, curY);
            curY += 32 + gap;

            step1Header.Location = new Point(leftX, curY);
            curY += 22;
            _selectInputBtn.Location = new Point(leftX, curY);
            curY += btnHeight + 4;
            _selectedInputInfoLabel.Location = new Point(leftX, curY);
            curY += 18 + gap;

            step2Header.Location = new Point(leftX, curY);
            curY += 22;
            lblModelSub.Location = new Point(leftX, curY);
            curY += 16;
            _modelCombo.Location = new Point(leftX, curY);
            curY += 30 + 4;
            lblBackendSub.Location = new Point(leftX, curY);
            curY += 16;
            _backendCombo.Location = new Point(leftX, curY);
            curY += 30 + 4;
            lblDeviceSub.Location = new Point(leftX, curY);
            curY += 16;
            _deviceCombo.Location = new Point(leftX, curY);
            curY += 30 + 6;

            bool isAudioMode = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase);
            var activeModel = _modelCombo.SelectedItem as ModelItem;
            bool isRestorationMode = !isAudioMode && ModelCatalog.IsRestorationOrMattingModel(activeModel);
            bool showScaleControl = !isAudioMode && !isRestorationMode;
            _scaleTitleLabel.Visible = showScaleControl;
            _scaleSlider.Visible = showScaleControl;
            _audioParamsLabel.Visible = isAudioMode;
            _audioSampleRateCombo.Visible = isAudioMode;
            _audioBitDepthCombo.Visible = isAudioMode;
            _audioFormatCombo.Visible = isAudioMode;
            _audioNormalizeCheck.Visible = isAudioMode;

            if (isAudioMode)
            {
                int halfW = (w - 8) / 2;
                _audioParamsLabel.Location = new Point(leftX, curY);
                curY += 22;
                _audioSampleRateCombo.Bounds = new Rectangle(leftX, curY, halfW, 28);
                _audioBitDepthCombo.Bounds = new Rectangle(leftX + halfW + 8, curY, w - halfW - 8, 28);
                curY += 32;
                _audioFormatCombo.Bounds = new Rectangle(leftX, curY, halfW, 28);
                _audioNormalizeCheck.Bounds = new Rectangle(leftX + halfW + 10, curY + 2, w - halfW - 10, 24);
                curY += 32 + gap;
            }
            else if (showScaleControl)
            {
                _scaleTitleLabel.Location = new Point(leftX, curY);
                curY += 22;
                _scaleSlider.Location = new Point(leftX, curY);
                curY += 30 + gap;
            }

            step3Header.Location = new Point(leftX, curY);
            curY += 22;
            _outputHintLabel.Location = new Point(leftX, curY);
            curY += 18 + 4;
            _outputDirBtn.Location = new Point(leftX, curY);
            curY += btnHeight + 6;
            _advancedBtn.Location = new Point(leftX, curY);
            curY += btnHeight + gap;

            bool isVideoMode = string.Equals(_engineType, "Video", StringComparison.OrdinalIgnoreCase);
            _videoQualityCombo.Visible = isVideoMode;
            _livePreviewBtn.Visible = isVideoMode;
            if (isVideoMode)
            {
                int halfW = (w - 8) / 2;
                _videoQualityCombo.Bounds = new Rectangle(leftX, curY, halfW, 30);
                _livePreviewBtn.Bounds = new Rectangle(leftX + halfW + 8, curY, w - halfW - 8, 30);
                curY += 36;
            }

            step4Header.Location = new Point(leftX, curY);
            curY += 22;
            _startBtn.Location = new Point(leftX, curY);

            // Let the purple start button fill all remaining space at the bottom (with 16px bottom breathing margin)
            int remainingH = clientH - curY - 16;
            _startBtn.Height = Math.Max(48, remainingH);
        }

        _adjustSidebarLayout = AdjustSidebarLayout;
        AdjustSidebarLayout();

        sidebarScroll.ClientSizeChanged += (s, e) => AdjustSidebarLayout();
        sidebarScroll.Resize += (s, e) => AdjustSidebarLayout();

        _sidebarHost.Controls.Add(sidebarBorder);
        _sidebarHost.Controls.Add(sidebarScroll);

        // ==================== RIGHT VIEWPORT ====================
        _viewportPanel.Dock = DockStyle.Fill;
        _viewportPanel.BackColor = HalloweenTheme.BgDeep;

        _previewPictureBox.Dock = DockStyle.Fill;
        _previewPictureBox.SizeMode = PictureBoxSizeMode.Zoom;
        _previewPictureBox.BackColor = HalloweenTheme.BgDeep;
        _previewPictureBox.Visible = false;

        // Video Player & Timeline Bar (Visible when a video is selected)
        _videoTransportBar.Dock = DockStyle.Bottom;
        _videoTransportBar.FrameUpdated += (s, bmp) =>
        {
            _previewPictureBox.BeforeImage = null;
            _previewPictureBox.Image = bmp;
            _previewPictureBox.Visible = bmp != null;
            _emptyStateCard.Visible = bmp == null;
        };

        // Thick Progress & Custom Counter Bar at Bottom of Main Window (Outside left panel)
        _bottomProgressHost.Dock = DockStyle.Bottom;
        _bottomProgressHost.Height = 62;
        _bottomProgressHost.BackColor = HalloweenTheme.BgPanel;
        _bottomProgressHost.Padding = new Padding(14, 6, 14, 8);
        _bottomProgressHost.Paint += (s, e) =>
        {
            using var pen = new Pen(HalloweenTheme.BorderDark, 1);
            e.Graphics.DrawLine(pen, 0, 0, _bottomProgressHost.Width, 0);
        };

        _statusLabel.Location = new Point(14, 6);
        _statusLabel.Height = 20;
        _statusLabel.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
        _statusLabel.ForeColor = HalloweenTheme.TextPrimary;
        _statusLabel.BackColor = HalloweenTheme.BgPanel;
        _statusLabel.AutoEllipsis = true;

        _cancelBtn.Size = new Size(92, 22);
        _cancelBtn.Anchor = AnchorStyles.Top | AnchorStyles.Right;
        _pauseBtn.Size = new Size(98, 22);
        _pauseBtn.Anchor = AnchorStyles.Top | AnchorStyles.Right;
        _pauseBtn.Click += OnPauseResumeClick;

        _progressBar.Height = 24;
        _progressBar.Dock = DockStyle.Bottom;

        _bottomProgressHost.Resize += (s, e) =>
        {
            _cancelBtn.Location = new Point(Math.Max(10, _bottomProgressHost.Width - _cancelBtn.Width - 14), 5);
            _pauseBtn.Location = new Point(Math.Max(10, _cancelBtn.Left - _pauseBtn.Width - 8), 5);
            int rightEdge = _pauseBtn.Visible ? _pauseBtn.Left : (_cancelBtn.Visible ? _cancelBtn.Left : _bottomProgressHost.Width);
            int statusW = Math.Max(120, rightEdge - 24);
            _statusLabel.Width = statusW;
            _bottomProgressHost.Invalidate();
            _progressBar.Invalidate();
        };

        _bottomProgressHost.Controls.Add(_statusLabel);
        _bottomProgressHost.Controls.Add(_pauseBtn);
        _bottomProgressHost.Controls.Add(_cancelBtn);
        _bottomProgressHost.Controls.Add(_progressBar);

        _emptyStateCard.Size = new Size(460, 200);
        _emptyStateCard.BackColor = HalloweenTheme.BgCard;
        _emptyStateCard.Cursor = Cursors.Hand;
        _emptyStateCard.Paint += (s, e) =>
        {
            HalloweenTheme.ConfigureHighQualityGraphics(e.Graphics);
            var r = new Rectangle(1, 1, _emptyStateCard.Width - 3, _emptyStateCard.Height - 3);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 14);
            using var fill = new SolidBrush(HalloweenTheme.BgCard);
            e.Graphics.FillPath(fill, path);
            using var pen = new Pen(HalloweenTheme.BorderDark, 1.5f) { DashStyle = DashStyle.Dash };
            e.Graphics.DrawPath(pen, path);
        };

        _emptyTitleLabel.Text = Loc.T("main.empty.title_image");
        _emptyTitleLabel.Font = HalloweenTheme.GetFontHeaders(14f);
        _emptyTitleLabel.ForeColor = HalloweenTheme.TextBright;
        _emptyTitleLabel.AutoSize = false;
        _emptyTitleLabel.Size = new Size(420, 32);
        _emptyTitleLabel.Location = new Point(20, 30);
        _emptyTitleLabel.TextAlign = ContentAlignment.MiddleCenter;

        _emptySubLabel.Text = Loc.T("main.empty.sub_image");
        _emptySubLabel.Font = new Font("Segoe UI", 9.5f);
        _emptySubLabel.ForeColor = HalloweenTheme.TextSecondary;
        _emptySubLabel.AutoSize = false;
        _emptySubLabel.Size = new Size(420, 48);
        _emptySubLabel.Location = new Point(20, 72);
        _emptySubLabel.TextAlign = ContentAlignment.MiddleCenter;

        _emptyBadgeLabel.Text = Loc.T("main.empty.badge");
        _emptyBadgeLabel.Font = HalloweenTheme.GetFontButtons(10f);
        _emptyBadgeLabel.ForeColor = HalloweenTheme.BgDeep;
        _emptyBadgeLabel.BackColor = HalloweenTheme.Pumpkin;
        _emptyBadgeLabel.CornerRadius = 14;
        _emptyBadgeLabel.AutoSize = false;
        _emptyBadgeLabel.Size = new Size(320, 28);
        _emptyBadgeLabel.Location = new Point((460 - 320) / 2, 140);
        _emptyBadgeLabel.TextAlign = ContentAlignment.MiddleCenter;

        _emptyStateCard.Controls.Add(_emptyTitleLabel);
        _emptyStateCard.Controls.Add(_emptySubLabel);
        _emptyStateCard.Controls.Add(_emptyBadgeLabel);

        foreach (Control c in new Control[] { _emptyStateCard, _emptyTitleLabel, _emptySubLabel, _emptyBadgeLabel })
        {
            c.Click += OnSelectInputClick;
        }

        _videoTransportBar.AttachWmpHost(_wmpVideoHost);

        _viewportPanel.Controls.Add(_emptyStateCard);
        _viewportPanel.Controls.Add(_previewPictureBox);
        _viewportPanel.Controls.Add(_wmpVideoHost);
        _viewportPanel.Controls.Add(_videoTransportBar);
        _viewportPanel.Controls.Add(_bottomProgressHost);
        _emptyStateCard.BringToFront();

        _telemetryDrawer = new TelemetryDrawerPanel(() => _selectedDevice);
        _viewportPanel.Controls.Add(_telemetryDrawer);
        _telemetryDrawer.BringToFront();

        _viewportPanel.Resize += (s, e) =>
        {
            CenterEmptyStateCard();
        };

        Controls.Add(_viewportPanel);
        Controls.Add(_sidebarHost);

        CenterEmptyStateCard();

        // Olaylar
        _batchSwitch.CheckedChanged += OnModeOrBatchChanged;
        _engineTypeCombo.SelectedIndexChanged += OnModeOrBatchChanged;
        _selectInputBtn.Click += OnSelectInputClick;
        _modelCombo.SelectedIndexChanged += OnHardwareOrModelSelectionChanged;
        _backendCombo.SelectedIndexChanged += OnHardwareOrModelSelectionChanged;
        _deviceCombo.SelectedIndexChanged += OnHardwareOrModelSelectionChanged;
        _scaleSlider.ValueChanged += (s, e) => UpdateScaleTitleLabel();
        _outputDirBtn.Click += OnOutputDirClick;
        _advancedBtn.Click += OnAdvancedOptionsClick;
        _startBtn.Click += OnStartClick;
        _cancelBtn.Click += OnCancelClick;
    }

    private void OnFormResize(object? sender, EventArgs e)
    {
        int targetSidebarWidth = Math.Clamp((int)(ClientSize.Width * 0.35f), 380, 520);
        if (_sidebarHost.Width != targetSidebarWidth)
        {
            _sidebarHost.Width = targetSidebarWidth;
        }
        _sidebarHost.Height = ClientSize.Height;

        _adjustSidebarLayout?.Invoke();
        CenterEmptyStateCard();
        if (_modelDroprightPanel.Visible)
        {
            UpdateModelDroprightBounds();
            _modelDroprightPanel.BringToFront();
        }
        _bottomProgressHost.Invalidate();
        _progressBar.Invalidate();
    }

    private void CenterEmptyStateCard()
    {
        _emptyStateCard.Location = new Point(
            Math.Max(20, (_viewportPanel.ClientSize.Width - _emptyStateCard.Width) / 2),
            Math.Max(20, (_viewportPanel.ClientSize.Height - _emptyStateCard.Height) / 2));
    }

    private static HalloweenLabel CreateStepHeader(string text, int x, ref int y)
    {
        var lbl = new HalloweenLabel
        {
            Text = text,
            Location = new Point(x, y),
            AutoSize = true,
            Font = HalloweenTheme.GetFontHeaders(12f),
            ForeColor = HalloweenTheme.PumpkinLight
        };
        y += 22;
        return lbl;
    }

    private static Label CreateSubCaption(string text, int x, ref int y)
    {
        var lbl = new Label
        {
            Text = text,
            Location = new Point(x, y),
            AutoSize = true,
            Font = new Font("Segoe UI", 8.25f),
            ForeColor = HalloweenTheme.TextSecondary
        };
        y += 18;
        return lbl;
    }

    // ==================== HARDWARE AND MODEL ====================

    private bool _suppressReload;

    private void PopulateDevicesAndBackends()
    {
        _suppressReload = true;

        _backendCombo.Items.Clear();
        _backendCombo.ClearDisabledItems();

        bool hasNvidia = _devices.Any(d => d.VendorId == 0x10DE || d.Name.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase));
        bool hasIntel = _devices.Any(d => d.VendorId == 0x8086 || d.Name.Contains("Intel", StringComparison.OrdinalIgnoreCase));
        bool hasAmdGpu = _devices.Any(d => (d.DeviceType is DeviceEnumerator.DeviceType.dGPU or DeviceEnumerator.DeviceType.iGPU)
            && (d.VendorId == 0x1002 || d.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase) || d.Name.Contains("AMD", StringComparison.OrdinalIgnoreCase)));
        bool isQualcommArm = System.Runtime.InteropServices.RuntimeInformation.OSArchitecture == System.Runtime.InteropServices.Architecture.Arm64
            || _devices.Any(d => d.VendorId is 0x5143 or 0x4D4F
                || d.Name.Contains("Qualcomm", StringComparison.OrdinalIgnoreCase)
                || d.Name.Contains("Hexagon", StringComparison.OrdinalIgnoreCase)
                || d.Name.Contains("Adreno", StringComparison.OrdinalIgnoreCase)
                || d.Name.Contains("Snapdragon", StringComparison.OrdinalIgnoreCase));

#if WIN_ARM64
        bool canTensorRt = false;
        bool canCuda = false;
        bool canOpenVino = false;
        bool canRocm = false;
        bool canQnn = isQualcommArm;
#else
        bool canTensorRt = hasNvidia;
        bool canCuda = hasNvidia;
        bool canOpenVino = hasIntel;
        bool canRocm = hasAmdGpu;
        bool canQnn = false;
#endif

        _backendCombo.Items.Add(canTensorRt ? "TensorRT (NVIDIA RTX - En Hızlı)" : "TensorRT (NVIDIA donanımı yok)");
        _backendCombo.Items.Add(canCuda ? "CUDA (NVIDIA GPU - Sıfır Dikenleşme)" : "CUDA (NVIDIA donanımı yok)");
        _backendCombo.Items.Add(canOpenVino ? "OpenVINO (Intel GPU/NPU/CPU)" : "OpenVINO (Intel donanımı yok)");
        _backendCombo.Items.Add(canRocm ? "ROCm (AMD Radeon GPU)" : "ROCm (AMD GPU yok)");
        _backendCombo.Items.Add(canQnn ? "QNN (Qualcomm Snapdragon NPU/GPU)" : "QNN (ARM64 / Qualcomm yok)");

        _backendCombo.SetItemEnabled(0, canTensorRt);
        _backendCombo.SetItemEnabled(1, canCuda);
        _backendCombo.SetItemEnabled(2, canOpenVino);
        _backendCombo.SetItemEnabled(3, canRocm);
        _backendCombo.SetItemEnabled(4, canQnn);

        int defaultIdx = canTensorRt ? 0 : (canRocm ? 3 : (canQnn ? 4 : (canOpenVino ? 2 : 0)));
        string defaultBackend = defaultIdx switch
        {
            0 => "TensorRT",
            1 => "CUDA",
            3 => "ROCm",
            4 => "QNN",
            _ => "OpenVINO"
        };

        _backendCombo.SelectedIndex = defaultIdx;
        _selectedBackend = defaultBackend;

        _suppressReload = false;
        UpdateDeviceListForBackend(defaultBackend);
    }

    /// <summary>
    /// Filters the device list for the selected execution backend.
    /// If OpenVINO is selected, only Intel devices (VendorId == 0x8086) and CPU are shown;
    /// if DirectML is selected, all hardware is shown.
    /// </summary>
    private List<DeviceEnumerator.DeviceInfo>? _ovDevices;

    private IEnumerable<DeviceEnumerator.DeviceInfo> GetOpenVinoDevices()
    {
        _ovDevices ??= DeviceEnumerator.EnumerateOpenVinoDevices();
        // If OpenVINO returns no devices (DLL/driver issue), at least show CPU
        return _ovDevices.Count > 0
            ? _ovDevices
            : _devices.Where(d => d.DeviceType == DeviceEnumerator.DeviceType.CPU);
    }

    private void UpdateDeviceListForBackend(string backend)
    {
        _suppressReload = true;
        var previousSelection = _deviceCombo.SelectedItem as DeviceEnumerator.DeviceInfo ?? _selectedDevice;

        _deviceCombo.Items.Clear();
        IEnumerable<DeviceEnumerator.DeviceInfo> filteredDevices = backend switch
        {
            "OpenVINO" => GetOpenVinoDevices(),
            "TensorRT" or "CUDA" => _devices.Any(d => d.VendorId == 0x10DE || d.Name.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase))
                ? _devices.Where(d => d.VendorId == 0x10DE || d.Name.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase))
                : _devices,
            "ROCm" => _devices.Any(d => (d.DeviceType is DeviceEnumerator.DeviceType.dGPU or DeviceEnumerator.DeviceType.iGPU)
                    && (d.VendorId == 0x1002 || d.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase) || d.Name.Contains("AMD", StringComparison.OrdinalIgnoreCase)))
                ? _devices.Where(d => (d.DeviceType is DeviceEnumerator.DeviceType.dGPU or DeviceEnumerator.DeviceType.iGPU)
                    && (d.VendorId == 0x1002 || d.Name.Contains("Radeon", StringComparison.OrdinalIgnoreCase) || d.Name.Contains("AMD", StringComparison.OrdinalIgnoreCase)))
                : _devices,
            "QNN" => _devices.Any(d => d.DeviceType == DeviceEnumerator.DeviceType.NPU
                    || d.VendorId is 0x5143 or 0x4D4F
                    || d.Name.Contains("Qualcomm", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Hexagon", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Adreno", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Snapdragon", StringComparison.OrdinalIgnoreCase))
                ? _devices.Where(d => d.DeviceType == DeviceEnumerator.DeviceType.NPU
                    || d.VendorId is 0x5143 or 0x4D4F
                    || d.Name.Contains("Qualcomm", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Hexagon", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Adreno", StringComparison.OrdinalIgnoreCase)
                    || d.Name.Contains("Snapdragon", StringComparison.OrdinalIgnoreCase))
                : _devices,
            _ => _devices
        };

        foreach (var dev in filteredDevices)
        {
            _deviceCombo.Items.Add(dev);
        }
        _deviceCombo.DisplayMember = "DisplayName";

        if (previousSelection != null && _deviceCombo.Items.Contains(previousSelection))
        {
            _deviceCombo.SelectedItem = previousSelection;
            _selectedDevice = previousSelection;
        }
        else if (_deviceCombo.Items.Count > 0)
        {
            _deviceCombo.SelectedIndex = 0;
            _selectedDevice = _deviceCombo.SelectedItem as DeviceEnumerator.DeviceInfo;
        }

        _suppressReload = false;
    }

    private void PopulateModels()
    {
        _visualModels.Clear();
        _audioModels.Clear();

        var searchDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            AppContext.BaseDirectory,
            Environment.CurrentDirectory,
            Path.Combine(AppContext.BaseDirectory, "models"),
            Path.Combine(AppContext.BaseDirectory, "models-onnx"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler", "models-onnx"),
            Path.Combine(Environment.CurrentDirectory, "models-onnx")
        };

        // Search for src/main/models-onnx or models-onnx in parent directories
        string? current = AppContext.BaseDirectory;
        for (int i = 0; i < 6 && current != null; i++)
        {
            string cand1 = Path.Combine(current, "src", "main", "models-onnx");
            if (Directory.Exists(cand1)) searchDirs.Add(cand1);
            string cand2 = Path.Combine(current, "models-onnx");
            if (Directory.Exists(cand2)) searchDirs.Add(cand2);
            current = Directory.GetParent(current)?.FullName;
        }

        var foundModels = searchDirs
            .Where(Directory.Exists)
            .SelectMany(d => Directory.GetFiles(d, "*.onnx", SearchOption.TopDirectoryOnly))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .GroupBy(f => Path.GetFileName(f), StringComparer.OrdinalIgnoreCase)
            .Select(g => g.First())
            .ToList();

        foreach (var modelFile in foundModels)
        {
            if (ModelCatalog.IsHiddenCompanionModel(modelFile))
                continue;

            var item = ModelCatalog.Classify(modelFile, modelFile);
            if (ModelCatalog.IsAudioModel(item))
                _audioModels.Add(item);
            else
                _visualModels.Add(item);
        }

        if (_visualModels.Count == 0)
        {
            _visualModels.Add(new ModelItem("4x Ultra Detail (Doğal / Fotoğraf)", "", "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x", "Yüksek detaylı fotoğraf ve doğa dokuları", "DAT", "💎 Ultra Detay"));
            _visualModels.Add(new ModelItem("4x UltraSharp (Genel / Oyun & Sanat)", "", "Upscale", "🎮 3D Oyunlar, Render & CGI Videoları", "4x", "3D oyun grafikleri, sinematik ve dijital sanat", "ESRGAN FP32", "💎 Ultra Net"));
        }

        RefreshModelsForCurrentEngine();
    }

    private void RefreshModelsForCurrentEngine()
    {
        _suppressReload = true;
        try
        {
            bool isAudio = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase);
            var sourceList = isAudio ? _audioModels : _visualModels;
            string? preferredPath = isAudio ? _lastAudioModelPath : _lastVisualModelPath;

            _modelCombo.Items.Clear();
            foreach (var item in sourceList)
                _modelCombo.Items.Add(item);

            _modelCombo.DisplayMember = "DisplayName";
            if (_modelCombo.Items.Count > 0)
            {
                int selIdx = 0;
                if (!string.IsNullOrEmpty(preferredPath))
                {
                    for (int i = 0; i < _modelCombo.Items.Count; i++)
                    {
                        if (_modelCombo.Items[i] is ModelItem mi &&
                            string.Equals(mi.FullPath, preferredPath, StringComparison.OrdinalIgnoreCase))
                        {
                            selIdx = i;
                            break;
                        }
                    }
                }
                _modelCombo.SelectedIndex = selIdx;
            }

            _modelDroprightPanel.SetModels(_modelCombo.Items.Cast<ModelItem>(), _modelCombo.SelectedItem as ModelItem);
        }
        finally
        {
            _suppressReload = false;
        }
    }

    // ==================== MODEL DROPRIGHT METHODS ====================

    private DroprightMessageFilter? _droprightFilter;

    private void ToggleModelDropright()
    {
        if (_modelDroprightPanel.Visible)
            CloseModelDropright();
        else
            OpenModelDropright();
    }

    private void UpdateModelDroprightBounds()
    {
        // Calculate screen coordinates and MainForm-relative coordinates of the combobox
        var comboScreen = _modelCombo.PointToScreen(Point.Empty);
        var comboPoint = this.PointToClient(comboScreen);
        int comboRight = comboPoint.X + _modelCombo.Width;
        int comboTop = comboPoint.Y;
        int comboHeight = _modelCombo.Height;

        // Dynamic size: Wide and spacious catalog area on fullscreen / high resolutions
        int availableW = Math.Max(420, ClientSize.Width - comboRight - 28);
        int targetW;
        if (ClientSize.Width >= 1650)
            targetW = Math.Clamp((int)(availableW * 0.54f), 560, 740);
        else if (ClientSize.Width >= 1250)
            targetW = Math.Clamp((int)(availableW * 0.60f), 480, 620);
        else
            targetW = Math.Clamp(availableW, 400, 480);

        int availableH = Math.Max(500, ClientSize.Height - 32);
        int targetH;
        if (ClientSize.Height >= 1050)
            targetH = Math.Clamp(availableH - 40, 720, 960);
        else if (ClientSize.Height >= 880)
            targetH = Math.Clamp(availableH - 30, 620, 820);
        else
            targetH = Math.Clamp(availableH - 16, 500, 680);

        if (_modelDroprightPanel.Width != targetW || _modelDroprightPanel.Height != targetH)
            _modelDroprightPanel.Size = new Size(targetW, targetH);

        // Vertical alignment: aligns seamlessly with the combobox lip
        int preferredOffsetY = Math.Min(220, targetH / 3);
        int panelHeight = _modelDroprightPanel.Height;
        int idealTop = comboTop - preferredOffsetY;
        int maxTop = Math.Max(10, ClientSize.Height - panelHeight - 12);
        int panelTop = Math.Clamp(idealTop, 10, maxTop);
        int connY = comboTop - panelTop;

        _modelDroprightPanel.ConnectorOffsetY = connY;
        _modelDroprightPanel.ConnectorHeight = comboHeight;
        _modelDroprightPanel.Location = new Point(comboRight - ModelDroprightPanel.BridgeLength, panelTop);
    }

    private void OpenModelDropright()
    {
        if (_modelDroprightPanel.Visible) return;

        UpdateModelDroprightBounds();
        _modelDroprightPanel.UpdateSelectedModel(_modelCombo.SelectedItem as ModelItem);

        _modelDroprightPanel.Visible = true;
        _modelDroprightPanel.BringToFront();
        _modelCombo.IsDroprightOpen = true;

        if (_droprightFilter == null)
        {
            _droprightFilter = new DroprightMessageFilter(this);
            Application.AddMessageFilter(_droprightFilter);
        }
    }

    private void CloseModelDropright()
    {
        if (!_modelDroprightPanel.Visible && !_modelCombo.IsDroprightOpen) return;

        _modelDroprightPanel.Visible = false;
        _modelCombo.IsDroprightOpen = false;

        if (_droprightFilter != null)
        {
            Application.RemoveMessageFilter(_droprightFilter);
            _droprightFilter = null;
        }
    }

    private sealed class DroprightMessageFilter : IMessageFilter
    {
        private readonly MainForm _form;
        public DroprightMessageFilter(MainForm form) => _form = form;

        public bool PreFilterMessage(ref Message m)
        {
            // WM_LBUTTONDOWN = 0x0201, WM_RBUTTONDOWN = 0x0204, WM_NCLBUTTONDOWN = 0x00A1
            if (m.Msg is 0x0201 or 0x0204 or 0x00A1)
            {
                if (_form._modelDroprightPanel.Visible)
                {
                    var pt = Cursor.Position;
                    var panelRect = _form._modelDroprightPanel.RectangleToScreen(_form._modelDroprightPanel.ClientRectangle);
                    var comboRect = _form._modelCombo.RectangleToScreen(_form._modelCombo.ClientRectangle);

                    if (!panelRect.Contains(pt) && !comboRect.Contains(pt))
                    {
                        _form.BeginInvoke(_form.CloseModelDropright);
                    }
                }
            }
            return false;
        }
    }

    // ==================== OLAYLAR ====================

    private void OnFormShown(object? sender, EventArgs e)
    {
        // Model is not auto-loaded on startup (user preference: model loads when purple button is pressed)
        if (_modelCombo.SelectedItem is ModelItem item)
        {
            _statusLabel.Text = Loc.F("main.status.selected_ready", item.DisplayName);
        }
        else
        {
            _statusLabel.Text = Loc.T("main.status.ready_begin");
        }
        UpdateStartButton();
        _ = CheckForUpdatesInBackgroundAsync();
    }

    private async Task CheckForUpdatesInBackgroundAsync()
    {
        var result = await AutoUpdater.CheckForUpdatesAsync();
        if (!result.IsUpdateAvailable || result.LatestVersion == null || IsDisposed)
            return;

        BeginInvoke(new Action(async () =>
        {
            if (IsDisposed) return;
            var answer = MessageBox.Show(
                this,
                $"Yeni sürüm mevcut: {result.TagName} (Mevcut: v{result.CurrentVersion.ToString(3)})\n\n" +
                $"Güncelleme MSI paketi ({result.MsiSizeBytes / 1024.0 / 1024.0:F1} MB) indirilsin ve ayarlarınız korunarak kurulsun mu?",
                "Güncelleme Mevcut — Local AI Upscaler",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Information);

            if (answer != DialogResult.Yes)
                return;

            try
            {
                _statusLabel.Text = $"Güncelleme indiriliyor ({result.TagName})...";
                string msiPath = await AutoUpdater.DownloadMsiAsync(result);
                AutoUpdater.LaunchMsiUpgradeAndExit(msiPath, exitCurrentApp: true);
            }
            catch (Exception ex)
            {
                AppLogger.Error(ex, "Auto-update failed");
                MessageBox.Show(this, $"Güncelleme başarısız oldu: {ex.Message}", "Güncelleme Hatası", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        }));
    }

    private void OnHardwareOrModelSelectionChanged(object? sender, EventArgs e)
    {
        if (_suppressReload) return;

        string newBackend = _backendCombo.SelectedIndex switch
        {
            1 => "CUDA",
            2 => "OpenVINO",
            3 => "ROCm",
            4 => "QNN",
            _ => "TensorRT"
        };

        // If backend changed, filter the device list for that backend
        if (sender == _backendCombo && newBackend != _selectedBackend)
        {
            _selectedBackend = newBackend;
            UpdateDeviceListForBackend(newBackend);
        }
        else
        {
            _selectedBackend = newBackend;
            _selectedDevice = _deviceCombo.SelectedItem as DeviceEnumerator.DeviceInfo ?? _selectedDevice;
        }

        if (_modelCombo.SelectedItem is ModelItem item)
        {
            if (ModelCatalog.IsAudioModel(item))
                _lastAudioModelPath = item.FullPath;
            else
                _lastVisualModelPath = item.FullPath;

            _modelDroprightPanel.UpdateSelectedModel(item);
            _statusLabel.Text = Loc.F("main.status.selected", item.DisplayName);
        }
        UpdateScaleControlForModel();
        UpdateStartButton();
    }

    private void UpdateScaleTitleLabel()
    {
        var item = _modelCombo.SelectedItem as ModelItem;
        if (ModelCatalog.IsFrameInterpolationModel(item))
        {
            _scaleTitleLabel.Text = string.Equals(Loc.CurrentLanguage, "tr", StringComparison.OrdinalIgnoreCase)
                ? $"FPS Çarpanı: {_scaleSlider.Value}x"
                : $"FPS Multiplier: {_scaleSlider.Value}x";
        }
        else
        {
            _scaleTitleLabel.Text = Loc.F("main.multiply_factor", _scaleSlider.Value);
        }
    }

    private void UpdateScaleControlForModel()
    {
        var item = _modelCombo.SelectedItem as ModelItem;
        bool isFps = ModelCatalog.IsFrameInterpolationModel(item);
        int targetMin = isFps ? 2 : 1;
        if (_scaleSlider.Minimum != targetMin)
        {
            if (_scaleSlider.Value < targetMin)
                _scaleSlider.Value = targetMin;
            _scaleSlider.Minimum = targetMin;
        }
        UpdateScaleTitleLabel();
        _adjustSidebarLayout?.Invoke();
    }

    private void OnBrowseModelClick(object? sender, EventArgs e)
    {
        using var dlg = new OpenFileDialog
        {
            Filter = Loc.T("dlg.browse_model.filter"),
            Title = Loc.T("dlg.browse_model.title")
        };

        if (dlg.ShowDialog() != DialogResult.OK)
            return;

        _suppressReload = true;
        var newItem = ModelCatalog.Classify(dlg.FileName, dlg.FileName);
        if (ModelCatalog.IsAudioModel(newItem))
        {
            _audioModels.Insert(0, newItem);
            _lastAudioModelPath = newItem.FullPath;
        }
        else
        {
            _visualModels.Insert(0, newItem);
            _lastVisualModelPath = newItem.FullPath;
        }
        _modelCombo.Items.Insert(0, newItem);
        _modelCombo.SelectedIndex = 0;
        _suppressReload = false;

        _modelDroprightPanel.SetModels(_modelCombo.Items.Cast<ModelItem>(), newItem);
        _statusLabel.Text = Loc.F("main.status.selected", newItem.DisplayName);
        UpdateStartButton();
    }

    private void TryLoadSelectedModel(string path)
    {
        try
        {
            _statusLabel.Text = Loc.F("main.status.loading_model", Path.GetFileName(path), _selectedBackend);
            Application.DoEvents();

            var device = _selectedDevice ?? DeviceEnumerator.SelectBestDevice(_devices)!;
            _upscaler.LoadModel(device, path, _selectedBackend);

            _modelPath = path;
            _loadedBackend = _selectedBackend;
            _statusLabel.Text = Loc.F("main.status.model_ready", Path.GetFileNameWithoutExtension(path), _upscaler.ActiveBackendName);
            UpdateStartButton();
        }
        catch (Exception ex)
        {
            _statusLabel.Text = Loc.T("main.status.model_load_failed");
            MessageBox.Show(Loc.F("dlg.model_error.msg", ex.Message), Loc.T("dlg.model_error.title"), MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void OnModeOrBatchChanged(object? sender, EventArgs e)
    {
        bool wasAudio = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase);
        _engineType = _engineTypeCombo.SelectedIndex switch
        {
            1 => "Video",
            2 => "Audio",
            _ => "Image"
        };
        bool isAudio = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase);

        if (wasAudio != isAudio)
            RefreshModelsForCurrentEngine();

        _adjustSidebarLayout?.Invoke();
        bool isBatch = _batchSwitch.IsChecked;
        _batchTreeBtn.Visible = isBatch;
        _batchTreeBtn.Text = Loc.T("main.batch_tree_btn");
        _batchExcludedFiles.Clear();

        if (isBatch)
        {
            _selectInputBtn.Text = Loc.T("main.select_folder");
            _emptyTitleLabel.Text = Loc.T("main.empty.title_batch");
            _emptySubLabel.Text = Loc.T("main.empty.sub_batch");
        }
        else
        {
            _selectInputBtn.Text = _engineType switch
            {
                "Video" => Loc.T("main.select_video"),
                "Audio" => Loc.T("main.select_audio"),
                _ => Loc.T("main.select_image")
            };
            _emptyTitleLabel.Text = _engineType switch
            {
                "Video" => Loc.T("main.empty.title_video"),
                "Audio" => Loc.T("main.empty.title_audio"),
                _ => Loc.T("main.empty.title_image")
            };
            _emptySubLabel.Text = _engineType switch
            {
                "Video" => Loc.T("main.empty.sub_video"),
                "Audio" => Loc.T("main.empty.sub_audio"),
                _ => Loc.T("main.empty.sub_image")
            };
        }

        _selectedFilePath = null;
        _selectedBatchInputFolder = null;
        _selectedInputInfoLabel.Text = Loc.T("main.no_source_selected");
        _wmpVideoHost.Visible = false;
        _videoTransportBar.UnloadVideo();
        _sourceBitmap?.Dispose();
        _sourceBitmap = null;
        _audioBeforeSpectrum?.Dispose();
        _audioBeforeSpectrum = null;
        _audioAfterSpectrum?.Dispose();
        _audioAfterSpectrum = null;
        _previewPictureBox.BeforeImage = null;
        _previewPictureBox.Image = null;
        _previewPictureBox.Visible = false;
        _emptyStateCard.Visible = true;
        UpdateStartButton();
    }

    private void OnOpenBatchTreeClick(object? sender, EventArgs e)
    {
        if (string.IsNullOrEmpty(_selectedBatchInputFolder) || !Directory.Exists(_selectedBatchInputFolder))
        {
            OnSelectInputClick(sender, e);
            if (string.IsNullOrEmpty(_selectedBatchInputFolder) || !Directory.Exists(_selectedBatchInputFolder))
                return;
        }

        using var treeDlg = new BatchTreeForm(_selectedBatchInputFolder, _engineType, _batchExcludedFiles);
        if (treeDlg.ShowDialog(this) == DialogResult.OK)
        {
            AdvancedOptionsForm.SkipExistingFiles = treeDlg.SkipExistingSelected;
            _batchExcludedFiles.Clear();
            foreach (var f in treeDlg.ExcludedFiles)
                _batchExcludedFiles.Add(f);

            int selected = treeDlg.SelectedFileCount;
            int total = treeDlg.TotalFileCount;
            _batchTreeBtn.Text = _batchExcludedFiles.Count > 0
                ? $"🌳 ({selected}/{total})"
                : Loc.T("main.batch_tree_btn");
            _selectedInputInfoLabel.Text = $"Klasör: {Path.GetFileName(_selectedBatchInputFolder)} ({selected}/{total} dosya seçili)";
            SaveCurrentSettings();
        }
    }

    private void OnSelectInputClick(object? sender, EventArgs e)
    {
        if (_batchSwitch.IsChecked)
        {
            using var folderDlg = new FolderBrowserDialog
            {
                Description = $"Select input folder containing {_engineType.ToLowerInvariant()} files"
            };
            if (folderDlg.ShowDialog() != DialogResult.OK)
                return;

            _selectedBatchInputFolder = folderDlg.SelectedPath;
            _batchExcludedFiles.Clear();
            _batchTreeBtn.Text = Loc.T("main.batch_tree_btn");
            int foundCount = BatchDirectoryScanner.EnumerateSupportedFiles(_selectedBatchInputFolder, _engineType).Count;
            _selectedInputInfoLabel.Text = $"{Loc.F("main.status.folder", Path.GetFileName(_selectedBatchInputFolder))} ({foundCount} dosya)";
            if (string.IsNullOrEmpty(_outputDirectory))
            {
                _outputDirectory = Path.Combine(_selectedBatchInputFolder, "upscaled_output");
                _outputHintLabel.Text = _outputDirectory;
            }
            UpdateStartButton();
            return;
        }

        using var dlg = new OpenFileDialog();
        if (_engineType == "Image")
        {
            dlg.Filter = ImageProcessor.GetOpenFileDialogFilter();
            dlg.Title = "Görsel Seç";
        }
        else if (_engineType == "Audio")
        {
            dlg.Filter = AudioProcessor.GetOpenFileDialogFilter();
            dlg.Title = "Ses Dosyası Seç";
        }
        else
        {
            dlg.Filter = "Video Files (*.mp4;*.mkv;*.avi;*.mov;*.webm;*.ts;*.m4v;*.flv;*.wmv)|*.mp4;*.mkv;*.avi;*.mov;*.webm;*.ts;*.m4v;*.flv;*.wmv|All Files (*.*)|*.*";
            dlg.Title = "Video Seç";
        }

        if (dlg.ShowDialog() != DialogResult.OK)
            return;

        LoadSingleInputFile(dlg.FileName);
    }

    private async void LoadSingleInputFile(string filePath)
    {
        _selectedFilePath = filePath;
        _selectedInputInfoLabel.Text = Path.GetFileName(filePath);

        if (string.IsNullOrEmpty(_outputDirectory))
        {
            _outputDirectory = Path.GetDirectoryName(filePath);
            _outputHintLabel.Text = _outputDirectory ?? Loc.T("main.output_default_hint");
        }

        if (_engineType == "Image")
        {
            _wmpVideoHost.Visible = false;
            _videoTransportBar.UnloadVideo();
            try
            {
                Bitmap loadedBmp = await CpuTopologyScheduler.RunOnGuiAsync(() => ImageProcessor.LoadToBitmap(filePath));
                if (IsDisposed || _selectedFilePath != filePath)
                {
                    loadedBmp.Dispose();
                    return;
                }

                _sourceBitmap?.Dispose();
                _sourceBitmap = loadedBmp;
                _previewPictureBox.BeforeImage = null;
                _previewPictureBox.Image = _sourceBitmap;
                _previewPictureBox.ResetView();
                _previewPictureBox.Visible = true;
                _emptyStateCard.Visible = false;
                _statusLabel.Text = $"Loaded: {_sourceBitmap.Width}×{_sourceBitmap.Height} px";
            }
            catch (Exception ex)
            {
                if (!IsDisposed)
                    MessageBox.Show($"Could not load image:\n{ex.Message}", "Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
        else if (_engineType == "Audio")
        {
            _wmpVideoHost.Visible = false;
            _videoTransportBar.UnloadVideo();
            try
            {
                var (info, specBmp) = await CpuTopologyScheduler.RunOnGuiAsync(() =>
                {
                    var aInfo = AudioProcessor.GetAudioInfo(filePath);
                    var decoded = AudioProcessor.DecodeAudioFile(filePath, targetSampleRate: 0);
                    float[] mono = AudioDsp.MixToMono(decoded.Channels);
                    string sub = aInfo != null
                        ? $"{aInfo.SampleRate} Hz • {aInfo.Channels} Kanal • {aInfo.Duration:mm\\:ss} • Codec: {aInfo.CodecName.ToUpperInvariant()}"
                        : Path.GetFileName(filePath);
                    Bitmap bmp = AudioDsp.RenderSpectrumBitmap(
                        mono,
                        decoded.SampleRate,
                        $"🎵 {Path.GetFileName(filePath)}",
                        sub);
                    return (aInfo, bmp);
                });

                if (IsDisposed || _selectedFilePath != filePath)
                {
                    specBmp.Dispose();
                    return;
                }

                _audioBeforeSpectrum?.Dispose();
                _audioAfterSpectrum?.Dispose();
                _audioAfterSpectrum = null;
                _audioBeforeSpectrum = specBmp;
                _previewPictureBox.BeforeImage = null;
                _previewPictureBox.Image = _audioBeforeSpectrum;
                _previewPictureBox.ResetView();
                _previewPictureBox.Visible = true;
                _emptyStateCard.Visible = false;
                _statusLabel.Text = info != null
                    ? Loc.F("main.status.loaded_audio", info.SampleRate, info.Channels, info.Duration.ToString(@"mm\:ss"), info.CodecName)
                    : Path.GetFileName(filePath);
            }
            catch (Exception ex)
            {
                if (!IsDisposed)
                    MessageBox.Show($"Ses dosyası yüklenemedi:\n{ex.Message}", "Ses Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
        else
        {
            var info = await CpuTopologyScheduler.RunOnGuiAsync(() => _videoProcessor.GetVideoInfo(filePath));
            if (IsDisposed || _selectedFilePath != filePath) return;

            bool loaded = _videoTransportBar.LoadVideo(filePath, info, _previewPictureBox);
            if (loaded)
            {
                _emptyStateCard.Visible = false;
                _videoTransportBar.Visible = true;
                _statusLabel.Text = info != null
                    ? Loc.F("main.status.loaded_video", info.Width, info.Height, info.FrameRate, info.TotalFrames)
                    : Loc.F("main.status.loaded_video_short", Path.GetFileName(filePath));
            }
            else
            {
                _wmpVideoHost.Visible = false;
                _previewPictureBox.Visible = false;
                _emptyStateCard.Visible = true;
                _emptyTitleLabel.Text = Path.GetFileName(filePath);
                _emptySubLabel.Text = info != null
                    ? Loc.F("main.empty.video_meta", info.Width, info.Height, info.FrameRate, info.DurationString, info.Codec, info.TotalFrames)
                    : Loc.T("main.empty.video_ready");
            }
        }

        UpdateStartButton();
    }

    public void ToggleBorderlessFullscreen()
    {
        if (!_isBorderlessFullscreen)
        {
            _previousBorderStyle = FormBorderStyle;
            _previousWindowState = WindowState;
            _previousBounds = Bounds;

            // Switch to true borderless fullscreen
            FormBorderStyle = FormBorderStyle.None;
            WindowState = FormWindowState.Normal;
            var screen = Screen.FromControl(this);
            Bounds = screen.Bounds;
            _isBorderlessFullscreen = true;
        }
        else
        {
            // Restore previous state
            FormBorderStyle = _previousBorderStyle;
            WindowState = _previousWindowState;
            if (_previousWindowState == FormWindowState.Normal && !_previousBounds.IsEmpty)
            {
                Bounds = _previousBounds;
            }
            _isBorderlessFullscreen = false;
        }

        int targetSidebarWidth = Math.Clamp((int)(ClientSize.Width * 0.35f), 380, 520);
        _sidebarHost.Width = targetSidebarWidth;
        _sidebarHost.Height = ClientSize.Height;
        _adjustSidebarLayout?.Invoke();
        CenterEmptyStateCard();
        PerformLayout();
        Invalidate(true);
    }

    private void OnFormKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.F11)
        {
            ToggleBorderlessFullscreen();
            e.Handled = true;
            e.SuppressKeyPress = true;
            return;
        }

        if (e.KeyCode == Keys.Escape && _isBorderlessFullscreen)
        {
            ToggleBorderlessFullscreen();
            e.Handled = true;
            e.SuppressKeyPress = true;
            return;
        }

        if (e.Control && e.KeyCode == Keys.V && _engineType == "Image" && !_batchSwitch.IsChecked)
        {
            if (Clipboard.ContainsImage())
            {
                var clipImg = Clipboard.GetImage();
                if (clipImg != null)
                {
                    string tempPath = Path.Combine(Path.GetTempPath(), $"clipboard_{DateTime.Now:yyyyMMdd_HHmmss}.png");
                    clipImg.Save(tempPath, ImageFormat.Png);
                    LoadSingleInputFile(tempPath);
                }
            }
        }
    }

    private void OnFormDragEnter(object? sender, DragEventArgs e)
    {
        if (e.Data != null && e.Data.GetDataPresent(DataFormats.FileDrop))
            e.Effect = DragDropEffects.Copy;
    }

    private void OnFormDragDrop(object? sender, DragEventArgs e)
    {
        if (e.Data?.GetData(DataFormats.FileDrop) is not string[] paths || paths.Length == 0)
            return;

        string first = paths[0];
        if (Directory.Exists(first))
        {
            _batchSwitch.IsChecked = true;
            _selectedBatchInputFolder = first;
            _batchExcludedFiles.Clear();
            _batchTreeBtn.Text = Loc.T("main.batch_tree_btn");
            int count = BatchDirectoryScanner.EnumerateSupportedFiles(first, _engineType).Count;
            _selectedInputInfoLabel.Text = $"{Loc.F("main.status.folder", Path.GetFileName(first))} ({count} dosya)";
            if (string.IsNullOrEmpty(_outputDirectory))
            {
                _outputDirectory = Path.Combine(first, "upscaled_output");
                _outputHintLabel.Text = _outputDirectory;
            }
            UpdateStartButton();
        }
        else if (File.Exists(first))
        {
            string ext = Path.GetExtension(first).ToLowerInvariant();
            if (ext is ".mp3" or ".ogg" or ".opus" or ".wav" or ".flac" or ".aac" or ".m4a" or ".wma" or ".aiff" or ".wv" or ".ac3" or ".dts")
                _engineTypeCombo.SelectedIndex = 2;
            else if (ext is ".mp4" or ".mkv" or ".avi" or ".mov" or ".webm" or ".ts" or ".m4v" or ".flv" or ".wmv")
                _engineTypeCombo.SelectedIndex = 1;
            else
                _engineTypeCombo.SelectedIndex = 0;

            _batchSwitch.IsChecked = false;
            LoadSingleInputFile(first);
        }
    }

    private void OnOutputDirClick(object? sender, EventArgs e)
    {
        using var dlg = new FolderBrowserDialog
        {
            Description = Loc.T("dlg.output_dir.desc")
        };

        if (dlg.ShowDialog() == DialogResult.OK)
        {
            _outputDirectory = dlg.SelectedPath;
            _outputHintLabel.Text = _outputDirectory;
            UpdateStartButton();
        }
    }

    private void OnAdvancedOptionsClick(object? sender, EventArgs e)
    {
        bool isVideo = _engineTypeCombo.SelectedIndex == 1;
        bool isAudio = _engineTypeCombo.SelectedIndex == 2;
        using var advForm = new AdvancedOptionsForm(_encoderSettings, _selectedDevice, isVideo, isAudio);
        if (advForm.ShowDialog(this) == DialogResult.OK)
        {
            _encoderSettings = advForm.SelectedSettings;
            SaveCurrentSettings();
            _statusLabel.Text = isAudio
                ? "Ses ve genel ayarlar güncellendi."
                : Loc.F("main.status.encoder_updated", _encoderSettings.CodecName.ToUpperInvariant(), _encoderSettings.Crf);
        }
    }

    private async void OnStartClick(object? sender, EventArgs e)
    {
        if (_modelCombo.SelectedItem is not ModelItem selectedModel || !File.Exists(selectedModel.FullPath))
        {
            MessageBox.Show(Loc.T("dlg.model_required.msg"), Loc.T("dlg.model_required.title"), MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }

        if (string.IsNullOrEmpty(_outputDirectory))
        {
            MessageBox.Show(Loc.T("dlg.output_required.msg"), Loc.T("dlg.output_required.title"), MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }

        var device = _selectedDevice ?? DeviceEnumerator.SelectBestDevice(_devices);
        if (device == null)
        {
            MessageBox.Show(Loc.T("dlg.device_error.msg"), Loc.T("dlg.device_error.title"), MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        Directory.CreateDirectory(_outputDirectory);
        int scale = ModelCatalog.IsRestorationOrMattingModel(_modelCombo.SelectedItem as ModelItem) ? 1 : Math.Max(1, _scaleSlider.Value);
        SaveCurrentSettings();

        // Pause open video preview when processing starts (prevent DWM / VRAM contention)
        _videoTransportBar.PausePlayback();

        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        SetProcessingState(true);
        _progressBar.Maximum = 1000;
        _progressBar.Value = 5;

        string targetLabel = _batchSwitch.IsChecked
            ? Path.GetFileName(_selectedBatchInputFolder ?? "")
            : Path.GetFileName(_selectedFilePath ?? "");
        _notifier.NotifyHighPriority(
            Loc.T("notify.started.title"),
            $"{selectedModel.DisplayName} ({device.Name}) — {targetLabel}",
            NotificationKind.Started);

        string? lastOutputTarget = _outputDirectory;
        bool jobSucceeded = false;
        var jobSw = System.Diagnostics.Stopwatch.StartNew();
        _lastProcessedVideoFrames = 0;
        _lastProcessedAudioSeconds = 0;
        try
        {
            bool isAudio = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase);

            if (!isAudio)
            {
                bool needsLoad = !_upscaler.IsLoaded
                    || !string.Equals(_modelPath, selectedModel.FullPath, StringComparison.OrdinalIgnoreCase)
                    || !Equals(_upscaler.CurrentDevice, device)
                    || !string.Equals(_loadedBackend, _selectedBackend, StringComparison.OrdinalIgnoreCase);

                if (needsLoad)
                {
                    _statusLabel.Text = Loc.F("main.status.loading_model", Path.GetFileNameWithoutExtension(selectedModel.FullPath), _selectedBackend);
                    string modelPath = selectedModel.FullPath;
                    string backend = _selectedBackend;
                    await CpuTopologyScheduler.RunOnEngineAsync(() => _upscaler.LoadModel(device, modelPath, backend), _cts.Token);
                    _modelPath = modelPath;
                    _loadedBackend = backend;
                }
            }

            if (_batchSwitch.IsChecked)
            {
                await ProcessBatchAsync(scale);
                TelemetryStore.RecordBatchCompleted();
                lastOutputTarget = _outputDirectory;
                _notifier.NotifyHighPriority(
                    Loc.T("notify.batch_done.title"),
                    Loc.F("notify.batch_done.msg", _outputDirectory),
                    NotificationKind.Completed,
                    lastOutputTarget);
            }
            else if (isAudio)
            {
                string savedAudio = await ProcessSingleAudioAsync(selectedModel, device);
                if (string.IsNullOrEmpty(savedAudio))
                    TelemetryStore.RecordSkipped();
                else
                    TelemetryStore.RecordAudioCompleted(selectedModel.DisplayName, _selectedBackend, jobSw.Elapsed.TotalSeconds, _lastProcessedAudioSeconds);
                lastOutputTarget = string.IsNullOrEmpty(savedAudio) ? _outputDirectory : savedAudio;
                _notifier.NotifyHighPriority(
                    Loc.T("notify.audio_done.title"),
                    string.IsNullOrEmpty(savedAudio) ? Loc.T("notify.skipped") : Loc.F("notify.saved", Path.GetFileName(savedAudio)),
                    NotificationKind.Completed,
                    lastOutputTarget);
            }
            else if (_engineType == "Image")
            {
                string savedImg = await ProcessSingleImageAsync(scale);
                if (string.IsNullOrEmpty(savedImg))
                    TelemetryStore.RecordSkipped();
                else
                    TelemetryStore.RecordImageCompleted(selectedModel.DisplayName, _selectedBackend, jobSw.Elapsed.TotalSeconds);
                lastOutputTarget = string.IsNullOrEmpty(savedImg) ? _outputDirectory : savedImg;
                _notifier.NotifyHighPriority(
                    Loc.T("notify.image_done.title"),
                    string.IsNullOrEmpty(savedImg) ? Loc.T("notify.skipped") : Loc.F("notify.saved", Path.GetFileName(savedImg)),
                    NotificationKind.Completed,
                    lastOutputTarget);
            }
            else
            {
                string savedVid = await ProcessSingleVideoAsync(scale);
                bool isInterp = selectedModel.ModelType == "Frame Interpolate";
                if (string.IsNullOrEmpty(savedVid))
                    TelemetryStore.RecordSkipped();
                else
                    TelemetryStore.RecordVideoCompleted(selectedModel.DisplayName, _selectedBackend, jobSw.Elapsed.TotalSeconds, _lastProcessedVideoFrames, isInterp);
                lastOutputTarget = string.IsNullOrEmpty(savedVid) ? _outputDirectory : savedVid;
                _notifier.NotifyHighPriority(
                    Loc.T("notify.video_done.title"),
                    string.IsNullOrEmpty(savedVid) ? Loc.T("notify.skipped") : Loc.F("notify.saved", Path.GetFileName(savedVid)),
                    NotificationKind.Completed,
                    lastOutputTarget);
            }

            jobSucceeded = true;
        }
        catch (OperationCanceledException)
        {
            TelemetryStore.RecordCancelled();
            AppLogger.Info("İşlem kullanıcı tarafından iptal edildi.");
            _progressBar.Value = 0;
            _statusLabel.Text = Loc.T("main.status.cancelled");
            _notifier.NotifyHighPriority(
                Loc.T("notify.cancelled.title"),
                Loc.T("notify.cancelled.msg"),
                NotificationKind.Cancelled);
        }
        catch (Exception ex)
        {
            TelemetryStore.RecordFailed();
            AppLogger.Error("İşlem hatası: {0}", ex);
            _progressBar.Value = 0;
            _statusLabel.Text = Loc.F("main.status.error", ex.Message);
            _notifier.NotifyHighPriority(
                Loc.T("notify.failed.title"),
                ex.Message,
                NotificationKind.Failed);
            MessageBox.Show(Loc.F("dlg.processing_error.msg", ex.Message), Loc.T("dlg.processing_error.title"), MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            if (AdvancedOptionsForm.ReleaseMemoryAfterFinish)
                await ReleaseMemoryAfterJobAsync();
            SetProcessingState(false);
            _cts?.Dispose();
            _cts = null;
            UpdateStartButton();
        }

        if (jobSucceeded)
        {
            ExecutePostCompletionActions(lastOutputTarget);
        }
    }

    private void ExecutePostCompletionActions(string? targetPath)
    {
        if (AdvancedOptionsForm.OpenOutputOnFinish && !string.IsNullOrEmpty(targetPath))
        {
            try
            {
                if (File.Exists(targetPath))
                    Process.Start(new ProcessStartInfo("explorer.exe", $"/select,\"{targetPath}\"") { UseShellExecute = true });
                else if (Directory.Exists(targetPath))
                    Process.Start(new ProcessStartInfo("explorer.exe", $"\"{targetPath}\"") { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                AppLogger.Debug("Çıktı klasörü açılamadı: {0}", ex.Message);
            }
        }

        int powerAct = AdvancedOptionsForm.PostCompletionPowerAction;
        if (powerAct == 1)
        {
            AppLogger.Info("İşlem sonrası uyku modu tetikleniyor...");
            Application.SetSuspendState(PowerState.Suspend, false, false);
        }
        else if (powerAct == 2)
        {
            AppLogger.Warn("İşlem sonrası 60 sn içinde bilgisayar kapatılıyor (shutdown /a ile iptal edilebilir).");
            try
            {
                Process.Start(new ProcessStartInfo("shutdown", "/s /t 60")
                {
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
            }
            catch (Exception ex)
            {
                AppLogger.Debug("Kapatma komutu başarısız: {0}", ex.Message);
            }
        }
    }

    private async Task ReleaseMemoryAfterJobAsync()
    {
        try
        {
            _modelPath = null;
            _loadedBackend = null;

            await CpuTopologyScheduler.RunOnEngineAsync(() =>
            {
                _upscaler.UnloadModel();
                GCSettings.LargeObjectHeapCompactionMode = GCLargeObjectHeapCompactionMode.CompactOnce;
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Optimized, blocking: false);
                GC.WaitForPendingFinalizers();
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Optimized, blocking: false);
            });
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Bellek temizleme uyarısı: {0}", ex.Message);
        }
    }

    private async Task<string> ProcessSingleImageAsync(int scale)
    {
        if (_sourceBitmap == null || string.IsNullOrEmpty(_selectedFilePath)) return string.Empty;

        var selectedModel = _modelCombo.SelectedItem as ModelItem;
        var (optTile, optPad) = await CpuTopologyScheduler.RunOnEngineAsync(() => _upscaler.GetOptimalTileConfig(isVideo: false));
        int estTilesX = Math.Max(1, (int)Math.Ceiling(_sourceBitmap.Width / (double)optTile));
        int estTilesY = Math.Max(1, (int)Math.Ceiling(_sourceBitmap.Height / (double)optTile));
        _progressTracker.Begin(ProcessingTaskKind.ImageUpscale, selectedModel, _selectedBackend, estTilesX * estTilesY);
        _progressBar.Maximum = 1000;
        _progressBar.Value = 20;
        _statusLabel.Text = _progressTracker.StatusText;

        var progress = new Progress<(int current, int total)>(p =>
        {
            if (p.total > 0 && p.total != estTilesX * estTilesY)
            {
                // Update once the actual tile count is known
            }
            _progressTracker.ReportUnit(p.current);
            _progressBar.Value = _progressTracker.ProgressPermille;
            _statusLabel.Text = _progressTracker.StatusText;
        });

        Bitmap srcClone = (Bitmap)_sourceBitmap.Clone();
        string suffixTag = _upscaler.IsMattingModel
            ? "matting"
            : (ModelCatalog.IsRestorationOrMattingModel(selectedModel) ? "restored" : $"upscaled_{scale}x");
        string outputBase = AppSettingsStore.BuildOutputBasePath(
            _selectedFilePath,
            _outputDirectory!,
            suffixTag,
            AdvancedOptionsForm.AppendUpscaledSuffix);
        bool lossless = AdvancedOptionsForm.LosslessCompression;
        bool lossy = AdvancedOptionsForm.LossyCompression;
        int quality = AdvancedOptionsForm.LossyQuality;
        bool hasAlpha = Image.IsAlphaPixelFormat(srcClone.PixelFormat) || _upscaler.IsMattingModel;
        string expectedExt = ImageProcessor.ResolveOutputExtension(hasAlpha, lossless, lossy);
        string resolvedTarget = AppSettingsStore.ResolveOutputConflict(
            outputBase + expectedExt,
            AdvancedOptionsForm.SkipExistingFiles,
            AdvancedOptionsForm.AutoRenameOnConflict,
            out bool shouldSkip);
        if (shouldSkip)
        {
            srcClone.Dispose();
            _progressBar.Value = 1000;
            _statusLabel.Text = $"⏭ Eski dosya korundu (atlandı): {Path.GetFileName(resolvedTarget)}";
            return resolvedTarget;
        }
        string resolvedBase = Path.Combine(
            Path.GetDirectoryName(resolvedTarget) ?? _outputDirectory!,
            Path.GetFileNameWithoutExtension(resolvedTarget));
        string srcFileForMeta = _selectedFilePath;
        var ct = _cts!.Token;

        var (upscaled, outputPath) = await CpuTopologyScheduler.RunOnEngineAsync(() =>
        {
            Bitmap? res = null;
            try
            {
                res = _upscaler.UpscaleImageTiled(srcClone, scale, optTile, optPad, progress, ct, isVideo: false);
                string savedPath = ImageProcessor.SaveWithOptions(res, resolvedBase, lossless, lossy, quality, srcFileForMeta);
                return (res, savedPath);
            }
            catch
            {
                res?.Dispose();
                throw;
            }
            finally
            {
                srcClone.Dispose();
            }
        });

        var oldResult = _resultBitmap;
        _resultBitmap = upscaled;
        _previewPictureBox.BeforeImage = _sourceBitmap;
        _previewPictureBox.Image = _resultBitmap;
        _previewPictureBox.ResetView();
        _previewPictureBox.Visible = true;
        _emptyStateCard.Visible = false;
        oldResult?.Dispose();

        _progressTracker.Complete(Loc.F("main.status.saved_image", Path.GetFileName(outputPath), upscaled.Width, upscaled.Height));
        _progressBar.Value = _progressTracker.ProgressPermille;
        _statusLabel.Text = _progressTracker.StatusText;
        return outputPath;
    }

    private async Task<string> ProcessSingleVideoAsync(int scale)
    {
        if (string.IsNullOrEmpty(_selectedFilePath)) return string.Empty;

        var selectedModel = _modelCombo.SelectedItem as ModelItem;
        string inputPath = _selectedFilePath;
        var info = await CpuTopologyScheduler.RunOnGuiAsync(() => _videoProcessor.GetVideoInfo(inputPath));
        int totalFrames = Math.Max(1, info?.TotalFrames ?? 100);
        _lastProcessedVideoFrames = totalFrames;
        var (optVideoTile, optVideoPad) = await CpuTopologyScheduler.RunOnEngineAsync(() => _upscaler.GetOptimalTileConfig(isVideo: true));
        int tilesPerFrame = info != null
            ? Math.Max(1, (int)Math.Ceiling(info.Width / (double)optVideoTile) * (int)Math.Ceiling(info.Height / (double)optVideoTile))
            : 4;
        bool isInterp = selectedModel?.ModelType == "Frame Interpolate";
        var taskKind = isInterp ? ProcessingTaskKind.VideoFrameInterpolation : ProcessingTaskKind.VideoUpscale;

        _progressTracker.Begin(taskKind, selectedModel, _selectedBackend, isInterp ? Math.Max(1, totalFrames - 1) : totalFrames, tilesPerFrame, Math.Max(2, scale));
        _progressBar.Maximum = 1000;
        _progressBar.Value = 20;
        _statusLabel.Text = _progressTracker.StatusText;

        string vidExt = string.IsNullOrWhiteSpace(_encoderSettings.ContainerFormat)
            ? "mp4"
            : _encoderSettings.ContainerFormat.Trim().TrimStart('.').ToLowerInvariant();
        string desiredOutputPath = AppSettingsStore.BuildOutputBasePath(
            _selectedFilePath,
            _outputDirectory!,
            isInterp ? $"interp_{scale}x" : $"upscaled_{scale}x",
            AdvancedOptionsForm.AppendUpscaledSuffix) + $".{vidExt}";
        string outputPath = AppSettingsStore.ResolveOutputConflict(
            desiredOutputPath,
            AdvancedOptionsForm.SkipExistingFiles,
            AdvancedOptionsForm.AutoRenameOnConflict,
            out bool shouldSkipVideo);
        if (shouldSkipVideo && VideoProcessor.TryLoadCheckpoint(outputPath) == null)
        {
            _progressBar.Value = 1000;
            _statusLabel.Text = $"⏭ Eski video korundu (atlandı): {Path.GetFileName(outputPath)}";
            return outputPath;
        }

        // Checkpoint / Resume check
        int startFrameIndex = 0;
        var segments = new List<string>();
        string activeTargetPath = outputPath;
        var existingCp = VideoProcessor.TryLoadCheckpoint(outputPath);
        if (existingCp != null &&
            string.Equals(existingCp.InputPath, inputPath, StringComparison.OrdinalIgnoreCase) &&
            existingCp.ScaleFactor == scale &&
            existingCp.CompletedFrames < totalFrames)
        {
            var ask = MessageBox.Show(
                $"Bu video için {existingCp.CompletedFrames} / {existingCp.TotalFrames} karelik yarım kalmış kayıt bulundu.\n\nKaldığı yerden devam edilsin mi?",
                "Kaldığı Yerden Devam Et",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question);
            if (ask == DialogResult.Yes)
            {
                startFrameIndex = existingCp.CompletedFrames;
                segments.AddRange(existingCp.SegmentPaths);
                activeTargetPath = $"{outputPath}.part_{segments.Count}.mp4";
            }
            else
            {
                VideoProcessor.DeleteCheckpoint(outputPath, deleteSegments: true);
            }
        }
        else if (existingCp != null)
        {
            VideoProcessor.DeleteCheckpoint(outputPath, deleteSegments: true);
        }

        int lastReportedFrame = startFrameIndex;
        var progress = new Progress<VideoProcessor.VideoProcessingProgress>(p =>
        {
            lastReportedFrame = p.CurrentFrame;
            _progressTracker.ReportUnit(p.CurrentFrame);
            _progressBar.Value = _progressTracker.ProgressPermille;
            _statusLabel.Text = _progressTracker.StatusText;
        });

        var ct = _cts!.Token;
        try
        {
            int finishedFrames = await CpuTopologyScheduler.RunOnEngineAsync(() => _videoProcessor.UpscaleVideoAsync(
                inputPath,
                activeTargetPath,
                scale,
                optVideoTile,
                tilePad: optVideoPad,
                settings: _encoderSettings,
                maxFrames: null,
                progress,
                ct,
                _pauseGate,
                startFrameIndex)).Unwrap();

            if (segments.Count > 0)
            {
                segments.Add(activeTargetPath);
                _statusLabel.Text = "Video segmentleri kayıpsız birleştiriliyor...";
                await CpuTopologyScheduler.RunOnEngineAsync(() => VideoProcessor.ConcatenateMp4Segments(segments, outputPath));
                foreach (var seg in segments)
                {
                    if (!string.Equals(seg, outputPath, StringComparison.OrdinalIgnoreCase) && File.Exists(seg))
                        try { File.Delete(seg); } catch { }
                }
            }
            VideoProcessor.DeleteCheckpoint(outputPath, deleteSegments: false);
        }
        catch (OperationCanceledException)
        {
            if (lastReportedFrame > startFrameIndex && File.Exists(activeTargetPath) && new FileInfo(activeTargetPath).Length > 0)
            {
                string savedSeg = activeTargetPath;
                if (string.Equals(activeTargetPath, outputPath, StringComparison.OrdinalIgnoreCase))
                {
                    savedSeg = $"{outputPath}.part_0.mp4";
                    if (File.Exists(savedSeg)) File.Delete(savedSeg);
                    File.Move(outputPath, savedSeg);
                }
                segments.Add(savedSeg);
                VideoProcessor.SaveCheckpoint(new VideoProcessor.VideoCheckpoint(
                    inputPath, outputPath, _modelPath ?? string.Empty, scale, lastReportedFrame, totalFrames, segments));
                AppLogger.Info("Checkpoint kaydedildi: {0} / {1} kare ({2})", lastReportedFrame, totalFrames, savedSeg);
            }
            throw;
        }

        // Automatically load the resulting video into the preview player after video finishes
        var outInfo = await CpuTopologyScheduler.RunOnGuiAsync(() => _videoProcessor.GetVideoInfo(outputPath));
        if (outInfo != null)
        {
            _videoTransportBar.LoadVideo(outputPath, outInfo, _previewPictureBox);
            _videoTransportBar.Visible = true;
            _emptyStateCard.Visible = false;
        }

        _progressTracker.Complete(Loc.F("main.status.saved_video", Path.GetFileName(outputPath)));
        _progressBar.Value = _progressTracker.ProgressPermille;
        _statusLabel.Text = _progressTracker.StatusText;
        return outputPath;
    }

    private AudioProcessingSettings GetAudioSettingsFromUi()
    {
        int sr = _audioSampleRateCombo.SelectedIndex switch
        {
            0 => 48000,
            2 => 192000,
            _ => 96000
        };
        int bits = _audioBitDepthCombo.SelectedIndex switch
        {
            0 => 24,
            2 => 32,
            _ => 28
        };
        string fmt = _audioFormatCombo.SelectedIndex switch
        {
            1 => "wavpack",
            2 => "wav",
            3 => "alac",
            4 => "mp3",
            5 => "aac",
            6 => "opus",
            _ => "flac"
        };
        return new AudioProcessingSettings(
            TargetSampleRate: sr,
            BitDepth: bits,
            OutputFormat: fmt,
            UseLibSoxr: sr != 48000,
            SoxrPrecision: bits >= 28 ? 28.0 : 24.0,
            HighFreqBlend: 1.0f,
            NormalizePeak: _audioNormalizeCheck.Checked);
    }

    private async Task<string> ProcessSingleAudioAsync(ModelItem selectedModel, DeviceEnumerator.DeviceInfo device)
    {
        if (string.IsNullOrEmpty(_selectedFilePath)) return string.Empty;

        var audioSettings = GetAudioSettingsFromUi();
        string ext = AudioProcessor.ResolveOutputExtension(audioSettings.OutputFormat);
        int effectiveSr = AudioProcessor.ResolveEffectiveSampleRate(audioSettings.OutputFormat, audioSettings.TargetSampleRate);
        string srTag = effectiveSr >= 192000 ? "192k" : effectiveSr >= 96000 ? "96k" : "48k";
        string desiredAudioPath = AppSettingsStore.BuildOutputBasePath(
            _selectedFilePath,
            _outputDirectory!,
            $"ai_{srTag}_{audioSettings.BitDepth}bit",
            AdvancedOptionsForm.AppendUpscaledSuffix) + ext;
        string outputPath = AppSettingsStore.ResolveOutputConflict(
            desiredAudioPath,
            AdvancedOptionsForm.SkipExistingFiles,
            AdvancedOptionsForm.AutoRenameOnConflict,
            out bool shouldSkipAudio);
        if (shouldSkipAudio)
        {
            _progressBar.Value = 1000;
            _statusLabel.Text = $"⏭ Eski ses dosyası korundu (atlandı): {Path.GetFileName(outputPath)}";
            return outputPath;
        }

        _progressBar.Maximum = 1000;
        _progressBar.Value = 25;
        _statusLabel.Text = $"🎵 Hazırlanıyor: {selectedModel.DisplayName}...";

        var progress = new Progress<(double percent, string status)>(p =>
        {
            _progressBar.Value = Math.Clamp((int)Math.Round(p.percent * 10.0), 0, 1000);
            _statusLabel.Text = p.status;
        });

        var res = await AudioProcessor.ProcessAudioFileAsync(
            _selectedFilePath,
            outputPath,
            selectedModel.FullPath,
            device,
            _selectedBackend,
            audioSettings,
            progress,
            _cts!.Token);

        _lastProcessedAudioSeconds = res.Duration.TotalSeconds;

        // Generate Before/After FFT Spectrum comparison image after processing
        var (beforeBmp, afterBmp) = await CpuTopologyScheduler.RunOnGuiAsync(() =>
        {
            string titleBefore = $"📥 Kaynak: {Path.GetFileName(_selectedFilePath)} ({res.BeforeSampleRate / 1000.0:0.#} kHz)";
            string titleAfter = $"🚀 AI Çıktısı: {Path.GetFileName(res.OutputPath)} ({res.AfterSampleRate / 1000.0:0.#} kHz • {audioSettings.BitDepth}-bit SoX)";
            var bBmp = AudioDsp.RenderSpectrumBitmap(res.BeforeMono, res.BeforeSampleRate, titleBefore,
                $"{selectedModel.Architecture} • Süre: {res.Duration:mm\\:ss}");
            var aBmp = AudioDsp.RenderSpectrumBitmap(res.AfterMono, res.AfterSampleRate, titleAfter,
                $"{selectedModel.DisplayName} • Yeniden Sentezlenen Frekans Spektrumu",
                res.BeforeMono, res.BeforeSampleRate);
            return (bBmp, aBmp);
        });

        _audioBeforeSpectrum?.Dispose();
        _audioAfterSpectrum?.Dispose();
        _audioBeforeSpectrum = beforeBmp;
        _audioAfterSpectrum = afterBmp;

        _previewPictureBox.BeforeImage = _audioBeforeSpectrum;
        _previewPictureBox.Image = _audioAfterSpectrum;
        _previewPictureBox.ResetView();
        _previewPictureBox.Visible = true;
        _emptyStateCard.Visible = false;

        _progressBar.Value = 1000;
        _statusLabel.Text = Loc.F("main.status.saved_audio", Path.GetFileName(res.OutputPath), res.AfterSampleRate / 1000.0);
        return res.OutputPath;
    }

    private async Task ProcessBatchAsync(int scale)
    {
        if (string.IsNullOrEmpty(_selectedBatchInputFolder)) return;

        var files = BatchDirectoryScanner.EnumerateSupportedFiles(_selectedBatchInputFolder, _engineType, _batchExcludedFiles);

        if (files.Count == 0)
        {
            MessageBox.Show(Loc.T("dlg.batch_empty.msg"), Loc.T("dlg.batch_empty.title"), MessageBoxButtons.OK, MessageBoxIcon.Information);
            return;
        }

        var taskKind = _engineType switch
        {
            "Video" => ProcessingTaskKind.VideoUpscale,
            "Audio" => ProcessingTaskKind.AudioUpscale,
            _ => ProcessingTaskKind.ImageUpscale
        };

        var selectedModel = _modelCombo.SelectedItem as ModelItem;
        var device = _selectedDevice ?? DeviceEnumerator.SelectBestDevice(_devices)!;
        AudioProcessingSettings? audioSettings = _engineType == "Audio" ? GetAudioSettingsFromUi() : null;

        _progressTracker.Begin(
            taskKind,
            selectedModel,
            _selectedBackend,
            files.Count);
        _progressBar.Maximum = 1000;
        _progressBar.Value = 20;

        Task<OnnxDirectMlUpscaler.PreparedBatchImage>? prefetchedImageTask = (_engineType == "Image" && files.Count > 0)
            ? Task.Run(() => OnnxDirectMlUpscaler.PrepareImageForBatch(files[0], _upscaler.IsMattingModel), _cts!.Token)
            : null;
        Task? pendingImageSaveTask = null;

        try
        {
        for (int i = 0; i < files.Count; i++)
        {
            _cts!.Token.ThrowIfCancellationRequested();
            string file = files[i];
            _progressTracker.ReportUnit(i, phaseOverride: Loc.F("main.status.batch_phase", i + 1, files.Count, Path.GetFileName(file)));
            _progressBar.Value = _progressTracker.ProgressPermille;
            _statusLabel.Text = _progressTracker.StatusText;

            string relDir = Path.GetRelativePath(_selectedBatchInputFolder, Path.GetDirectoryName(file) ?? _selectedBatchInputFolder);
            string targetDir = (relDir == "." || string.IsNullOrEmpty(relDir))
                ? _outputDirectory!
                : Path.Combine(_outputDirectory!, relDir);
            Directory.CreateDirectory(targetDir);

            if (_engineType == "Image")
            {
                string batchTag = _upscaler.IsMattingModel
                    ? "matting"
                    : (ModelCatalog.IsRestorationOrMattingModel(selectedModel) ? "restored" : $"upscaled_{scale}x");
                string outBase = AppSettingsStore.BuildOutputBasePath(file, targetDir, batchTag, AdvancedOptionsForm.AppendUpscaledSuffix);
                bool lossless = AdvancedOptionsForm.LosslessCompression;
                bool lossy = AdvancedOptionsForm.LossyCompression;
                int quality = AdvancedOptionsForm.LossyQuality;
                var ct = _cts.Token;

                var prepared = prefetchedImageTask != null
                    ? await prefetchedImageTask
                    : await Task.Run(() => OnnxDirectMlUpscaler.PrepareImageForBatch(file, _upscaler.IsMattingModel), ct);
                prefetchedImageTask = (i + 1 < files.Count)
                    ? Task.Run(() => OnnxDirectMlUpscaler.PrepareImageForBatch(files[i + 1], _upscaler.IsMattingModel), ct)
                    : null;

                string ext = ImageProcessor.ResolveOutputExtension(prepared.SourceHasAlphaFormat || _upscaler.IsMattingModel, lossless, lossy);
                string resolved = AppSettingsStore.ResolveOutputConflict(
                    outBase + ext,
                    AdvancedOptionsForm.SkipExistingFiles,
                    AdvancedOptionsForm.AutoRenameOnConflict,
                    out bool skipItem);
                if (skipItem)
                {
                    prepared.Dispose();
                }
                else
                {
                    string resolvedItemBase = Path.Combine(
                        Path.GetDirectoryName(resolved) ?? targetDir,
                        Path.GetFileNameWithoutExtension(resolved));

                    OnnxDirectMlUpscaler.RawUpscaledImage rawResult;
                    try
                    {
                        rawResult = await Task.Run(
                            () => _upscaler.UpscalePreparedImageDeferred(prepared, scale, ct),
                            ct);
                    }
                    catch
                    {
                        prepared.Dispose();
                        throw;
                    }

                    if (pendingImageSaveTask != null)
                        await pendingImageSaveTask;

                    string srcFileCapture = file;
                    pendingImageSaveTask = Task.Run(() =>
                    {
                        using (rawResult)
                        using (Bitmap finalBmp = rawResult.ComposeFinalBitmap())
                        {
                            ImageProcessor.SaveWithOptions(
                                finalBmp,
                                resolvedItemBase,
                                lossless,
                                lossy,
                                quality,
                                srcFileCapture);
                        }
                    }, ct);
                }
            }
            else if (_engineType == "Audio" && selectedModel != null && audioSettings != null)
            {
                string ext = AudioProcessor.ResolveOutputExtension(audioSettings.OutputFormat);
                int effectiveSr = AudioProcessor.ResolveEffectiveSampleRate(audioSettings.OutputFormat, audioSettings.TargetSampleRate);
                string srTag = effectiveSr >= 192000 ? "192k" : effectiveSr >= 96000 ? "96k" : "48k";
                string desiredOut = AppSettingsStore.BuildOutputBasePath(file, targetDir, $"ai_{srTag}", AdvancedOptionsForm.AppendUpscaledSuffix) + ext;
                string outFile = AppSettingsStore.ResolveOutputConflict(
                    desiredOut,
                    AdvancedOptionsForm.SkipExistingFiles,
                    AdvancedOptionsForm.AutoRenameOnConflict,
                    out bool skipAudioItem);
                if (!skipAudioItem)
                {
                    await AudioProcessor.ProcessAudioFileAsync(
                        file,
                        outFile,
                        selectedModel.FullPath,
                        device,
                        _selectedBackend,
                        audioSettings,
                        progress: null,
                        _cts.Token);
                }
            }
            else
            {
                string vidExt = string.IsNullOrWhiteSpace(_encoderSettings.ContainerFormat)
                    ? "mp4"
                    : _encoderSettings.ContainerFormat.Trim().TrimStart('.').ToLowerInvariant();
                string desiredOut = AppSettingsStore.BuildOutputBasePath(file, targetDir, $"upscaled_{scale}x", AdvancedOptionsForm.AppendUpscaledSuffix) + $".{vidExt}";
                string outFile = AppSettingsStore.ResolveOutputConflict(
                    desiredOut,
                    AdvancedOptionsForm.SkipExistingFiles,
                    AdvancedOptionsForm.AutoRenameOnConflict,
                    out bool skipVideoItem);
                if (!skipVideoItem)
                {
                    var ct = _cts.Token;
                    await CpuTopologyScheduler.RunOnEngineAsync(() => _videoProcessor.UpscaleVideoAsync(
                        file, outFile, scale, 0, 0, _encoderSettings, null, null, ct)).Unwrap();
                }
            }

            _progressTracker.ReportUnit(i + 1);
            _progressBar.Value = _progressTracker.ProgressPermille;
            _statusLabel.Text = _progressTracker.StatusText;
        }

        if (pendingImageSaveTask != null)
            await pendingImageSaveTask;
        }
        finally
        {
            if (prefetchedImageTask != null)
            {
                try
                {
                    if (prefetchedImageTask.IsCompletedSuccessfully)
                        prefetchedImageTask.Result.Dispose();
                    else
                        _ = prefetchedImageTask.ContinueWith(
                            t => { if (t.IsCompletedSuccessfully) t.Result.Dispose(); },
                            TaskScheduler.Default);
                }
                catch { }
            }
            if (pendingImageSaveTask != null && !pendingImageSaveTask.IsCompleted)
            {
                try { await pendingImageSaveTask; } catch { }
            }
        }

        _progressTracker.Complete(Loc.F("main.status.batch_done", files.Count));
        _progressBar.Value = _progressTracker.ProgressPermille;
        _statusLabel.Text = _progressTracker.StatusText;
    }

    private void OnCancelClick(object? sender, EventArgs e)
    {
        _isPaused = false;
        _pauseGate.Set();
        _cts?.Cancel();
    }

    private void OnPauseResumeClick(object? sender, EventArgs e)
    {
        _isPaused = !_isPaused;
        if (_isPaused)
        {
            _pauseGate.Reset();
            _pauseBtn.Text = "▶ Devam Et";
            _statusLabel.Text = "Duraklatıldı — Devam Et'e basıldığında kaldığı kareden sürer.";
        }
        else
        {
            _pauseGate.Set();
            _pauseBtn.Text = "⏸ Duraklat";
        }
    }

    private void OnVideoQualityQuickChanged(object? sender, EventArgs e)
    {
        if (_suppressReload) return;
        int crf = _videoQualityCombo.SelectedIndex switch
        {
            0 => 0,
            1 => 16,
            3 => 24,
            _ => 18
        };
        _encoderSettings = _encoderSettings with { Crf = crf };
        SaveCurrentSettings();
        _statusLabel.Text = $"Video sıkıştırma kalitesi güncellendi: CRF {crf}";
    }

    private async void OnLiveVideoPreviewClick(object? sender, EventArgs e)
    {
        if (string.IsNullOrEmpty(_selectedFilePath) || _modelCombo.SelectedItem is not ModelItem selectedModel)
            return;

        Bitmap? rawFrame = _videoTransportBar.GetCurrentFrameClone();
        if (rawFrame == null)
        {
            MessageBox.Show("Önizlenecek video karesi henüz hazır değil.", "Canlı AI Önizleme", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return;
        }

        _videoTransportBar.PausePlayback();
        _cts = new CancellationTokenSource();
        SetProcessingState(true);
        _statusLabel.Text = "⚡ Canlı AI Önizleme (1 Kare) işleniyor...";
        try
        {
            var device = _selectedDevice ?? _devices.FirstOrDefault() ?? new DeviceEnumerator.DeviceInfo { Name = "CPU", DeviceType = DeviceEnumerator.DeviceType.CPU };
            int scale = ModelCatalog.IsRestorationOrMattingModel(_modelCombo.SelectedItem as ModelItem) ? 1 : Math.Max(1, _scaleSlider.Value);
            string modelPath = selectedModel.FullPath;
            string backend = _selectedBackend;
            var ct = _cts.Token;

            if (!_upscaler.IsLoaded || !string.Equals(_modelPath, modelPath, StringComparison.OrdinalIgnoreCase) || _loadedBackend != backend)
            {
                await CpuTopologyScheduler.RunOnEngineAsync(() => _upscaler.LoadModel(device, modelPath, backend), ct);
                _modelPath = modelPath;
                _loadedBackend = backend;
            }

            Bitmap upscaled = await CpuTopologyScheduler.RunOnEngineAsync(() =>
                _upscaler.UpscaleImageTiled(rawFrame, scale, 0, 0, null, ct, isVideo: false));

            _livePreviewBeforeBitmap?.Dispose();
            _livePreviewAfterBitmap?.Dispose();
            _livePreviewBeforeBitmap = rawFrame;
            _livePreviewAfterBitmap = upscaled;
            rawFrame = null;

            _wmpVideoHost.Visible = false;
            _previewPictureBox.BeforeImage = _livePreviewBeforeBitmap;
            _previewPictureBox.Image = _livePreviewAfterBitmap;
            _previewPictureBox.ResetView();
            _previewPictureBox.Visible = true;
            _emptyStateCard.Visible = false;
            _statusLabel.Text = $"⚡ Canlı AI Önizleme hazır ({_livePreviewAfterBitmap.Width}×{_livePreviewAfterBitmap.Height}) — Karşılaştırma sürgüsünü sürükleyin.";
        }
        catch (OperationCanceledException)
        {
            _statusLabel.Text = Loc.T("main.status.canceled");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Canlı AI önizleme hatası:\n{ex.Message}", "Hata", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            rawFrame?.Dispose();
            await ReleaseMemoryAfterJobAsync();
            SetProcessingState(false);
            _cts?.Dispose();
            _cts = null;
            UpdateStartButton();
        }
    }

    private void SetProcessingState(bool processing)
    {
        if (!processing)
        {
            _isPaused = false;
            _pauseGate.Set();
            _pauseBtn.Text = "⏸ Duraklat";
        }
        _startBtn.Enabled = !processing;
        _cancelBtn.Visible = processing;
        _pauseBtn.Visible = processing && string.Equals(_engineType, "Video", StringComparison.OrdinalIgnoreCase);
        _cancelBtn.Location = new Point(Math.Max(10, _bottomProgressHost.Width - _cancelBtn.Width - 14), 5);
        _pauseBtn.Location = new Point(Math.Max(10, _cancelBtn.Left - _pauseBtn.Width - 8), 5);
        int rightEdge = _pauseBtn.Visible ? _pauseBtn.Left : (_cancelBtn.Visible ? _cancelBtn.Left : _bottomProgressHost.Width);
        _statusLabel.Width = Math.Max(120, rightEdge - 24);
        _selectInputBtn.Enabled = !processing;
        _outputDirBtn.Enabled = !processing;
        _advancedBtn.Enabled = !processing;
        _videoQualityCombo.Enabled = !processing;
        _livePreviewBtn.Enabled = !processing;
        _engineTypeCombo.Enabled = !processing;
        _modelCombo.Enabled = !processing;
        _backendCombo.Enabled = !processing;
        _deviceCombo.Enabled = !processing;
        _scaleSlider.Enabled = !processing;
        _audioSampleRateCombo.Enabled = !processing;
        _audioBitDepthCombo.Enabled = !processing;
        _audioFormatCombo.Enabled = !processing;
        _audioNormalizeCheck.Enabled = !processing;
        _batchTreeBtn.Enabled = !processing;
    }

    private void UpdateStartButton()
    {
        // If no input file/folder is selected, the main purple button remains grayed out (disabled)
        bool hasSource = _batchSwitch.IsChecked
            ? !string.IsNullOrEmpty(_selectedBatchInputFolder)
            : !string.IsNullOrEmpty(_selectedFilePath);

        _startBtn.Enabled = hasSource && !string.IsNullOrEmpty(_outputDirectory);
    }

    private void ApplySavedSettings()
    {
        var s = AppSettingsStore.Load();
        _suppressReload = true;

        try
        {
            AdvancedOptionsForm.ApplyPersisted(
                s.LosslessCompression,
                s.TileProcessing,
                s.LossyCompression,
                s.AiAlphaUpscale,
                s.LossyQuality,
                s.SkipExistingFiles,
                s.AutoRenameOnConflict,
                s.PreserveMetadata,
                s.OpenOutputOnFinish,
                s.ReleaseMemoryAfterFinish,
                s.PostCompletionPowerAction,
                s.AppendUpscaledSuffix,
                s.AlphaCutoutMode,
                s.MattingBleedThresholdPercent);

            if (s.Encoder != null)
                _encoderSettings = AppSettingsStore.ToEncoderSettings(s.Encoder);

            _scaleSlider.Value = Math.Clamp(s.ScaleFactor, _scaleSlider.Minimum, _scaleSlider.Maximum);
            UpdateScaleControlForModel();

            if (!string.IsNullOrWhiteSpace(s.OutputDirectory) && Directory.Exists(s.OutputDirectory))
            {
                _outputDirectory = s.OutputDirectory;
                _outputHintLabel.Text = _outputDirectory;
            }

            if (string.Equals(s.EngineType, "Video", StringComparison.OrdinalIgnoreCase))
                _engineTypeCombo.SelectedIndex = 1;
            else if (string.Equals(s.EngineType, "Audio", StringComparison.OrdinalIgnoreCase))
                _engineTypeCombo.SelectedIndex = 2;
            else
                _engineTypeCombo.SelectedIndex = 0;

            _audioSampleRateCombo.SelectedIndex = s.AudioSampleRate switch { 48000 => 0, 192000 => 2, _ => 1 };
            _audioBitDepthCombo.SelectedIndex = s.AudioBitDepth switch { 24 => 0, 32 => 2, _ => 1 };
            _audioFormatCombo.SelectedIndex = (s.AudioOutputFormat ?? "flac").ToLowerInvariant() switch
            {
                "wavpack" or "wv" => 1,
                "wav" => 2,
                "alac" => 3,
                "mp3" => 4,
                "aac" => 5,
                "opus" => 6,
                _ => 0
            };
            ImageProcessor.PreferredOutputFormat = string.IsNullOrWhiteSpace(s.ImageOutputFormat) ? "auto" : s.ImageOutputFormat;
            _audioNormalizeCheck.Checked = s.AudioNormalizePeak;
            _lastVisualModelPath = s.ModelPath;
            _lastAudioModelPath = s.AudioModelPath;

            if (string.Equals(s.Backend, "TensorRT", StringComparison.OrdinalIgnoreCase))
            {
                _backendCombo.SelectedIndex = 0;
                _selectedBackend = "TensorRT";
                UpdateDeviceListForBackend("TensorRT");
                _suppressReload = true;
            }
            else if (string.Equals(s.Backend, "CUDA", StringComparison.OrdinalIgnoreCase))
            {
                _backendCombo.SelectedIndex = 1;
                _selectedBackend = "CUDA";
                UpdateDeviceListForBackend("CUDA");
                _suppressReload = true;
            }
            else if (string.Equals(s.Backend, "OpenVINO", StringComparison.OrdinalIgnoreCase))
            {
                _backendCombo.SelectedIndex = 2;
                _selectedBackend = "OpenVINO";
                UpdateDeviceListForBackend("OpenVINO");
                _suppressReload = true;
            }
            else if (string.Equals(s.Backend, "ROCm", StringComparison.OrdinalIgnoreCase))
            {
                _backendCombo.SelectedIndex = 3;
                _selectedBackend = "ROCm";
                UpdateDeviceListForBackend("ROCm");
                _suppressReload = true;
            }
            else if (string.Equals(s.Backend, "QNN", StringComparison.OrdinalIgnoreCase))
            {
                _backendCombo.SelectedIndex = 4;
                _selectedBackend = "QNN";
                UpdateDeviceListForBackend("QNN");
                _suppressReload = true;
            }
            else if (string.Equals(s.Backend, "CPU", StringComparison.OrdinalIgnoreCase))
            {
                _selectedBackend = "CPU";
            }

            if (!string.IsNullOrWhiteSpace(s.DeviceName))
            {
                for (int i = 0; i < _deviceCombo.Items.Count; i++)
                {
                    if (_deviceCombo.Items[i] is DeviceEnumerator.DeviceInfo d &&
                        string.Equals(d.Name, s.DeviceName, StringComparison.OrdinalIgnoreCase))
                    {
                        _deviceCombo.SelectedIndex = i;
                        _selectedDevice = d;
                        break;
                    }
                }
            }

            RefreshModelsForCurrentEngine();
            string? targetModel = string.Equals(_engineType, "Audio", StringComparison.OrdinalIgnoreCase)
                ? s.AudioModelPath
                : s.ModelPath;
            if (!string.IsNullOrWhiteSpace(targetModel))
            {
                for (int i = 0; i < _modelCombo.Items.Count; i++)
                {
                    if (_modelCombo.Items[i] is ModelItem mi &&
                        string.Equals(mi.FullPath, targetModel, StringComparison.OrdinalIgnoreCase))
                    {
                        _modelCombo.SelectedIndex = i;
                        _modelDroprightPanel.UpdateSelectedModel(mi);
                        break;
                    }
                }
            }
        }
        finally
        {
            _suppressReload = false;
            _adjustSidebarLayout?.Invoke();
            UpdateStartButton();
        }
    }

    private void SaveCurrentSettings()
    {
        var model = _modelCombo.SelectedItem as ModelItem;
        string? visualPath = ModelCatalog.IsAudioModel(model) ? _lastVisualModelPath : (model?.FullPath ?? _lastVisualModelPath);
        string? audioPath = ModelCatalog.IsAudioModel(model) ? (model?.FullPath ?? _lastAudioModelPath) : _lastAudioModelPath;

        AppSettingsStore.Save(
            visualPath,
            _selectedBackend,
            _selectedDevice?.Name,
            _engineType,
            _scaleSlider.Value,
            _outputDirectory,
            _encoderSettings,
            audioPath,
            GetAudioSettingsFromUi());
    }

    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        SaveCurrentSettings();
        _cts?.Cancel();
        _notifier.Dispose();
        _upscaler.Dispose();
        _videoProcessor.Dispose();
        _sourceBitmap?.Dispose();
        _resultBitmap?.Dispose();
        _audioBeforeSpectrum?.Dispose();
        _audioAfterSpectrum?.Dispose();
        _livePreviewBeforeBitmap?.Dispose();
        _livePreviewAfterBitmap?.Dispose();
        base.OnFormClosed(e);
    }
}
