using System.Drawing;
using FFMediaToolkit.Encoding;

namespace LocalAIUpscaler;

/// <summary>
/// Phone-sized (portrait aspect, 340×660 px ~ 7×15-17 cm), resizable (FormBorderStyle.Sizable),
/// maximize/minimize buttons disabled (only close [X] button enabled),
/// Halloween-themed window containing FFMediaToolkit video encoder settings.
/// </summary>
public sealed class AdvancedOptionsForm : Form
{
    private readonly HalloweenComboBox _cmbCodec = new();
    private readonly HalloweenComboBox _cmbContainer = new();
    private readonly HalloweenComboBox _cmbPreset = new();
    private readonly HalloweenComboBox _cmbPixelFormat = new();
    private readonly HalloweenComboBox _cmbTune = new();

    private readonly HalloweenNumericUpDown _numCrf = new() { Minimum = 0, Maximum = 51, Value = 18 };
    private readonly HalloweenNumericUpDown _numCrfMax = new() { Minimum = 0, Maximum = 51, Value = 0 };
    private readonly HalloweenNumericUpDown _numBitrate = new() { Minimum = 0, Maximum = 200_000_000, Increment = 500_000, Value = 0 };
    private readonly HalloweenNumericUpDown _numGopSize = new() { Minimum = 1, Maximum = 10000, Value = 250 };
    private readonly HalloweenNumericUpDown _numMaxBFrames = new() { Minimum = 0, Maximum = 16, Value = 4 };
    private readonly HalloweenNumericUpDown _numMinQp = new() { Minimum = 0, Maximum = 51, Value = 0 };
    private readonly HalloweenNumericUpDown _numMaxQp = new() { Minimum = 0, Maximum = 51, Value = 0 };
    private readonly HalloweenNumericUpDown _numSceneDetection = new() { Minimum = 0, Maximum = 255, Value = 40 };
    private readonly HalloweenNumericUpDown _numRefFrames = new() { Minimum = 1, Maximum = 64, Value = 1 };
    private readonly TextBox _txtProfile = new();
    private readonly TextBox _txtLevel = new();

    public VideoProcessor.EncoderSettings SelectedSettings { get; private set; }

    private readonly bool _isVideoMode;
    private readonly bool _isAudioMode;
    private readonly DeviceEnumerator.DeviceInfo? _currentDevice;

    public AdvancedOptionsForm(
        VideoProcessor.EncoderSettings currentSettings,
        DeviceEnumerator.DeviceInfo? currentDevice = null,
        bool isVideoMode = true,
        bool isAudioMode = false)
    {
        _currentDevice = currentDevice;
        SelectedSettings = currentSettings;
        _isVideoMode = isVideoMode;
        _isAudioMode = isAudioMode;

        Text = Loc.T("adv.title");
        Size = isVideoMode ? new Size(495, 980) : (isAudioMode ? new Size(465, 440) : new Size(451, 876));
        MinimumSize = new Size(360, 420);
        StartPosition = FormStartPosition.CenterParent;
        BackColor = HalloweenTheme.BgDeep;
        ForeColor = HalloweenTheme.TextPrimary;
        Font = new Font("Segoe UI", 9.25f);
        Icon = HalloweenTheme.LoadEmbeddedIcon();

        FormBorderStyle = FormBorderStyle.Sizable;
        MaximizeBox = false;
        MinimizeBox = false;
        ControlBox = true;
        ShowIcon = false;
        ShowInTaskbar = false;

        BuildUI();
        ApplySettingsToControls(currentSettings);
    }

    private void BuildUI()
    {
        var bottomBar = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 80,
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(14, 8, 14, 8)
        };

        var btnSave = new HalloweenButton
        {
            Text = Loc.T("adv.apply_close"),
            Dock = DockStyle.Fill,
            Variant = HalloweenButtonVariant.Orange
        };
        btnSave.Click += (s, e) =>
        {
            SelectedSettings = BuildSettingsFromControls();
            s_losslessCompression = _chkLossless.Checked;
            s_tileProcessing = _chkTile.Checked;
            s_lossyCompression = _chkLossy.Checked;
            s_aiAlphaUpscale = _chkAiAlpha.Checked;
            s_alphaCutoutMode = Math.Clamp(_cmbAlphaCutoutMode.SelectedIndex, 0, 2);
            s_mattingBleedThresholdPercent = Math.Clamp((int)_numMattingBleedPercent.Value, 0, 100);
            s_lossyQuality = _sldQuality.Value;
            ImageProcessor.PngMode = (PngCompressionMode)Math.Clamp(_cmbPngMode.SelectedIndex, 0, 2);
            ImageProcessor.PreferredOutputFormat = _cmbImageOutFormat.SelectedIndex switch
            {
                1 => "png",
                2 => "webp",
                3 => "jpg",
                4 => "tiff",
                5 => "tga",
                _ => "auto"
            };
            s_appendUpscaledSuffix = _chkAppendSuffix.Checked;
            s_skipExistingFiles = _chkSkipExisting.Checked;
            s_autoRenameOnConflict = _chkAutoRename.Checked;
            s_preserveMetadata = _chkPreserveMeta.Checked;
            s_openOutputOnFinish = _chkOpenOutput.Checked;
            s_releaseMemoryAfterFinish = _chkReleaseMem.Checked;
            s_postCompletionPowerAction = Math.Clamp(_cmbPowerAction.SelectedIndex, 0, 2);
            DialogResult = DialogResult.OK;
            Close();
        };
        bottomBar.Controls.Add(btnSave);

        var scrollPanel = new ScrollbarHiddenPanel
        {
            Dock = DockStyle.Fill,
            AutoScroll = true,
            BackColor = HalloweenTheme.BgDeep,
            Padding = new Padding(14, 12, 14, 12)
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

        int row = 0;

        var lblHeader = new HalloweenLabel
        {
            Text = Loc.T("adv.video_header"),
            Font = HalloweenTheme.GetFontHeaders(14f),
            ForeColor = HalloweenTheme.PurpleViolin,
            AutoSize = true,
            Anchor = AnchorStyles.None // title centered in cell
        };
        stack.Controls.Add(lblHeader, 0, row++);

        var lblStatus = new Label
        {
            Text = VideoProcessor.GetFFmpegStatus(),
            Font = new Font("Segoe UI", 8.25f),
            ForeColor = HalloweenTheme.TextSecondary,
            AutoSize = true,
            Margin = new Padding(0, 2, 0, 8)
        };
        stack.Controls.Add(lblStatus, 0, row++);

        // Quick Presets
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.quick_presets")), 0, row++);
        var presetGrid = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            Height = 85,
            ColumnCount = 4,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 0, 0, 8)
        };
        presetGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25f));
        presetGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25f));
        presetGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25f));
        presetGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 25f));

        var gpuLabel = _currentDevice?.VendorId switch
        {
            0x1002 => "🚀 AMD AMF",
            0x10DE => "🚀 NVENC",
            0x8086 => "🚀 Intel QSV",
            _ => Loc.T("adv.preset.gpu_auto")
        };
        var btnGpu = new HalloweenButton { Text = gpuLabel, Dock = DockStyle.Fill, Variant = HalloweenButtonVariant.Orange };
        btnGpu.Click += (s, e) =>
        {
            var hwCodec = _currentDevice != null ? DeviceEnumerator.GetRecommendedCodec(_currentDevice) : "h264_amf";
            ApplySettingsToControls(new VideoProcessor.EncoderSettings
            {
                CodecName = hwCodec,
                Crf = 19,
                Preset = EncoderPreset.Fast,
                PixelFormat = "yuv420p",
                GopSize = 250,
                MaxBFrames = 2,
                SceneDetection = 40
            });
        };

        var btnHq = new HalloweenButton { Text = Loc.T("adv.preset.hq"), Dock = DockStyle.Fill, Variant = HalloweenButtonVariant.Orange };
        var btnFast = new HalloweenButton { Text = Loc.T("adv.preset.fast"), Dock = DockStyle.Fill, Variant = HalloweenButtonVariant.Orange };
        var btnSmall = new HalloweenButton { Text = Loc.T("adv.preset.small"), Dock = DockStyle.Fill, Variant = HalloweenButtonVariant.Orange };

        btnHq.Click += (s, e) => ApplySettingsToControls(VideoProcessor.EncoderSettings.HighQuality);
        btnFast.Click += (s, e) => ApplySettingsToControls(VideoProcessor.EncoderSettings.FastEncode);
        btnSmall.Click += (s, e) => ApplySettingsToControls(VideoProcessor.EncoderSettings.SmallFile);

        presetGrid.Controls.Add(btnGpu, 0, 0);
        presetGrid.Controls.Add(btnHq, 1, 0);
        presetGrid.Controls.Add(btnFast, 2, 0);
        presetGrid.Controls.Add(btnSmall, 3, 0);
        stack.Controls.Add(presetGrid, 0, row++);

        // Codec Selection
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.video_codec")), 0, row++);
        PopulateCodecs();
        _cmbCodec.Dock = DockStyle.Top;
        _cmbCodec.Margin = new Padding(0, 0, 0, 8);
        stack.Controls.Add(_cmbCodec, 0, row++);

        // Container (MP4 / MKV / WebM)
        stack.Controls.Add(CreateSectionTitle("Video Kapsayıcı (Container)"), 0, row++);
        _cmbContainer.Items.AddRange(new object[]
        {
            "MP4 (.mp4 — Evrensel Uyum)",
            "MKV (.mkv — Matroska / Çoklu Codec)",
            "WebM (.webm — VP9 / AV1 Web)"
        });
        _cmbContainer.Dock = DockStyle.Top;
        _cmbContainer.Margin = new Padding(0, 0, 0, 8);
        stack.Controls.Add(_cmbContainer, 0, row++);

        // Encoder Preset
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.speed_preset")), 0, row++);
        _cmbPreset.Items.AddRange(new object[]
        {
            "Ultrafast", "Superfast", "Veryfast", "Faster", "Fast", "Medium", "Slow", "Slower", "Veryslow"
        });
        _cmbPreset.Dock = DockStyle.Top;
        _cmbPreset.Margin = new Padding(0, 0, 0, 8);
        stack.Controls.Add(_cmbPreset, 0, row++);

        // Pixel Format
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.pixel_format")), 0, row++);
        _cmbPixelFormat.Items.AddRange(new object[]
        {
            "YUV420p (8-bit)", "YUV420p10le (10-bit HDR)", "YUV422p", "YUV444p"
        });
        _cmbPixelFormat.Dock = DockStyle.Top;
        _cmbPixelFormat.Margin = new Padding(0, 0, 0, 8);
        stack.Controls.Add(_cmbPixelFormat, 0, row++);

        // Tune
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.tune")), 0, row++);
        _cmbTune.Items.AddRange(new object[]
        {
            "None", "Film", "Animation", "Grain", "PSNR", "SSIM", "Fastdecode", "Zerolatency"
        });
        _cmbTune.Dock = DockStyle.Top;
        _cmbTune.Margin = new Padding(0, 0, 0, 10);
        stack.Controls.Add(_cmbTune, 0, row++);

        // Quality and Bitrate Parameters
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.rate_control")), 0, row++);
        var rateGrid = CreateTwoColumnGrid();
        AddGridRow(rateGrid, 0, Loc.T("adv.crf"), _numCrf);
        AddGridRow(rateGrid, 1, Loc.T("adv.crf_max"), _numCrfMax);
        AddGridRow(rateGrid, 2, Loc.T("adv.bitrate"), _numBitrate);
        AddGridRow(rateGrid, 3, Loc.T("adv.gop"), _numGopSize);
        AddGridRow(rateGrid, 4, Loc.T("adv.bframes"), _numMaxBFrames);
        stack.Controls.Add(rateGrid, 0, row++);

        // Advanced Codec Parameters
        stack.Controls.Add(CreateSectionTitle(Loc.T("adv.stream_params")), 0, row++);
        var advGrid = CreateTwoColumnGrid();
        AddGridRow(advGrid, 0, Loc.T("adv.scene_threshold"), _numSceneDetection);
        AddGridRow(advGrid, 1, Loc.T("adv.ref_frames"), _numRefFrames);
        AddGridRow(advGrid, 2, Loc.T("adv.min_qp"), _numMinQp);
        AddGridRow(advGrid, 3, Loc.T("adv.max_qp"), _numMaxQp);
        AddGridRow(advGrid, 4, Loc.T("adv.profile"), _txtProfile);
        AddGridRow(advGrid, 5, Loc.T("adv.level"), _txtLevel);
        stack.Controls.Add(advGrid, 0, row++);

        // ---------- IMAGE TAB ----------
        var imageStack = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            BackColor = Color.Transparent,
            Visible = false
        };
        imageStack.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        var imgHeader = new HalloweenLabel
        {
            Text = Loc.T("adv.image_header"),
            Font = HalloweenTheme.GetFontHeaders(14f),
            ForeColor = HalloweenTheme.PurpleViolin,
            AutoSize = true,
            Anchor = AnchorStyles.None,
            Margin = new Padding(0, 0, 0, 12)
        };
        imageStack.Controls.Add(imgHeader, 0, 0);

        _chkLossless.Text = Loc.T("adv.img.lossless");
        _chkTile.Text = Loc.T("adv.img.tile");
        _chkLossy.Text = Loc.T("adv.img.lossy");
        _chkAiAlpha.Text = Loc.T("adv.img.ai_alpha");
        foreach (var c in new[] { _chkLossless, _chkTile, _chkLossy, _chkAiAlpha })
        {
            c.Dock = DockStyle.Top;
            c.Height = 30;
            c.Margin = new Padding(0, 4, 0, 4);
        }
        _chkLossless.Checked = s_losslessCompression;
        _chkTile.Checked = s_tileProcessing;
        _chkLossy.Checked = s_lossyCompression;
        _chkAiAlpha.Checked = s_aiAlphaUpscale;
        imageStack.Controls.Add(_chkLossless, 0, 1);
        imageStack.Controls.Add(_chkTile, 0, 2);
        imageStack.Controls.Add(_chkLossy, 0, 3);
        imageStack.Controls.Add(_chkAiAlpha, 0, 4);

        _lblQuality.AutoSize = true;
        _lblQuality.ForeColor = HalloweenTheme.PumpkinLight;
        _lblQuality.Margin = new Padding(0, 10, 0, 2);
        _sldQuality.Minimum = 1;
        _sldQuality.Maximum = 100;
        _sldQuality.Value = s_lossyQuality;
        _sldQuality.Dock = DockStyle.Top;
        _sldQuality.Margin = new Padding(0, 0, 0, 8);
        _sldQuality.ValueChanged += (s, e) => UpdateQualityLabel();
        void SyncQualitySliderState()
        {
            _sldQuality.Enabled = _chkLossy.Checked || _chkLossless.Checked;
            _sldQuality.Invalidate();
        }
        _chkLossy.CheckedChanged += (s, e) => SyncQualitySliderState();
        _chkLossless.CheckedChanged += (s, e) => SyncQualitySliderState();
        SyncQualitySliderState();
        UpdateQualityLabel();
        imageStack.Controls.Add(_lblQuality, 0, 5);
        imageStack.Controls.Add(_sldQuality, 0, 6);

        var lblPng = new Label
        {
            Text = "PNG sıkıştırma (kayıpsız, çok çekirdekli):",
            AutoSize = true,
            ForeColor = HalloweenTheme.PumpkinLight,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 10, 0, 2)
        };
        _cmbPngMode.Items.AddRange(new object[]
        {
            "Hızlı (tek çekirdek, zlib 3)",
            "Dengeli (çok çekirdek, zlib optimal)",
            "Maksimum (çok çekirdek, en küçük dosya)"
        });
        _cmbPngMode.SelectedIndex = (int)ImageProcessor.PngMode;
        _cmbPngMode.Dock = DockStyle.Top;
        _cmbPngMode.Margin = new Padding(0, 0, 0, 8);
        imageStack.Controls.Add(lblPng, 0, 7);
        imageStack.Controls.Add(_cmbPngMode, 0, 8);

        var lblImgOut = new Label
        {
            Text = "Çıkış Görsel Formatı:",
            AutoSize = true,
            ForeColor = HalloweenTheme.PumpkinLight,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 10, 0, 2)
        };
        _cmbImageOutFormat.Items.AddRange(new object[]
        {
            "Otomatik (Yukarıdaki Kayıpsız/Kayıplı ayarına göre)",
            "PNG (.png — Kayıpsız)",
            "WebP (.webp — Modern & Şeffaf)",
            "JPG (.jpg — Küçük Boyut)",
            "TIFF (.tiff — Arşiv / Baskı)",
            "TGA (.tga — Oyun Doku)"
        });
        _cmbImageOutFormat.SelectedIndex = (ImageProcessor.PreferredOutputFormat ?? "auto").ToLowerInvariant() switch
        {
            "png" => 1,
            "webp" => 2,
            "jpg" => 3,
            "tiff" => 4,
            "tga" => 5,
            _ => 0
        };
        _cmbImageOutFormat.Dock = DockStyle.Top;
        _cmbImageOutFormat.Margin = new Padding(0, 0, 0, 8);
        imageStack.Controls.Add(lblImgOut, 0, 9);
        imageStack.Controls.Add(_cmbImageOutFormat, 0, 10);

        var lblAlphaCutout = new Label
        {
            Text = "Şeffaflık / Kenar Modu (Cutout / Minecraft):",
            AutoSize = true,
            ForeColor = HalloweenTheme.PumpkinLight,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 10, 0, 2)
        };
        _cmbAlphaCutoutMode.Items.AddRange(new object[]
        {
            "Yumuşak (Standart — Yarı şeffaf kenarlar korunur)",
            "Otomatik Cutout (Dıştan içe sızma taraması, kaynak yumuşaksa korur)",
            "Zorla Cutout (Dıştan içe tarama — İç delik açmaz, tüm öğe alfa=255)"
        });
        _cmbAlphaCutoutMode.SelectedIndex = Math.Clamp(s_alphaCutoutMode, 0, 2);
        _cmbAlphaCutoutMode.Dock = DockStyle.Top;
        _cmbAlphaCutoutMode.Margin = new Padding(0, 0, 0, 6);
        imageStack.Controls.Add(lblAlphaCutout, 0, 11);
        imageStack.Controls.Add(_cmbAlphaCutoutMode, 0, 12);

        var bleedRow = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            ColumnCount = 2,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 2, 0, 8)
        };
        bleedRow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));
        bleedRow.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 86f));
        var lblBleed = new Label
        {
            Text = "BiRefNet Dıştan İçe Sızma Eşiği (%):",
            AutoSize = true,
            Anchor = AnchorStyles.Left,
            ForeColor = HalloweenTheme.TextSecondary,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 6, 8, 0)
        };
        _numMattingBleedPercent.Minimum = 0;
        _numMattingBleedPercent.Maximum = 100;
        _numMattingBleedPercent.Increment = 5;
        _numMattingBleedPercent.Value = Math.Clamp(s_mattingBleedThresholdPercent, 0, 100);
        _numMattingBleedPercent.Dock = DockStyle.Fill;
        bleedRow.Controls.Add(lblBleed, 0, 0);
        bleedRow.Controls.Add(_numMattingBleedPercent, 1, 0);
        imageStack.Controls.Add(bleedRow, 0, 13);

        // ---------- TAB BAR ----------
        var tabBar = new Panel { Dock = DockStyle.Top, Height = 46, BackColor = HalloweenTheme.BgDeep, Padding = new Padding(14, 8, 14, 4) };
        var tabImage = new ModelTabButton { TabText = Loc.T("adv.tab.image"), IsActive = true, Bounds = new Rectangle(14, 8, 130, 32) };
        var tabVideo = new ModelTabButton { TabText = Loc.T("adv.tab.video"), IsActive = false, Bounds = new Rectangle(152, 8, 130, 32) };
        void ShowTab(bool image)
        {
            tabImage.IsActive = image;
            tabVideo.IsActive = !image;
            imageStack.Visible = image;
            stack.Visible = !image;
        }
        tabImage.Click += (s, e) => ShowTab(true);
        tabVideo.Click += (s, e) => ShowTab(false);
        tabBar.Controls.Add(tabImage);
        tabBar.Controls.Add(tabVideo);

        // ---------- COMMON GENERAL & PROTECTION OPTIONS ----------
        var generalStack = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            BackColor = Color.Transparent,
            Padding = new Padding(0, 8, 0, 4)
        };
        generalStack.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        generalStack.Controls.Add(CreateSectionTitle("🛡️ Çakışma Koruması, Meta Veri & Otomasyon"), 0, 0);

        _chkAppendSuffix.Text = "Çıktı adına _upscaled eki ekle (kapalıysa orijinal ad)";
        _chkSkipExisting.Text = "Eski dosyaların üstüne yazma (hedef dosya varsa atla)";
        _chkAutoRename.Text = "Çakışmada üzerine yazmak yerine numaralandır (_2, _3)";
        _chkPreserveMeta.Text = "Kaynak meta verilerini (EXIF / ICC / Ses etiketleri) koru";
        _chkOpenOutput.Text = "İşlem bitince çıktı klasörünü aç";
        _chkReleaseMem.Text = "İş bitiminde VRAM ve RAM belleğini temizle";

        _chkAppendSuffix.Checked = s_appendUpscaledSuffix;
        _chkSkipExisting.Checked = s_skipExistingFiles;
        _chkAutoRename.Checked = s_autoRenameOnConflict;
        _chkPreserveMeta.Checked = s_preserveMetadata;
        _chkOpenOutput.Checked = s_openOutputOnFinish;
        _chkReleaseMem.Checked = s_releaseMemoryAfterFinish;

        void SyncRenameState()
        {
            _chkAutoRename.Enabled = _chkSkipExisting.Checked;
            _chkAutoRename.Invalidate();
        }
        _chkSkipExisting.CheckedChanged += (_, _) => SyncRenameState();
        SyncRenameState();

        int gRow = 1;
        foreach (var gc in new[] { _chkAppendSuffix, _chkSkipExisting, _chkAutoRename, _chkPreserveMeta, _chkOpenOutput, _chkReleaseMem })
        {
            gc.Dock = DockStyle.Top;
            gc.Height = 28;
            gc.Margin = new Padding(0, 2, 0, 2);
            generalStack.Controls.Add(gc, 0, gRow++);
        }

        var lblPower = new Label
        {
            Text = "İşlem tamamlandıktan sonra güç eylemi:",
            AutoSize = true,
            ForeColor = HalloweenTheme.PumpkinLight,
            BackColor = Color.Transparent,
            Margin = new Padding(0, 8, 0, 2)
        };
        _cmbPowerAction.Items.AddRange(new object[]
        {
            "Hiçbir Şey Yapma",
            "Bilgisayarı Uyut (Uyku Modu)",
            "Bilgisayarı Kapat (60 sn sonra)"
        });
        _cmbPowerAction.SelectedIndex = Math.Clamp(s_postCompletionPowerAction, 0, 2);
        _cmbPowerAction.Dock = DockStyle.Top;
        _cmbPowerAction.Margin = new Padding(0, 0, 0, 8);
        generalStack.Controls.Add(lblPower, 0, gRow++);
        generalStack.Controls.Add(_cmbPowerAction, 0, gRow++);

        // ---------- AUDIO ENGINE INFO HEADER ----------
        var audioStack = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            BackColor = Color.Transparent,
            Padding = new Padding(0, 0, 0, 6)
        };
        audioStack.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        var lblAudioHeader = new HalloweenLabel
        {
            Text = "🎵 Ses Gelişmiş Ayarları",
            Font = HalloweenTheme.GetFontHeaders(14f),
            ForeColor = HalloweenTheme.PurpleViolin,
            AutoSize = true,
            Anchor = AnchorStyles.None
        };
        var lblAudioInfo = new Label
        {
            Text = "AI motoru 48 kHz • 24-bit çalışır.\n96 / 192 kHz seçeneğinde FFmpeg libsoxr (28-bit hassasiyet) enterpolasyonu uygulanır.\nÖrnekleme hızı, bit derinliği ve çıkış formatı sol panelden seçilir.",
            Font = new Font("Segoe UI", 8.5f),
            ForeColor = HalloweenTheme.TextSecondary,
            AutoSize = true,
            MaximumSize = new Size(410, 0),
            Margin = new Padding(0, 6, 0, 6)
        };
        audioStack.Controls.Add(lblAudioHeader, 0, 0);
        audioStack.Controls.Add(lblAudioInfo, 0, 1);

        stack.Visible = _isVideoMode;
        imageStack.Visible = !_isVideoMode && !_isAudioMode;
        audioStack.Visible = _isAudioMode && !_isVideoMode;
        scrollPanel.Controls.Add(generalStack);
        scrollPanel.Controls.Add(audioStack);
        scrollPanel.Controls.Add(imageStack);
        scrollPanel.Controls.Add(stack);
        AttachSmoothWheelRecursively(generalStack, scrollPanel);
        AttachSmoothWheelRecursively(audioStack, scrollPanel);
        AttachSmoothWheelRecursively(stack, scrollPanel);
        AttachSmoothWheelRecursively(imageStack, scrollPanel);

        var advScrollBar = new HalloweenScrollBar { Dock = DockStyle.Right, Width = 8, Visible = false };
        scrollPanel.AttachCustomScrollBar(advScrollBar);
        Controls.Add(scrollPanel);
        Controls.Add(advScrollBar);
        Controls.Add(bottomBar);
    }

    private static bool s_losslessCompression = true;
    private static bool s_tileProcessing = true;
    private static bool s_lossyCompression;
    private static bool s_aiAlphaUpscale = true;
    private static int s_alphaCutoutMode = 1; // 0=Smooth, 1=AutoCutout, 2=ForceCutout
    private static int s_mattingBleedThresholdPercent = 30; // 0-100% outside-in morphological gap bleed threshold
    private static int s_lossyQuality = 90;
    private static bool s_appendUpscaledSuffix = true;
    private static bool s_skipExistingFiles;
    private static bool s_autoRenameOnConflict;
    private static bool s_preserveMetadata = true;
    private static bool s_openOutputOnFinish;
    private static bool s_releaseMemoryAfterFinish = true;
    private static int s_postCompletionPowerAction;

    public static bool LosslessCompression { get => s_losslessCompression; set => s_losslessCompression = value; }
    public static bool TileProcessing { get => s_tileProcessing; set => s_tileProcessing = value; }
    public static bool LossyCompression { get => s_lossyCompression; set => s_lossyCompression = value; }
    public static bool AiAlphaUpscale { get => s_aiAlphaUpscale; set => s_aiAlphaUpscale = value; }
    public static int AlphaCutoutMode { get => s_alphaCutoutMode; set => s_alphaCutoutMode = Math.Clamp(value, 0, 2); }
    public static int MattingBleedThresholdPercent { get => s_mattingBleedThresholdPercent; set => s_mattingBleedThresholdPercent = Math.Clamp(value, 0, 100); }
    public static int LossyQuality { get => s_lossyQuality; set => s_lossyQuality = Math.Clamp(value, 1, 100); }
    public static bool AppendUpscaledSuffix { get => s_appendUpscaledSuffix; set => s_appendUpscaledSuffix = value; }
    public static bool SkipExistingFiles { get => s_skipExistingFiles; set => s_skipExistingFiles = value; }
    public static bool AutoRenameOnConflict { get => s_autoRenameOnConflict; set => s_autoRenameOnConflict = value; }
    public static bool PreserveMetadata { get => s_preserveMetadata; set => s_preserveMetadata = value; }
    public static bool OpenOutputOnFinish => s_openOutputOnFinish;
    public static bool ReleaseMemoryAfterFinish => s_releaseMemoryAfterFinish;
    public static int PostCompletionPowerAction => s_postCompletionPowerAction;

    public static void ApplyPersisted(
        bool lossless,
        bool tile,
        bool lossy,
        bool aiAlpha,
        int quality,
        bool skipExisting = false,
        bool autoRename = false,
        bool preserveMetadata = true,
        bool openOutput = false,
        bool releaseMem = true,
        int powerAction = 0,
        bool appendUpscaledSuffix = true,
        int alphaCutoutMode = 1,
        int mattingBleedThresholdPercent = 30)
    {
        s_losslessCompression = lossless;
        s_tileProcessing = tile;
        s_lossyCompression = lossy;
        s_aiAlphaUpscale = aiAlpha;
        s_lossyQuality = Math.Clamp(quality, 1, 100);
        s_skipExistingFiles = skipExisting;
        s_autoRenameOnConflict = autoRename;
        s_preserveMetadata = preserveMetadata;
        s_openOutputOnFinish = openOutput;
        s_releaseMemoryAfterFinish = releaseMem;
        s_postCompletionPowerAction = Math.Clamp(powerAction, 0, 2);
        s_appendUpscaledSuffix = appendUpscaledSuffix;
        s_alphaCutoutMode = Math.Clamp(alphaCutoutMode, 0, 2);
        s_mattingBleedThresholdPercent = Math.Clamp(mattingBleedThresholdPercent, 0, 100);
    }

    private readonly HalloweenCheckBox _chkLossless = new();
    private readonly HalloweenComboBox _cmbPngMode = new();
    private readonly HalloweenComboBox _cmbImageOutFormat = new();
    private readonly HalloweenComboBox _cmbAlphaCutoutMode = new();
    private readonly HalloweenNumericUpDown _numMattingBleedPercent = new() { Minimum = 0, Maximum = 100, Increment = 5, Value = 30 };
    private readonly HalloweenCheckBox _chkTile = new();
    private readonly HalloweenCheckBox _chkLossy = new();
    private readonly HalloweenCheckBox _chkAiAlpha = new();
    private readonly HalloweenCheckBox _chkAppendSuffix = new();
    private readonly HalloweenCheckBox _chkSkipExisting = new();
    private readonly HalloweenCheckBox _chkAutoRename = new();
    private readonly HalloweenCheckBox _chkPreserveMeta = new();
    private readonly HalloweenCheckBox _chkOpenOutput = new();
    private readonly HalloweenCheckBox _chkReleaseMem = new();
    private readonly HalloweenComboBox _cmbPowerAction = new();
    private readonly HalloweenSlider _sldQuality = new();
    private readonly Label _lblQuality = new();

    private void UpdateQualityLabel() => _lblQuality.Text = Loc.F("adv.img.quality", _sldQuality.Value);

    private static void AttachSmoothWheelRecursively(Control parent, ScrollbarHiddenPanel target)
    {
        foreach (Control c in parent.Controls)
        {
            if (c is not ComboBox)
            {
                c.MouseWheel += (s, e) => target.ScrollBySmooth(e.Delta > 0 ? -44 : 44);
            }
            if (c.HasChildren)
                AttachSmoothWheelRecursively(c, target);
        }
    }

    private static HalloweenLabel CreateSectionTitle(string text)
    {
        return new HalloweenLabel
        {
            Text = text,
            AutoSize = true,
            Font = HalloweenTheme.GetFontHeaders(12f),
            ForeColor = HalloweenTheme.PumpkinLight,
            Margin = new Padding(0, 3, 0, 3)
        };
    }

    private static TableLayoutPanel CreateTwoColumnGrid()
    {
        var grid = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 2,
            BackColor = HalloweenTheme.BgCard,
            Padding = new Padding(8, 6, 8, 6),
            Margin = new Padding(0, 0, 0, 10)
        };
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 55f));
        grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 45f));
        return grid;
    }

    private static void AddGridRow(TableLayoutPanel grid, int rowIdx, string labelText, Control editor)
    {
        grid.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        var lbl = new Label
        {
            Text = labelText,
            AutoSize = true,
            ForeColor = HalloweenTheme.TextSecondary,
            Font = new Font("Segoe UI", 8.5f),
            Anchor = AnchorStyles.Left
        };

        if (editor is NumericUpDown num)
        {
            num.Dock = DockStyle.Fill;
        }
        else if (editor is TextBox txt)
        {
            txt.BackColor = HalloweenTheme.BgPanel;
            txt.ForeColor = HalloweenTheme.TextBright;
            txt.BorderStyle = BorderStyle.FixedSingle;
            txt.Dock = DockStyle.Fill;
            txt.Font = new Font("Segoe UI", 8.5f);
        }

        grid.Controls.Add(lbl, 0, rowIdx);
        grid.Controls.Add(editor, 1, rowIdx);
    }

    private void PopulateCodecs()
    {
        _cmbCodec.Items.Clear();
        foreach (var (displayName, codecName) in VideoProcessor.GetSupportedCodecs())
        {
            _cmbCodec.Items.Add(new CodecOption(displayName, codecName));
        }
        _cmbCodec.DisplayMember = "DisplayName";
        if (_cmbCodec.Items.Count > 0)
            _cmbCodec.SelectedIndex = 0;
    }

    private void ApplySettingsToControls(VideoProcessor.EncoderSettings s)
    {
        string resolvedCodec = VideoProcessor.ResolveEncoderName(s.CodecName);
        for (int i = 0; i < _cmbCodec.Items.Count; i++)
        {
            if (_cmbCodec.Items[i] is CodecOption opt && opt.CodecName == resolvedCodec)
            {
                _cmbCodec.SelectedIndex = i;
                break;
            }
        }

        string targetPreset = s.Preset.ToString();
        int presetIdx = -1;
        for (int i = 0; i < _cmbPreset.Items.Count; i++)
        {
            if (string.Equals(_cmbPreset.Items[i]?.ToString(), targetPreset, StringComparison.OrdinalIgnoreCase))
            {
                presetIdx = i;
                break;
            }
        }
        _cmbPreset.SelectedIndex = presetIdx >= 0 ? presetIdx : 4;

        _cmbPixelFormat.SelectedIndex = s.PixelFormat switch
        {
            "yuv420p10le" => 1,
            "yuv422p" => 2,
            "yuv444p" => 3,
            _ => 0
        };

        _cmbContainer.SelectedIndex = (s.ContainerFormat ?? "mp4").ToLowerInvariant() switch
        {
            "mkv" => 1,
            "webm" => 2,
            _ => 0
        };

        if (string.IsNullOrEmpty(s.Tune))
        {
            _cmbTune.SelectedIndex = 0;
        }
        else
        {
            int tuneIdx = -1;
            for (int i = 0; i < _cmbTune.Items.Count; i++)
            {
                if (string.Equals(_cmbTune.Items[i]?.ToString(), s.Tune, StringComparison.OrdinalIgnoreCase))
                {
                    tuneIdx = i;
                    break;
                }
            }
            _cmbTune.SelectedIndex = tuneIdx >= 0 ? tuneIdx : 0;
        }

        _numCrf.Value = Math.Clamp(s.Crf, 0, 51);
        _numCrfMax.Value = Math.Clamp(s.CrfMax ?? 0, 0, 51);
        _numBitrate.Value = Math.Clamp(s.Bitrate, 0, 200_000_000);
        _numGopSize.Value = Math.Clamp(s.GopSize, 1, 10000);
        _numMaxBFrames.Value = Math.Clamp(s.MaxBFrames ?? 4, 0, 16);
        _numMinQp.Value = Math.Clamp(s.MinQp ?? 0, 0, 51);
        _numMaxQp.Value = Math.Clamp(s.MaxQp ?? 0, 0, 51);
        _numSceneDetection.Value = Math.Clamp(s.SceneDetection ?? 40, 0, 255);
        _numRefFrames.Value = Math.Clamp(s.ReferenceFrames ?? 1, 1, 64);
        _txtProfile.Text = s.Profile ?? "";
        _txtLevel.Text = s.Level ?? "";
    }

    private VideoProcessor.EncoderSettings BuildSettingsFromControls()
    {
        string codec = (_cmbCodec.SelectedItem as CodecOption)?.CodecName ?? "libx264";
        Enum.TryParse<EncoderPreset>(_cmbPreset.SelectedItem?.ToString() ?? "Fast", true, out var preset);

        string pixFmt = _cmbPixelFormat.SelectedIndex switch
        {
            1 => "yuv420p10le",
            2 => "yuv422p",
            3 => "yuv444p",
            _ => "yuv420p"
        };

        string? tune = _cmbTune.SelectedIndex <= 0
            ? null
            : _cmbTune.SelectedItem?.ToString()?.ToLowerInvariant();

        return new VideoProcessor.EncoderSettings
        {
            CodecName = codec,
            Preset = preset,
            PixelFormat = pixFmt,
            Tune = tune,
            Crf = (int)_numCrf.Value,
            CrfMax = _numCrfMax.Value > 0 ? (int)_numCrfMax.Value : null,
            Bitrate = (int)_numBitrate.Value,
            GopSize = (int)_numGopSize.Value,
            MaxBFrames = (int)_numMaxBFrames.Value,
            MinQp = _numMinQp.Value > 0 ? (int)_numMinQp.Value : null,
            MaxQp = _numMaxQp.Value > 0 ? (int)_numMaxQp.Value : null,
            SceneDetection = (int)_numSceneDetection.Value,
            ReferenceFrames = (int)_numRefFrames.Value,
            Profile = string.IsNullOrWhiteSpace(_txtProfile.Text) ? null : _txtProfile.Text.Trim(),
            Level = string.IsNullOrWhiteSpace(_txtLevel.Text) ? null : _txtLevel.Text.Trim(),
            ContainerFormat = _cmbContainer.SelectedIndex switch
            {
                1 => "mkv",
                2 => "webm",
                _ => "mp4"
            }
        };
    }

    private sealed record CodecOption(string DisplayName, string CodecName)
    {
        public override string ToString() => DisplayName;
    }

    /// <summary>
    /// Hides the scrollbar; provides smooth, real-time, lag-free (60 FPS lerp)
    /// mouse wheel scrolling (medium sensitivity).
    /// </summary>
    internal sealed class ScrollbarHiddenPanel : Panel
    {
        private const int SB_HORZ = 0;
        private const int SB_VERT = 1;
        private const int SB_BOTH = 3;
        private const int WM_SIZE = 0x0005;
        private const int WM_CREATE = 0x0001;
        private const int WM_HSCROLL = 0x0114;
        private const int WM_VSCROLL = 0x0115;
        private const int WM_SETTINGCHANGE = 0x001A;

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern bool ShowScrollBar(IntPtr hWnd, int wBar, bool bShow);

        private float _targetScrollY = 0f;
        private float _currentScrollY = 0f;
        private System.Windows.Forms.Timer? _smoothTimer;
        private HalloweenScrollBar? _linkedBar;
        private bool _syncingBar;

        public ScrollbarHiddenPanel()
        {
            DoubleBuffered = true;
        }

        public void AttachCustomScrollBar(HalloweenScrollBar bar)
        {
            _linkedBar = bar;
            bar.ValueChanged += (_, _) =>
            {
                if (_syncingBar) return;
                _targetScrollY = bar.Value;
                _currentScrollY = bar.Value;
                AutoScrollPosition = new Point(0, bar.Value);
            };
            Resize += (_, _) => SyncLinkedBar();
            Layout += (_, _) => SyncLinkedBar();
            SyncLinkedBar();
        }

        private void SyncLinkedBar()
        {
            if (_linkedBar == null) return;
            int docH = DisplayRectangle.Height;
            int viewH = Math.Max(1, ClientRectangle.Height);
            _linkedBar.Visible = docH > viewH + 2;
            if (_linkedBar.Visible)
            {
                _syncingBar = true;
                try
                {
                    _linkedBar.Minimum = 0;
                    _linkedBar.Maximum = docH;
                    _linkedBar.LargeChange = viewH;
                    _linkedBar.Value = Math.Clamp((int)Math.Round(_currentScrollY), 0, Math.Max(0, docH - viewH));
                }
                finally
                {
                    _syncingBar = false;
                }
            }
        }

        public void ScrollBySmooth(int delta)
        {
            int maxScroll = Math.Max(0, DisplayRectangle.Height - ClientRectangle.Height);
            _targetScrollY = Math.Clamp(_targetScrollY + delta, 0, maxScroll);
            StartSmoothTimer();
        }

        private void StartSmoothTimer()
        {
            if (_smoothTimer == null)
            {
                _smoothTimer = new System.Windows.Forms.Timer { Interval = 16 };
                _smoothTimer.Tick += (s, e) =>
                {
                    float diff = _targetScrollY - _currentScrollY;
                    if (Math.Abs(diff) < 0.4f)
                    {
                        _currentScrollY = _targetScrollY;
                        _smoothTimer?.Stop();
                    }
                    else
                    {
                        _currentScrollY += diff * 0.35f;
                    }
                    AutoScrollPosition = new Point(0, (int)Math.Round(_currentScrollY));
                    SyncLinkedBar();
                };
            }
            if (!_smoothTimer.Enabled)
                _smoothTimer.Start();
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            // Medium sensitivity (44px) lag-free smooth scrolling
            int step = 44;
            int delta = e.Delta > 0 ? -step : step;
            ScrollBySmooth(delta);
        }

        protected override void WndProc(ref System.Windows.Forms.Message m)
        {
            if (m.Msg == WM_SIZE || m.Msg == WM_CREATE || m.Msg == WM_SETTINGCHANGE)
            {
                base.WndProc(ref m);
                HideScrollBars();
                return;
            }
            // Swallow scroll messages — bar is hidden but AutoScroll works
            if (m.Msg == WM_HSCROLL || m.Msg == WM_VSCROLL)
            {
                return;
            }
            base.WndProc(ref m);
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            HideScrollBars();
        }

        private void HideScrollBars()
        {
            if (!IsHandleCreated) return;
            ShowScrollBar(Handle, SB_BOTH, false);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                _smoothTimer?.Stop();
                _smoothTimer?.Dispose();
                _smoothTimer = null;
            }
            base.Dispose(disposing);
        }
    }
}
