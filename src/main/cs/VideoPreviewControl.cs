using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.Runtime.InteropServices;
using System.Text;
using FFMediaToolkit.Decoding;
using FFMediaToolkit.Graphics;

namespace LocalAIUpscaler;

/// <summary>
/// Dark Halloween-themed professional video preview player bar with volume control (Mute/Slider),
/// play/pause/stop buttons, and advanced scrubber.
/// Supports both Windows Media (MCI) audio-video engine and Shell/FFMediaToolkit frame extractors.
/// </summary>
public sealed class VideoPreviewTransportBar : Panel
{
    private string? _currentVideoPath;
    private FfmpegD3d11VideoDecoder? _gpuDecoder;
    private MediaFile? _mediaFile;
    private byte[]? _frameBuffer;
    private Bitmap? _currentFrameBitmap;

    public Bitmap? GetCurrentFrameClone()
    {
        try { return _currentFrameBitmap != null ? (Bitmap)_currentFrameBitmap.Clone() : null; }
        catch { return null; }
    }
    private int _videoWidth;
    private int _videoHeight;
    private double _fps = 30.0;
    private TimeSpan _duration = TimeSpan.Zero;
    private TimeSpan _position = TimeSpan.Zero;
    private bool _isPlaying;
    private bool _isDragging;
    private bool _isMuted;
    private float _volume = 0.8f; // 80% default volume
    private float _previousVolume = 0.8f;

    private readonly System.Windows.Forms.Timer _playTimer = new();
    private readonly PlayToggleButton _btnPlay = new();
    private readonly StopButton _btnStop = new();
    private readonly Label _timeLabel = new();
    private readonly VideoScrubberTrack _scrubber = new();
    private readonly VolumeButton _btnVolume = new();
    private readonly VolumeSliderTrack _volumeSlider = new();
    private readonly Label _volumeLabel = new();
    private readonly Label _metaLabel = new();

    private PictureBox? _boundPictureBox;
    private WmpVideoHost? _wmpHost;

    public event EventHandler<Bitmap?>? FrameUpdated;

    public void AttachWmpHost(WmpVideoHost wmpHost)
    {
        _wmpHost = wmpHost;
    }

    public VideoPreviewTransportBar()
    {
        Height = 48;
        BackColor = Color.FromArgb(18, 13, 26);
        Visible = false;
        DoubleBuffered = true;

        _playTimer.Interval = 33;
        _playTimer.Tick += PlayTimer_Tick;

        // Oynat / Duraklat butonu
        _btnPlay.Size = new Size(34, 30);
        _btnPlay.Location = new Point(10, 9);
        _btnPlay.Click += (s, e) => TogglePlayPause();
        Controls.Add(_btnPlay);

        // Durdur butonu
        _btnStop.Size = new Size(30, 30);
        _btnStop.Location = new Point(48, 9);
        _btnStop.Click += (s, e) => StopAndReset();
        Controls.Add(_btnStop);

        // Duration label (00:00 / 00:00)
        _timeLabel.Font = new Font("Segoe UI", 8.25f, FontStyle.Bold);
        _timeLabel.ForeColor = HalloweenTheme.PumpkinLight;
        _timeLabel.BackColor = BackColor;
        _timeLabel.TextAlign = ContentAlignment.MiddleLeft;
        _timeLabel.Text = "00:00 / 00:00";
        _timeLabel.Size = new Size(95, 30);
        _timeLabel.Location = new Point(84, 9);
        Controls.Add(_timeLabel);

        // Timeline (Scrubber)
        _scrubber.Location = new Point(184, 12);
        _scrubber.Height = 24;
        _scrubber.ScrubStarted += (s, e) => { _isDragging = true; };
        _scrubber.ScrubChanged += (s, ratio) => SeekToRatio(ratio);
        _scrubber.ScrubEnded += (s, ratio) =>
        {
            _isDragging = false;
            SeekToRatio(ratio);
        };
        Controls.Add(_scrubber);

        // Ses Aç/Kapat Butonu
        _btnVolume.Size = new Size(30, 30);
        _btnVolume.Location = new Point(450, 9);
        _btnVolume.Click += (s, e) => ToggleMute();
        Controls.Add(_btnVolume);

        // Volume Slider
        _volumeSlider.Size = new Size(70, 24);
        _volumeSlider.Location = new Point(484, 12);
        _volumeSlider.Value = _volume;
        _volumeSlider.ValueChanged += (s, val) => SetVolume(val);
        Controls.Add(_volumeSlider);

        // Volume Percentage Label (80%)
        _volumeLabel.Font = new Font("Segoe UI", 8f, FontStyle.Bold);
        _volumeLabel.ForeColor = HalloweenTheme.TextSecondary;
        _volumeLabel.BackColor = BackColor;
        _volumeLabel.TextAlign = ContentAlignment.MiddleLeft;
        _volumeLabel.Text = "80%";
        _volumeLabel.Size = new Size(38, 30);
        _volumeLabel.Location = new Point(558, 9);
        Controls.Add(_volumeLabel);

        // Metadata (Resolution & FPS)
        _metaLabel.Font = new Font("Segoe UI", 8f, FontStyle.Regular);
        _metaLabel.ForeColor = HalloweenTheme.TextDim;
        _metaLabel.BackColor = BackColor;
        _metaLabel.TextAlign = ContentAlignment.MiddleRight;
        _metaLabel.Size = new Size(180, 30);
        _metaLabel.Anchor = AnchorStyles.Top | AnchorStyles.Right;
        Controls.Add(_metaLabel);

        UpdateChildLayout();
    }

    protected override void OnSizeChanged(EventArgs e)
    {
        base.OnSizeChanged(e);
        UpdateChildLayout();
    }

    private void UpdateChildLayout()
    {
        int rightMargin = 12;
        _metaLabel.Location = new Point(Math.Max(300, Width - _metaLabel.Width - rightMargin), 9);

        // Place right-to-left: Meta -> VolumeLabel -> VolumeSlider -> VolumeBtn
        int rightClusterEnd = _metaLabel.Left - 8;
        _volumeLabel.Location = new Point(rightClusterEnd - _volumeLabel.Width, 9);
        _volumeSlider.Location = new Point(_volumeLabel.Left - _volumeSlider.Width - 4, 12);
        _btnVolume.Location = new Point(_volumeSlider.Left - _btnVolume.Width - 4, 9);

        // Scrubber fills all remaining space in between
        int scrubLeft = _timeLabel.Right + 8;
        int scrubW = Math.Max(60, _btnVolume.Left - scrubLeft - 10);
        _scrubber.Bounds = new Rectangle(scrubLeft, 12, scrubW, 24);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        var g = e.Graphics;
        using var pen = new Pen(HalloweenTheme.BorderDark, 1.2f);
        g.DrawLine(pen, 0, 0, Width, 0);
    }

    public bool LoadVideo(string filePath, VideoProcessor.VideoInfo? info, PictureBox? targetPictureBox = null)
    {
        UnloadVideo();
        _currentVideoPath = filePath;
        _boundPictureBox = targetPictureBox;

        try
        {
            // 1. Determine file info first
            if (info != null)
            {
                _videoWidth = info.Width;
                _videoHeight = info.Height;
                _fps = info.FrameRate > 1 ? info.FrameRate : 30.0;
                _duration = info.Duration;
            }
            else
            {
                _videoWidth = 1920;
                _videoHeight = 1080;
                _fps = 30.0;
                _duration = TimeSpan.Zero;
            }

            // 2. Primary: D3D11VA GPU Video Decode (8-bit + 10-bit HEVC/AV1/H.264 compatible)
            VideoProcessor.EnsureFFmpegLoaded();
            Bitmap? poster = null;
            bool gpuReady = false;
            try
            {
                _gpuDecoder = new FfmpegD3d11VideoDecoder(filePath);
                if (_gpuDecoder.Width > 0) _videoWidth = _gpuDecoder.Width;
                if (_gpuDecoder.Height > 0) _videoHeight = _gpuDecoder.Height;
                if (_gpuDecoder.FrameRate > 1) _fps = _gpuDecoder.FrameRate;
                if (_duration <= TimeSpan.Zero && _gpuDecoder.Duration > TimeSpan.Zero) _duration = _gpuDecoder.Duration;
                if (_gpuDecoder.TryReadNextFrame(out var firstFrame) && firstFrame != null)
                {
                    poster = firstFrame;
                    gpuReady = true;
                    if (_wmpHost != null) _wmpHost.Visible = false;
                }
            }
            catch
            {
                _gpuDecoder?.Dispose();
                _gpuDecoder = null;
                gpuReady = false;
            }

            // 3. Try WMP OCX fallback engine if GPU decoder cannot open
            bool wmpReady = false;
            if (!gpuReady && _wmpHost != null)
            {
                try
                {
                    dynamic? player = _wmpHost.Player;
                    if (player != null)
                    {
                        player.uiMode = "none";
                        player.stretchToFit = true;
                        player.settings.autoStart = false;
                        player.settings.volume = (int)(_volume * 100);
                        player.settings.mute = _isMuted;
                        player.URL = filePath;
                        _wmpHost.Visible = true;
                        _wmpHost.BringToFront();
                        if (_boundPictureBox != null) _boundPictureBox.Visible = false;
                        wmpReady = true;
                    }
                }
                catch
                {
                    wmpReady = false;
                }
            }

            // 4. MCI + FFMediaToolkit fallback if WMP and GPU are not ready
            if (!gpuReady && !wmpReady)
            {
                InitMciPlayer(filePath);
                if (_duration <= TimeSpan.Zero)
                {
                    long lenMs = QueryMciLengthMs();
                    if (lenMs > 0)
                        _duration = TimeSpan.FromMilliseconds(lenMs);
                }

                try
                {
                    _mediaFile = MediaFile.Open(filePath, new MediaOptions { VideoPixelFormat = ImagePixelFormat.Bgra32 });
                    var video = _mediaFile.Video;
                    if (video != null)
                    {
                        if (_videoWidth <= 0) _videoWidth = video.Info.FrameSize.Width;
                        if (_videoHeight <= 0) _videoHeight = video.Info.FrameSize.Height;
                        if (video.Info.AvgFrameRate > 1) _fps = video.Info.AvgFrameRate;
                        if (_duration <= TimeSpan.Zero) _duration = video.Info.Duration;
                        _frameBuffer = new byte[_videoWidth * _videoHeight * 4];
                        if (video.TryGetNextFrame(_frameBuffer))
                            poster = ConvertBufferToBitmap(_frameBuffer, _videoWidth, _videoHeight);
                    }
                }
                catch
                {
                    _mediaFile?.Dispose();
                    _mediaFile = null;
                }
            }

            if (poster == null)
                poster = ShellThumbnailExtractor.GetThumbnail(filePath, 1280, 720);
            if (poster == null)
                poster = GenerateFallbackVideoPoster(filePath, info);

            _currentFrameBitmap?.Dispose();
            _currentFrameBitmap = poster;
            FrameUpdated?.Invoke(this, poster);
            if (!wmpReady && _boundPictureBox != null)
            {
                _boundPictureBox.Image = poster;
                _boundPictureBox.Visible = true;
            }

            // 5. Update metadata
            _metaLabel.Text = info != null
                ? $"{info.Width}×{info.Height} • {info.FrameRate:F1} FPS"
                : (_videoWidth > 0 ? $"{_videoWidth}×{_videoHeight} • {_fps:F1} FPS" : Loc.T("video.ready"));

            UpdateTimeUi();
            ApplyVolumeToMci();
            Visible = true;
            _playTimer.Start();
            return true;
        }
        catch
        {
            UnloadVideo();
            return false;
        }
    }

    public void UnloadVideo()
    {
        _isPlaying = false;
        _playTimer.Stop();
        _btnPlay.IsPlaying = false;

        if (_wmpHost != null)
        {
            try
            {
                dynamic? player = _wmpHost.Player;
                if (player != null)
                {
                    player.controls.stop();
                    player.close();
                }
            }
            catch { }
            _wmpHost.Visible = false;
        }

        CloseMciPlayer();

        _gpuDecoder?.Dispose();
        _gpuDecoder = null;
        _mediaFile?.Dispose();
        _mediaFile = null;
        _frameBuffer = null;

        _currentFrameBitmap?.Dispose();
        _currentFrameBitmap = null;

        _currentVideoPath = null;
        _duration = TimeSpan.Zero;
        _position = TimeSpan.Zero;
        _scrubber.Ratio = 0f;
        _timeLabel.Text = "00:00 / 00:00";
        Visible = false;
    }

    public void PausePlayback()
    {
        if (_isPlaying)
            TogglePlayPause();
    }

    private void TogglePlayPause()
    {
        if (string.IsNullOrEmpty(_currentVideoPath)) return;

        _isPlaying = !_isPlaying;
        _btnPlay.IsPlaying = _isPlaying;

        if (_gpuDecoder == null && _wmpHost?.Player is { } wmpPlayerObj)
        {
            try
            {
                dynamic player = wmpPlayerObj;
                if (_isPlaying)
                {
                    player.controls.play();
                }
                else
                {
                    player.controls.pause();
                }
                return;
            }
            catch { }
        }

        if (_isPlaying)
        {
            if (_duration > TimeSpan.Zero && _position >= _duration - TimeSpan.FromMilliseconds(200))
            {
                SeekToRatio(0);
            }

            PlayMci();
            _playTimer.Start();
        }
        else
        {
            PauseMci();
            _playTimer.Stop();
        }
    }

    private void StopAndReset()
    {
        if (string.IsNullOrEmpty(_currentVideoPath)) return;

        _isPlaying = false;
        _btnPlay.IsPlaying = false;

        if (_wmpHost?.Player != null)
        {
            try
            {
                dynamic player = _wmpHost.Player;
                player.controls.stop();
                player.controls.currentPosition = 0;
            }
            catch { }
        }

        StopMci();
        SeekToRatio(0f);
    }

    private void ToggleMute()
    {
        _isMuted = !_isMuted;
        _btnVolume.IsMuted = _isMuted;

        if (_isMuted)
        {
            _previousVolume = _volume;
            _volume = 0f;
        }
        else
        {
            _volume = _previousVolume > 0.05f ? _previousVolume : 0.8f;
        }

        _volumeSlider.Value = _volume;
        _volumeLabel.Text = _isMuted ? Loc.T("video.mute") : $"{(int)(_volume * 100)}%";

        if (_wmpHost?.Player != null)
        {
            try
            {
                dynamic player = _wmpHost.Player;
                player.settings.mute = _isMuted;
                player.settings.volume = (int)(_volume * 100);
            }
            catch { }
        }

        ApplyVolumeToMci();
    }

    private void SetVolume(float val)
    {
        _volume = Math.Clamp(val, 0f, 1f);
        _isMuted = _volume < 0.01f;
        _btnVolume.IsMuted = _isMuted;
        _volumeLabel.Text = _isMuted ? Loc.T("video.mute") : $"{(int)(_volume * 100)}%";

        if (_wmpHost?.Player != null)
        {
            try
            {
                dynamic player = _wmpHost.Player;
                player.settings.mute = _isMuted;
                player.settings.volume = (int)(_volume * 100);
            }
            catch { }
        }

        ApplyVolumeToMci();
    }

    private void SeekToRatio(float ratio)
    {
        if (string.IsNullOrEmpty(_currentVideoPath)) return;

        ratio = Math.Clamp(ratio, 0f, 1f);

        if (_wmpHost?.Player != null)
        {
            try
            {
                dynamic player = _wmpHost.Player;
                double dur = (double)(player.currentMedia?.duration ?? _duration.TotalSeconds);
                if (dur > 0)
                {
                    double targetSec = dur * ratio;
                    player.controls.currentPosition = targetSec;
                    _position = TimeSpan.FromSeconds(targetSec);
                    _duration = TimeSpan.FromSeconds(dur);
                    UpdateTimeUi();
                    return;
                }
            }
            catch { }
        }

        if (_duration > TimeSpan.Zero)
        {
            var target = TimeSpan.FromSeconds(_duration.TotalSeconds * ratio);
            _position = target;
            if (_gpuDecoder != null)
            {
                if (_gpuDecoder.TrySeekTo(target, out var bmp) && bmp != null)
                {
                    var old = _currentFrameBitmap;
                    _currentFrameBitmap = bmp;
                    if (_boundPictureBox != null)
                    {
                        _boundPictureBox.Image = bmp;
                        _boundPictureBox.Visible = true;
                    }
                    FrameUpdated?.Invoke(this, bmp);
                    old?.Dispose();
                }
            }
            else if (_mediaFile?.Video != null && _frameBuffer != null && _videoWidth > 0 && _videoHeight > 0)
            {
                try
                {
                    if (_mediaFile.Video.TryGetFrame(target, _frameBuffer))
                    {
                        var bmp = ConvertBufferToBitmap(_frameBuffer, _videoWidth, _videoHeight);
                        var old = _currentFrameBitmap;
                        _currentFrameBitmap = bmp;
                        if (_boundPictureBox != null)
                        {
                            _boundPictureBox.Image = bmp;
                            _boundPictureBox.Visible = true;
                        }
                        FrameUpdated?.Invoke(this, bmp);
                        old?.Dispose();
                    }
                }
                catch { }
            }
            else
            {
                SeekMci((long)target.TotalMilliseconds);
            }
            UpdateTimeUi();
        }
    }

    private void PlayTimer_Tick(object? sender, EventArgs e)
    {
        if (string.IsNullOrEmpty(_currentVideoPath) || _isDragging) return;

        if (_gpuDecoder == null && _wmpHost?.Player is { } wmpPlayerObj)
        {
            try
            {
                dynamic player = wmpPlayerObj;
                double curPos = (double)player.controls.currentPosition;
                double totalDur = (double)(player.currentMedia?.duration ?? 0);
                if (totalDur > 0)
                {
                    _duration = TimeSpan.FromSeconds(totalDur);
                }
                if (curPos >= 0)
                {
                    _position = TimeSpan.FromSeconds(curPos);
                    UpdateTimeUi();
                }

                // playState: 3 = Playing, 2 = Paused, 1 = Stopped, 8 = MediaEnded
                int state = (int)player.playState;
                if (state == 3 && !_isPlaying)
                {
                    _isPlaying = true;
                    _btnPlay.IsPlaying = true;
                }
                else if ((state == 1 || state == 2 || state == 8) && _isPlaying)
                {
                    _isPlaying = false;
                    _btnPlay.IsPlaying = false;
                    if (state == 8)
                    {
                        _scrubber.Ratio = 0f;
                        _position = TimeSpan.Zero;
                        UpdateTimeUi();
                    }
                }
                return;
            }
            catch { }
        }

        if (_isPlaying && _gpuDecoder != null)
        {
            double stepMs = Math.Max(16.0, 1000.0 / Math.Max(1.0, _fps));
            _position += TimeSpan.FromMilliseconds(stepMs);
            if (_duration > TimeSpan.Zero && _position >= _duration)
            {
                StopAndReset();
                return;
            }

            if (_gpuDecoder.TryReadNextFrame(out var bmp) && bmp != null)
            {
                var old = _currentFrameBitmap;
                _currentFrameBitmap = bmp;
                if (_boundPictureBox != null)
                {
                    _boundPictureBox.Image = bmp;
                    _boundPictureBox.Visible = true;
                }
                FrameUpdated?.Invoke(this, bmp);
                old?.Dispose();
            }
            UpdateTimeUi();
            return;
        }

        if (_isPlaying && _mediaFile?.Video != null && _frameBuffer != null && _videoWidth > 0 && _videoHeight > 0)
        {
            try
            {
                double stepMs = Math.Max(16.0, _playTimer.Interval);
                _position += TimeSpan.FromMilliseconds(stepMs);

                if (_duration > TimeSpan.Zero && _position >= _duration)
                {
                    StopAndReset();
                    return;
                }

                if (_mediaFile.Video.TryGetFrame(_position, _frameBuffer))
                {
                    var bmp = ConvertBufferToBitmap(_frameBuffer, _videoWidth, _videoHeight);
                    var old = _currentFrameBitmap;
                    _currentFrameBitmap = bmp;
                    if (_boundPictureBox != null)
                    {
                        _boundPictureBox.Image = bmp;
                        _boundPictureBox.Visible = true;
                    }
                    FrameUpdated?.Invoke(this, bmp);
                    old?.Dispose();
                }

                UpdateTimeUi();
                return;
            }
            catch { }
        }

        long currentMs = QueryMciPositionMs();
        if (currentMs >= 0)
        {
            _position = TimeSpan.FromMilliseconds(currentMs);
            UpdateTimeUi();

            if (_duration > TimeSpan.Zero && _position >= _duration - TimeSpan.FromMilliseconds(100))
            {
                StopAndReset();
            }
        }
    }

    private void UpdateTimeUi()
    {
        string cur = $"{(int)_position.TotalMinutes:D2}:{_position.Seconds:D2}";
        string tot = $"{(int)_duration.TotalMinutes:D2}:{_duration.Seconds:D2}";
        _timeLabel.Text = $"{cur} / {tot}";

        if (!_isDragging && _duration.TotalSeconds > 0)
        {
            _scrubber.Ratio = (float)Math.Clamp(_position.TotalSeconds / _duration.TotalSeconds, 0.0, 1.0);
        }
    }

    private static unsafe Bitmap ConvertBufferToBitmap(byte[] buffer, int width, int height)
    {
        var bmp = new Bitmap(width, height, PixelFormat.Format32bppArgb);
        var data = bmp.LockBits(new Rectangle(0, 0, width, height), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        try
        {
            int rowBytes = width * 4;
            fixed (byte* srcBase = buffer)
            {
                byte* dstBase = (byte*)data.Scan0;
                for (int y = 0; y < height; y++)
                {
                    Buffer.MemoryCopy(srcBase + (long)y * rowBytes, dstBase + (long)y * data.Stride, data.Stride, rowBytes);
                }
            }
        }
        finally
        {
            bmp.UnlockBits(data);
        }
        return bmp;
    }

    private static Bitmap GenerateFallbackVideoPoster(string filePath, VideoProcessor.VideoInfo? info)
    {
        int w = 1280;
        int h = 720;
        var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(bmp);
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

        using var bgBrush = new SolidBrush(Color.FromArgb(16, 12, 24));
        g.FillRectangle(bgBrush, 0, 0, w, h);

        // Centered stylish video and pumpkin icon
        using var cardBrush = new SolidBrush(Color.FromArgb(28, 20, 42));
        var cardRect = new Rectangle(w / 2 - 260, h / 2 - 160, 520, 320);
        using var cardPath = HalloweenTheme.CreateRoundedRectanglePath(cardRect, 18);
        g.FillPath(cardBrush, cardPath);
        using var pen = new Pen(HalloweenTheme.WitchPurple, 2f);
        g.DrawPath(pen, cardPath);

        using var fontTitle = new Font("Segoe UI", 18f, FontStyle.Bold);
        using var fontSub = new Font("Segoe UI", 12f, FontStyle.Regular);
        using var brushOrange = new SolidBrush(HalloweenTheme.Pumpkin);
        using var brushText = new SolidBrush(HalloweenTheme.TextPrimary);
        using var brushDim = new SolidBrush(HalloweenTheme.TextSecondary);

        string title = "🎬 " + Path.GetFileName(filePath);
        string sub = info != null
            ? $"{info.Width}×{info.Height} • {info.FrameRate:F1} FPS • {info.DurationString}\nCodec: {info.Codec}"
            : Loc.T("video.sub_ready");

        var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(title, fontTitle, brushOrange, new RectangleF(cardRect.Left + 20, cardRect.Top + 50, cardRect.Width - 40, 50), sf);
        g.DrawString(sub, fontSub, brushDim, new RectangleF(cardRect.Left + 20, cardRect.Top + 120, cardRect.Width - 40, 70), sf);

        // Player icon
        int cx = w / 2;
        int cy = cardRect.Top + 240;
        using var playBrush = new SolidBrush(HalloweenTheme.Pumpkin);
        var tri = new PointF[] { new(cx - 15, cy - 20), new(cx + 20, cy), new(cx - 15, cy + 20) };
        g.FillPolygon(playBrush, tri);

        return bmp;
    }

    #region MCI Native Player Integration

    private const string MciAlias = "LocalAI_VideoPreview";

    [DllImport("winmm.dll", EntryPoint = "mciSendStringW", CharSet = CharSet.Unicode)]
    private static extern int mciSendString(string command, StringBuilder? returnString, int returnLength, IntPtr hwndCallback);

    private void InitMciPlayer(string filePath)
    {
        CloseMciPlayer();
        mciSendString($"open \"{filePath}\" type mpegvideo alias {MciAlias}", null, 0, IntPtr.Zero);
        mciSendString($"set {MciAlias} time format ms", null, 0, IntPtr.Zero);
    }

    private void PlayMci()
    {
        mciSendString($"play {MciAlias}", null, 0, IntPtr.Zero);
    }

    private void PauseMci()
    {
        mciSendString($"pause {MciAlias}", null, 0, IntPtr.Zero);
    }

    private void StopMci()
    {
        mciSendString($"stop {MciAlias}", null, 0, IntPtr.Zero);
        mciSendString($"seek {MciAlias} to start", null, 0, IntPtr.Zero);
    }

    private void SeekMci(long ms)
    {
        mciSendString($"seek {MciAlias} to {ms}", null, 0, IntPtr.Zero);
        if (_isPlaying)
        {
            mciSendString($"play {MciAlias}", null, 0, IntPtr.Zero);
        }
    }

    private void ApplyVolumeToMci()
    {
        int mciVol = _isMuted ? 0 : (int)(_volume * 1000f);
        mciSendString($"setaudio {MciAlias} volume to {mciVol}", null, 0, IntPtr.Zero);
    }

    private long QueryMciLengthMs()
    {
        var sb = new StringBuilder(128);
        int res = mciSendString($"status {MciAlias} length", sb, 128, IntPtr.Zero);
        if (res == 0 && long.TryParse(sb.ToString(), out long len))
            return len;
        return -1;
    }

    private long QueryMciPositionMs()
    {
        var sb = new StringBuilder(128);
        int res = mciSendString($"status {MciAlias} position", sb, 128, IntPtr.Zero);
        if (res == 0 && long.TryParse(sb.ToString(), out long pos))
            return pos;
        return -1;
    }

    private void CloseMciPlayer()
    {
        mciSendString($"close {MciAlias}", null, 0, IntPtr.Zero);
    }

    #endregion

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            UnloadVideo();
            _playTimer.Dispose();
        }
        base.Dispose(disposing);
    }

    #region Custom Halloween Controls

    /// <summary>
    /// Oynat (▶) / Duraklat (❚❚) Butonu
    /// </summary>
    private sealed class PlayToggleButton : Control
    {
        private bool _isPlaying;
        private bool _isHover;

        public bool IsPlaying
        {
            get => _isPlaying;
            set { _isPlaying = value; Invalidate(); }
        }

        public PlayToggleButton()
        {
            DoubleBuffered = true;
            Cursor = Cursors.Hand;
            BackColor = Color.FromArgb(18, 13, 26);
        }

        protected override void OnMouseEnter(EventArgs e) { _isHover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _isHover = false; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(BackColor);

            var r = new Rectangle(1, 1, Width - 3, Height - 3);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 7);
            using var bg = new SolidBrush(_isHover ? HalloweenTheme.Pumpkin : Color.FromArgb(36, 26, 52));
            g.FillPath(bg, path);
            using var pen = new Pen(_isHover ? Color.FromArgb(255, 235, 170) : HalloweenTheme.WitchPurple, 1.2f);
            g.DrawPath(pen, path);

            Color iconCol = _isHover ? HalloweenTheme.BgDeep : HalloweenTheme.PumpkinLight;
            using var iconBr = new SolidBrush(iconCol);
            int cx = Width / 2;
            int cy = Height / 2;

            if (_isPlaying)
            {
                g.FillRectangle(iconBr, cx - 5, cy - 6, 3.5f, 12);
                g.FillRectangle(iconBr, cx + 1.5f, cy - 6, 3.5f, 12);
            }
            else
            {
                var pts = new PointF[]
                {
                    new(cx - 4, cy - 6),
                    new(cx + 6, cy),
                    new(cx - 4, cy + 6)
                };
                g.FillPolygon(iconBr, pts);
            }
        }
    }

    /// <summary>
    /// Durdur (⏹️) Butonu
    /// </summary>
    private sealed class StopButton : Control
    {
        private bool _isHover;

        public StopButton()
        {
            DoubleBuffered = true;
            Cursor = Cursors.Hand;
            BackColor = Color.FromArgb(18, 13, 26);
        }

        protected override void OnMouseEnter(EventArgs e) { _isHover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _isHover = false; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(BackColor);

            var r = new Rectangle(1, 1, Width - 3, Height - 3);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 7);
            using var bg = new SolidBrush(_isHover ? HalloweenTheme.PumpkinDark : Color.FromArgb(32, 22, 46));
            g.FillPath(bg, path);
            using var pen = new Pen(_isHover ? HalloweenTheme.Pumpkin : HalloweenTheme.WitchPurpleDark, 1.2f);
            g.DrawPath(pen, path);

            Color iconCol = _isHover ? Color.White : HalloweenTheme.PumpkinLight;
            using var iconBr = new SolidBrush(iconCol);
            int cx = Width / 2;
            int cy = Height / 2;
            g.FillRectangle(iconBr, cx - 5, cy - 5, 10, 10);
        }
    }

    /// <summary>
    /// Timeline (Scrubber Track)
    /// </summary>
    private sealed class VideoScrubberTrack : Control
    {
        private float _ratio;
        private bool _dragging;

        public event EventHandler? ScrubStarted;
        public event EventHandler<float>? ScrubChanged;
        public event EventHandler<float>? ScrubEnded;

        public float Ratio
        {
            get => _ratio;
            set { _ratio = Math.Clamp(value, 0f, 1f); Invalidate(); }
        }

        public VideoScrubberTrack()
        {
            DoubleBuffered = true;
            Cursor = Cursors.Hand;
            BackColor = Color.FromArgb(18, 13, 26);
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            if (e.Button == MouseButtons.Left)
            {
                _dragging = true;
                ScrubStarted?.Invoke(this, EventArgs.Empty);
                UpdateFromX(e.X, false);
            }
            base.OnMouseDown(e);
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            if (_dragging)
                UpdateFromX(e.X, false);
            base.OnMouseMove(e);
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            if (_dragging)
            {
                _dragging = false;
                UpdateFromX(e.X, true);
            }
            base.OnMouseUp(e);
        }

        private void UpdateFromX(int x, bool ended)
        {
            int pad = 8;
            float w = Math.Max(1, Width - pad * 2);
            _ratio = Math.Clamp((x - pad) / w, 0f, 1f);
            Invalidate();
            if (ended)
                ScrubEnded?.Invoke(this, _ratio);
            else
                ScrubChanged?.Invoke(this, _ratio);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(BackColor);

            int pad = 8;
            int trackH = 6;
            int ty = (Height - trackH) / 2;
            int tw = Math.Max(10, Width - pad * 2);

            var trackRect = new Rectangle(pad, ty, tw, trackH);
            using var trackPath = HalloweenTheme.CreateRoundedRectanglePath(trackRect, 3);
            using var trackBr = new SolidBrush(HalloweenTheme.BgDeep);
            g.FillPath(trackBr, trackPath);

            int fillW = (int)Math.Round(tw * _ratio);
            if (fillW > 2)
            {
                var fillRect = new Rectangle(pad, ty, fillW, trackH);
                using var fillPath = HalloweenTheme.CreateRoundedRectanglePath(fillRect, 3);
                using var grad = new LinearGradientBrush(fillRect, HalloweenTheme.WitchPurple, HalloweenTheme.Pumpkin, LinearGradientMode.Horizontal);
                g.FillPath(grad, fillPath);
            }

            int kx = pad + fillW;
            int kr = 6;
            using var knobBr = new SolidBrush(HalloweenTheme.PumpkinLight);
            g.FillEllipse(knobBr, kx - kr, Height / 2 - kr, kr * 2, kr * 2);
            using var knobPen = new Pen(HalloweenTheme.BgDeep, 1.5f);
            g.DrawEllipse(knobPen, kx - kr, Height / 2 - kr, kr * 2, kr * 2);
        }
    }

    /// <summary>
    /// Mute/Unmute Button (🔊 / 🔇)
    /// </summary>
    private sealed class VolumeButton : Control
    {
        private bool _isMuted;
        private bool _isHover;

        public bool IsMuted
        {
            get => _isMuted;
            set { _isMuted = value; Invalidate(); }
        }

        public VolumeButton()
        {
            DoubleBuffered = true;
            Cursor = Cursors.Hand;
            BackColor = Color.FromArgb(18, 13, 26);
        }

        protected override void OnMouseEnter(EventArgs e) { _isHover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _isHover = false; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(BackColor);

            var r = new Rectangle(1, 1, Width - 3, Height - 3);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 6);
            using var bg = new SolidBrush(_isHover ? Color.FromArgb(48, 34, 68) : Color.FromArgb(28, 20, 40));
            g.FillPath(bg, path);
            using var pen = new Pen(_isHover ? HalloweenTheme.Pumpkin : HalloweenTheme.WitchPurpleDark, 1f);
            g.DrawPath(pen, path);

            int cx = Width / 2;
            int cy = Height / 2;
            Color iconCol = _isMuted ? Color.FromArgb(230, 80, 80) : (_isHover ? HalloweenTheme.Pumpkin : HalloweenTheme.PumpkinLight);
            using var iconBr = new SolidBrush(iconCol);
            using var iconPen = new Pen(iconCol, 1.6f);

            // Speaker body
            var cone = new Point[]
            {
                new(cx - 7, cy - 3),
                new(cx - 3, cy - 3),
                new(cx + 2, cy - 7),
                new(cx + 2, cy + 7),
                new(cx - 3, cy + 3),
                new(cx - 7, cy + 3)
            };
            g.FillPolygon(iconBr, cone);

            if (_isMuted)
            {
                // Mute cross
                g.DrawLine(iconPen, cx + 5, cy - 4, cx + 10, cy + 4);
                g.DrawLine(iconPen, cx + 10, cy - 4, cx + 5, cy + 4);
            }
            else
            {
                // Sound waves
                g.DrawArc(iconPen, cx + 1, cy - 4, 6, 8, -60, 120);
                g.DrawArc(iconPen, cx + 2, cy - 7, 9, 14, -60, 120);
            }
        }
    }

    /// <summary>
    /// Volume Slider Track
    /// </summary>
    private sealed class VolumeSliderTrack : Control
    {
        private float _value = 0.8f;
        private bool _dragging;

        public event EventHandler<float>? ValueChanged;

        public float Value
        {
            get => _value;
            set { _value = Math.Clamp(value, 0f, 1f); Invalidate(); }
        }

        public VolumeSliderTrack()
        {
            DoubleBuffered = true;
            Cursor = Cursors.Hand;
            BackColor = Color.FromArgb(18, 13, 26);
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            if (e.Button == MouseButtons.Left)
            {
                _dragging = true;
                UpdateFromX(e.X);
            }
            base.OnMouseDown(e);
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            if (_dragging) UpdateFromX(e.X);
            base.OnMouseMove(e);
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            if (_dragging)
            {
                _dragging = false;
                UpdateFromX(e.X);
            }
            base.OnMouseUp(e);
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            float delta = e.Delta > 0 ? 0.05f : -0.05f;
            _value = Math.Clamp(_value + delta, 0f, 1f);
            Invalidate();
            ValueChanged?.Invoke(this, _value);
            base.OnMouseWheel(e);
        }

        private void UpdateFromX(int x)
        {
            int pad = 4;
            float w = Math.Max(1, Width - pad * 2);
            _value = Math.Clamp((x - pad) / w, 0f, 1f);
            Invalidate();
            ValueChanged?.Invoke(this, _value);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(BackColor);

            int pad = 4;
            int trackH = 5;
            int ty = (Height - trackH) / 2;
            int tw = Math.Max(10, Width - pad * 2);

            var trackRect = new Rectangle(pad, ty, tw, trackH);
            using var trackPath = HalloweenTheme.CreateRoundedRectanglePath(trackRect, 2);
            using var trackBr = new SolidBrush(Color.FromArgb(28, 20, 38));
            g.FillPath(trackBr, trackPath);

            int fillW = (int)Math.Round(tw * _value);
            if (fillW > 1)
            {
                var fillRect = new Rectangle(pad, ty, fillW, trackH);
                using var fillPath = HalloweenTheme.CreateRoundedRectanglePath(fillRect, 2);
                using var grad = new LinearGradientBrush(fillRect, HalloweenTheme.WitchPurple, HalloweenTheme.Pumpkin, LinearGradientMode.Horizontal);
                g.FillPath(grad, fillPath);
            }

            int kx = pad + fillW;
            int kr = 5;
            using var knobBr = new SolidBrush(HalloweenTheme.PumpkinLight);
            g.FillEllipse(knobBr, kx - kr, Height / 2 - kr, kr * 2, kr * 2);
            using var knobPen = new Pen(HalloweenTheme.BgDeep, 1.2f);
            g.DrawEllipse(knobPen, kx - kr, Height / 2 - kr, kr * 2, kr * 2);
        }
    }

    /// <summary>
    /// High-resolution video poster extraction via Windows Shell API
    /// </summary>
    private static class ShellThumbnailExtractor
    {
        [ComImport]
        [Guid("bcc18b79-ba16-442f-80c4-8a59c30c463b")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellItemImageFactory
        {
            [PreserveSig]
            int GetImage(
                [In, MarshalAs(UnmanagedType.Struct)] SIZE size,
                [In] int flags,
                [Out] out IntPtr phbm);
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct SIZE
        {
            public int cx;
            public int cy;
            public SIZE(int cx, int cy) { this.cx = cx; this.cy = cy; }
        }

        [DllImport("shell32.dll", CharSet = CharSet.Unicode, PreserveSig = true)]
        private static extern int SHCreateItemFromParsingName(
            [In, MarshalAs(UnmanagedType.LPWStr)] string pszPath,
            [In] IntPtr pbc,
            [In, MarshalAs(UnmanagedType.LPStruct)] Guid riid,
            [Out, MarshalAs(UnmanagedType.Interface)] out IShellItemImageFactory ppv);

        [DllImport("gdi32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool DeleteObject(IntPtr hObject);

        private static readonly Guid IShellItemImageFactoryGuid = new("bcc18b79-ba16-442f-80c4-8a59c30c463b");

        public static Bitmap? GetThumbnail(string filePath, int width, int height)
        {
            try
            {
                int hr = SHCreateItemFromParsingName(filePath, IntPtr.Zero, IShellItemImageFactoryGuid, out var factory);
                if (hr != 0 || factory == null) return null;

                // 0x01: SIIGBF_BIGGERSIZEOK
                hr = factory.GetImage(new SIZE(width, height), 0x01, out var hBitmap);
                if (hr != 0 || hBitmap == IntPtr.Zero) return null;

                try
                {
                    using var temp = Image.FromHbitmap(hBitmap);
                    return new Bitmap(temp);
                }
                finally
                {
                    DeleteObject(hBitmap);
                }
            }
            catch
            {
                return null;
            }
        }
    }

    #endregion

    /// <summary>
    /// Windows Media Player ActiveX (OCX) Host.
    /// Plays modern video formats (MP4, MKV, AVI, MOV) with zero lag,
    /// GPU acceleration, and audio in the preview panel.
    /// </summary>
    public sealed class WmpVideoHost : AxHost
    {
        public WmpVideoHost() : base("6BF52A52-394A-11d3-B153-00C04F79FAA6")
        {
            Dock = DockStyle.Fill;
            Visible = false;
        }

        public dynamic? Player
        {
            get
            {
                try
                {
                    return GetOcx();
                }
                catch
                {
                    return null;
                }
            }
        }
    }
}
