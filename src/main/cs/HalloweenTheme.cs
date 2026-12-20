using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

namespace LocalAIUpscaler;

public enum HalloweenButtonVariant
{
    Orange, // Pumpkin orange for general buttons (button_general_orange.png)
    Purple  // Rarest variant — ONLY for the Launch button (button_general_purple.png)
}

/// <summary>
/// Halloween color palette, button PNG textures, and Upscayl-style custom WinForms controls.
/// Static code gradient button drawing is completely removed; real PNG images are rendered directly.
/// </summary>
public static class HalloweenTheme
{
    public const float ContourThickness = 3.5f;

    private static Bitmap? _orangeButtonBitmap;
    private static Bitmap? _purpleButtonBitmap;
    private static readonly object _textureLock = new();

    // === EMBEDDED FONTS ===
    // Separate PrivateFontCollection and pinned memory buffer for each font
    private static PrivateFontCollection? _fontLogo;
    private static PrivateFontCollection? _fontHeaders;
    private static PrivateFontCollection? _fontButtons;
    private static PrivateFontCollection? _fontEmoji;
    private static readonly List<IntPtr> _pinnedFontBuffers = new();
    private static readonly object _fontLock = new();

    [DllImport("gdi32.dll")]
    private static extern IntPtr AddFontMemResourceEx(IntPtr pbFont, uint cbFont, IntPtr pdv, [In] ref uint pcFonts);

    static PrivateFontCollection? LoadSingleFont(string ttfFilename)
    {
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            foreach (var resName in asm.GetManifestResourceNames())
            {
                if (resName.EndsWith(ttfFilename, StringComparison.OrdinalIgnoreCase))
                {
                    using var stream = asm.GetManifestResourceStream(resName);
                    if (stream != null)
                    {
                        using var ms = new MemoryStream();
                        stream.CopyTo(ms);
                        var data = ms.ToArray();

                        // GDI+ requires PrivateFontCollection memory block to remain unmoved throughout app lifetime
                        IntPtr ptr = Marshal.AllocCoTaskMem(data.Length);
                        Marshal.Copy(data, 0, ptr, data.Length);
                        _pinnedFontBuffers.Add(ptr);

                        uint cFonts = 0;
                        AddFontMemResourceEx(ptr, (uint)data.Length, IntPtr.Zero, ref cFonts);

                        var pfc = new PrivateFontCollection();
                        pfc.AddMemoryFont(ptr, data.Length);
                        if (pfc.Families.Length > 0)
                            return pfc;
                    }
                    break;
                }
            }
        }
        catch { }
        return null;
    }

    /// <summary>
    /// Creates League Spartan Black font (for logo title — embedded league_spartan_black.ttf).
    /// </summary>
    public static Font GetFontLogo(float emSize)
    {
        lock (_fontLock)
        {
            if (_fontLogo == null)
                _fontLogo = LoadSingleFont("league_spartan_black.ttf");
        }
        if (_fontLogo?.Families.Length > 0)
            return new Font(_fontLogo.Families[0], emSize, FontStyle.Regular, GraphicsUnit.Point);
        return new Font("Arial Black", emSize, FontStyle.Bold, GraphicsUnit.Point);
    }

    /// <summary>
    /// Creates League Spartan SemiBold font (for orange option headers — embedded league_spartan_semi_bold.ttf).
    /// </summary>
    public static Font GetFontHeaders(float emSize)
    {
        lock (_fontLock)
        {
            if (_fontHeaders == null)
                _fontHeaders = LoadSingleFont("league_spartan_semi_bold.ttf");
        }
        if (_fontHeaders?.Families.Length > 0)
            return new Font(_fontHeaders.Families[0], emSize, FontStyle.Regular, GraphicsUnit.Point);
        return new Font("Segoe UI", emSize, FontStyle.Bold, GraphicsUnit.Point);
    }

    /// <summary>
    /// Creates Noto Emoji Bold font (for emoji characters — embedded noto_emoji_bold.ttf).
    /// </summary>
    public static Font GetFontEmoji(float emSize)
    {
        lock (_fontLock)
        {
            if (_fontEmoji == null)
                _fontEmoji = LoadSingleFont("noto_emoji_bold.ttf");
        }
        if (_fontEmoji?.Families.Length > 0)
            return new Font(_fontEmoji.Families[0], emSize, FontStyle.Regular, GraphicsUnit.Point);
        return new Font("Segoe UI Emoji", emSize, FontStyle.Regular, GraphicsUnit.Point);
    }

    /// <summary>
    /// Creates League Spartan Bold font (for button labels — embedded league_spartan_bold.ttf).
    /// </summary>
    public static Font GetFontButtons(float emSize)
    {
        lock (_fontLock)
        {
            if (_fontButtons == null)
                _fontButtons = LoadSingleFont("league_spartan_bold.ttf");
        }
        if (_fontButtons?.Families.Length > 0)
            return new Font(_fontButtons.Families[0], emSize, FontStyle.Regular, GraphicsUnit.Point);
        return new Font("Segoe UI", emSize, FontStyle.Bold, GraphicsUnit.Point);
    }

    // === EMOJI + TEXT COMPOSITE RENDERING ENGINE WITH SEPARATE FONTS ===
    public readonly record struct TextRun(string Text, bool IsEmoji);

    private static bool IsEmojiRune(Rune rune)
    {
        int v = rune.Value;
        return v >= 0x1F000
            || (v >= 0x2600 && v <= 0x27BF)
            || (v >= 0x2300 && v <= 0x23FF)
            || (v >= 0x2B00 && v <= 0x2BFF);
    }

    /// <summary>
    /// Splits text into consecutive Emoji segments (drawn with noto_emoji_bold.ttf) and
    /// Normal Text segments (drawn with league_spartan_bold / semi_bold).
    /// </summary>
    public static List<TextRun> SplitTextRuns(string text)
    {
        var runs = new List<TextRun>();
        if (string.IsNullOrEmpty(text))
            return runs;

        var sb = new StringBuilder();
        bool? currentIsEmoji = null;

        foreach (var rune in text.EnumerateRunes())
        {
            // Variation selectors (U+FE0F) and ZWJ (U+200D) are skipped so they don't draw standalone boxes
            if (rune.Value is 0xFE0F or 0xFE0E or 0x200D)
                continue;

            bool isEmoji = IsEmojiRune(rune);
            if (currentIsEmoji == null)
            {
                currentIsEmoji = isEmoji;
                sb.Append(rune.ToString());
            }
            else if (currentIsEmoji.Value == isEmoji)
            {
                sb.Append(rune.ToString());
            }
            else
            {
                runs.Add(new TextRun(sb.ToString(), currentIsEmoji.Value));
                sb.Clear();
                currentIsEmoji = isEmoji;
                sb.Append(rune.ToString());
            }
        }

        if (sb.Length > 0 && currentIsEmoji != null)
            runs.Add(new TextRun(sb.ToString(), currentIsEmoji.Value));

        return runs;
    }

    private static float MeasureSpaceWidth(Graphics g, Font textFont, StringFormat fmt)
    {
        float w = g.MeasureString("H H", textFont, PointF.Empty, fmt).Width
                - g.MeasureString("HH", textFont, PointF.Empty, fmt).Width;
        return w > 1f ? w : textFont.SizeInPoints * 0.35f;
    }

    public static SizeF MeasureMixedText(Graphics g, string text, Font textFont)
    {
        if (string.IsNullOrEmpty(text))
            return new SizeF(0, textFont.GetHeight(g));

        var runs = SplitTextRuns(text);
        using var emojiFont = GetFontEmoji(textFont.SizeInPoints);
        using var fmt = new StringFormat(StringFormat.GenericTypographic);
        fmt.FormatFlags |= StringFormatFlags.MeasureTrailingSpaces;

        float spaceW = MeasureSpaceWidth(g, textFont, fmt);
        float totalW = 0f;
        float maxH = textFont.GetHeight(g);

        foreach (var run in runs)
        {
            int leadSpaces = 0;
            while (leadSpaces < run.Text.Length && run.Text[leadSpaces] == ' ')
                leadSpaces++;

            int trailSpaces = 0;
            while (trailSpaces < (run.Text.Length - leadSpaces) && run.Text[run.Text.Length - 1 - trailSpaces] == ' ')
                trailSpaces++;

            string trimmed = run.Text.Trim(' ');
            Font f = run.IsEmoji ? emojiFont : textFont;
            float coreW = trimmed.Length > 0 ? g.MeasureString(trimmed, f, PointF.Empty, fmt).Width : 0f;
            float runH = f.GetHeight(g);
            if (runH > maxH) maxH = runH;

            if (trimmed.Length == 0)
                totalW += run.Text.Length * spaceW;
            else
                totalW += leadSpaces * spaceW + coreW + trailSpaces * spaceW;
        }

        return new SizeF(totalW, maxH);
    }

    /// <summary>
    /// Measures and aligns emojis with embedded noto_emoji_bold.ttf and normal text with the given textFont (league_spartan_bold / semi_bold)
    /// side-by-side on a single line.
    /// </summary>
    public static void DrawMixedText(
        Graphics g,
        string text,
        Font textFont,
        Color color,
        RectangleF rect,
        StringAlignment horizontalAlign = StringAlignment.Center,
        StringAlignment verticalAlign = StringAlignment.Center)
    {
        if (string.IsNullOrEmpty(text))
            return;

        var oldHint = g.TextRenderingHint;
        var oldClip = g.Clip;
        g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
        g.SetClip(rect, CombineMode.Intersect);

        var runs = SplitTextRuns(text);
        using var emojiFont = GetFontEmoji(textFont.SizeInPoints);
        using var brush = new SolidBrush(color);
        using var fmt = new StringFormat(StringFormat.GenericTypographic);

        float spaceW = MeasureSpaceWidth(g, textFont, fmt);
        var measured = new List<(string Trimmed, bool IsEmoji, float LeadW, float CoreW, float TrailW, float Height)>(runs.Count);
        float totalW = 0f;
        float maxLineH = textFont.GetHeight(g);

        foreach (var run in runs)
        {
            int leadSpaces = 0;
            while (leadSpaces < run.Text.Length && run.Text[leadSpaces] == ' ')
                leadSpaces++;

            int trailSpaces = 0;
            while (trailSpaces < (run.Text.Length - leadSpaces) && run.Text[run.Text.Length - 1 - trailSpaces] == ' ')
                trailSpaces++;

            string trimmed = run.Text.Trim(' ');
            Font f = run.IsEmoji ? emojiFont : textFont;
            float coreW = trimmed.Length > 0 ? g.MeasureString(trimmed, f, PointF.Empty, fmt).Width : 0f;
            float runH = f.GetHeight(g);
            if (runH > maxLineH) maxLineH = runH;

            float leadW = trimmed.Length == 0 ? run.Text.Length * spaceW : leadSpaces * spaceW;
            float trailW = trimmed.Length == 0 ? 0f : trailSpaces * spaceW;

            measured.Add((trimmed, run.IsEmoji, leadW, coreW, trailW, runH));
            totalW += leadW + coreW + trailW;
        }

        float curX = horizontalAlign switch
        {
            StringAlignment.Center => totalW > rect.Width ? rect.X : rect.X + (rect.Width - totalW) / 2f,
            StringAlignment.Far => rect.Right - totalW,
            _ => rect.X
        };

        foreach (var item in measured)
        {
            curX += item.LeadW;
            if (item.Trimmed.Length > 0)
            {
                Font f = item.IsEmoji ? emojiFont : textFont;
                float drawY = verticalAlign switch
                {
                    StringAlignment.Center => rect.Y + (rect.Height - item.Height) / 2f,
                    StringAlignment.Far => rect.Bottom - maxLineH + (maxLineH - item.Height) / 2f,
                    _ => rect.Y + (maxLineH - item.Height) / 2f
                };
                g.DrawString(item.Trimmed, f, brush, new PointF(curX, drawY), fmt);
            }
            curX += item.CoreW + item.TrailW;
        }

        g.Clip = oldClip;
        oldClip.Dispose();
        g.TextRenderingHint = oldHint;
    }

    public static Bitmap? LoadButtonImage(HalloweenButtonVariant variant)
    {
        lock (_textureLock)
        {
            if (variant == HalloweenButtonVariant.Purple)
            {
                if (_purpleButtonBitmap != null)
                    return _purpleButtonBitmap;
                _purpleButtonBitmap = LoadAssetBitmap("button_general_purple.png");
                return _purpleButtonBitmap;
            }
            else
            {
                if (_orangeButtonBitmap != null)
                    return _orangeButtonBitmap;
                _orangeButtonBitmap = LoadAssetBitmap("button_general_orange.png") ?? LoadAssetBitmap("button_general.png");
                return _orangeButtonBitmap;
            }
        }
    }

    private static Bitmap? LoadAssetBitmap(string filename)
    {
        // Read directly from EmbeddedResource inside the DLL
        try
        {
            var asm = Assembly.GetExecutingAssembly();
            foreach (var resName in asm.GetManifestResourceNames())
            {
                if (resName.EndsWith(filename, StringComparison.OrdinalIgnoreCase))
                {
                    using var s = asm.GetManifestResourceStream(resName);
                    if (s != null)
                        return new Bitmap(s);
                }
            }
        }
        catch { }

        return null;
    }

    // === HALLOWEEN COLOR PALETTE (Background and panel contrast increased by 25%) ===
    public static readonly Color BgDeep = Color.FromArgb(10, 9, 13);          // 25% deeper obsidian/purple tone
    public static readonly Color BgPanel = Color.FromArgb(15, 13, 20);        // %25 daha koyu panel tonu
    public static readonly Color BgCard = Color.FromArgb(24, 20, 34);         // Card background (distinct contrast)
    public static readonly Color BgCardHover = Color.FromArgb(38, 30, 52);    // Hover background

    public static readonly Color BorderDark = Color.FromArgb(58, 44, 78);
    public static readonly Color BorderGlow = Color.FromArgb(180, 80, 255);

    // Pumpkin Orange (Upscayl / Halloween primary accent)
    public static readonly Color Pumpkin = Color.FromArgb(255, 132, 0);
    public static readonly Color PumpkinLight = Color.FromArgb(255, 168, 52);
    public static readonly Color PumpkinDark = Color.FromArgb(204, 98, 0);
    // Muted orange tones — for disabled switches, passive states
    public static readonly Color PumpkinDim = Color.FromArgb(100, 60, 15);
    public static readonly Color PumpkinDimBorder = Color.FromArgb(130, 70, 20);

    // Witch Purple (Rare variant)
    public static readonly Color WitchPurple = Color.FromArgb(138, 43, 226);
    public static readonly Color WitchPurpleLight = Color.FromArgb(188, 108, 255);
    public static readonly Color WitchPurpleDark = Color.FromArgb(88, 20, 156);
    public static readonly Color PurpleViolin = Color.FromArgb(0x80, 0x00, 0xFF); // #8000FF Neon Electric Violet
    public static readonly Color ElectricPurple = Color.FromArgb(0x80, 0x00, 0xFF); // #8000FF

    // Status colors
    public static readonly Color ZombieGreen = Color.FromArgb(46, 204, 113);
    public static readonly Color ZombieGreenLight = Color.FromArgb(88, 230, 145);
    public static readonly Color BloodRed = Color.FromArgb(220, 45, 55);
    public static readonly Color BloodRedLight = Color.FromArgb(255, 80, 90);

    // Text colors
    public static readonly Color TextPrimary = Color.FromArgb(242, 238, 248);
    public static readonly Color TextSecondary = Color.FromArgb(182, 174, 198);
    public static readonly Color TextDim = Color.FromArgb(124, 116, 142);
    public static readonly Color TextBright = Color.FromArgb(255, 255, 255);
    public static readonly Color ObjectGo = Color.FromArgb(0, 255, 255);

    public static GraphicsPath CreateRoundedRectanglePath(Rectangle rect, int radius)
    {
        var path = new GraphicsPath();
        int d = Math.Max(2, radius * 2);
        path.AddArc(rect.X, rect.Y, d, d, 180, 90);
        path.AddLine(rect.X + radius, rect.Y, rect.X + rect.Width - radius, rect.Y);
        path.AddArc(rect.X + rect.Width - d, rect.Y, d, d, 270, 90);
        path.AddLine(rect.X + rect.Width, rect.Y + radius, rect.X + rect.Width, rect.Y + rect.Height - radius);
        path.AddArc(rect.X + rect.Width - d, rect.Y + rect.Height - d, d, d, 0, 90);
        path.AddLine(rect.X + rect.Width - radius, rect.Y + rect.Height, rect.X + radius, rect.Y + rect.Height);
        path.AddArc(rect.X, rect.Y + rect.Height - d, d, d, 90, 90);
        path.AddLine(rect.X, rect.Y + rect.Height - radius, rect.X, rect.Y + radius);
        path.CloseFigure();
        return path;
    }

    /// <summary>
    /// Applies anti-aliasing (AntiAlias), crisp font rendering, and high-quality resampling/anisotropic filtering (HighQualityBicubic)
    /// across all drawing surfaces from a single place.
    /// </summary>
    public static void ConfigureHighQualityGraphics(Graphics g, bool highQualitySampling = false)
    {
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.CompositingQuality = CompositingQuality.HighQuality;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        if (highQualitySampling)
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
    }

    private static Icon? _cachedIcon;

    /// <summary>
    /// Loads and caches the embedded application ICO resource.
    /// </summary>
    public static Icon? LoadEmbeddedIcon()
    {
        if (_cachedIcon != null) return _cachedIcon;
        try
        {
            var assembly = Assembly.GetExecutingAssembly();
            using var stream = assembly.GetManifestResourceStream("LocalAIUpscaler.localaiupscaler.ico");
            if (stream != null)
            {
                _cachedIcon = new Icon(stream);
                return _cachedIcon;
            }
        }
        catch { }

        return null;
    }

    /// <summary>
    /// Extracts the sharpest source layer (preferring 256×256) from a multi-size ICO
    /// and scales it to the requested size with HighQualityBicubic.
    /// </summary>
    public static Bitmap ExtractIconSize(Icon icon, int size)
    {
        Bitmap? sourceBmp = null;
        try
        {
            var assembly = Assembly.GetExecutingAssembly();
            using var stream = assembly.GetManifestResourceStream("LocalAIUpscaler.localaiupscaler.ico");
            if (stream != null && stream.Length >= 22)
            {
                using var ms = new MemoryStream();
                stream.CopyTo(ms);
                var data = ms.ToArray();

                int count = (data[4] | (data[5] << 8));
                if (count > 0 && count <= 100)
                {
                    int bestIndex = -1;
                    int bestWidth = -1;

                    for (int i = 0; i < count; i++)
                    {
                        int offset = 6 + i * 16;
                        if (offset + 16 > data.Length)
                            break;

                        int w = data[offset] == 0 ? 256 : data[offset];
                        int h = data[offset + 1] == 0 ? 256 : data[offset + 1];
                        int dim = Math.Max(w, h);
                        if (dim == 256)
                        {
                            bestIndex = i;
                            bestWidth = 256;
                            break;
                        }
                        if (dim > bestWidth)
                        {
                            bestWidth = dim;
                            bestIndex = i;
                        }
                    }

                    if (bestIndex >= 0)
                    {
                        int imageOffset = 6 + bestIndex * 16 + 12;
                        int imgOffset = data[imageOffset] | (data[imageOffset + 1] << 8) | (data[imageOffset + 2] << 16) | (data[imageOffset + 3] << 24);
                        int imgSize = data[imageOffset - 4] | (data[imageOffset - 3] << 8) | (data[imageOffset - 2] << 16) | (data[imageOffset - 1] << 24);

                        if (imgOffset >= 0 && imgSize > 0 && imgOffset + imgSize <= data.Length)
                        {
                            using var imgStream = new MemoryStream(data, imgOffset, imgSize);
                            using var image = Image.FromStream(imgStream);
                            sourceBmp = new Bitmap(image);
                        }
                    }
                }
            }
        }
        catch { }

        sourceBmp ??= icon.ToBitmap();

        if (size <= 0 || (sourceBmp.Width == size && sourceBmp.Height == size))
            return sourceBmp;

        var scaled = new Bitmap(size, size, System.Drawing.Imaging.PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(scaled))
        {
            g.Clear(Color.Transparent);
            g.CompositingMode = CompositingMode.SourceOver;
            g.CompositingQuality = CompositingQuality.HighQuality;
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.PixelOffsetMode = PixelOffsetMode.HighQuality;
            using var ia = new System.Drawing.Imaging.ImageAttributes();
            ia.SetWrapMode(WrapMode.TileFlipXY);
            g.DrawImage(sourceBmp, new Rectangle(0, 0, size, size), 0, 0, sourceBmp.Width, sourceBmp.Height, GraphicsUnit.Pixel, ia);
        }
        sourceBmp.Dispose();
        return scaled;
    }

    /// <summary>
    /// Generates a high-quality vector fallback logo if the embedded ICO cannot be loaded.
    /// </summary>
    public static Bitmap CreateFallbackIcon()
    {
        var bmp = new Bitmap(48, 48);
        using var g = Graphics.FromImage(bmp);
        ConfigureHighQualityGraphics(g, highQualitySampling: true);
        using var brush = new SolidBrush(Pumpkin);
        g.FillEllipse(brush, 4, 4, 40, 40);
        using var font = new Font("Arial Black", 18f, FontStyle.Bold);
        using var txtBrush = new SolidBrush(BgDeep);
        using var format = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString("AI", font, txtBrush, new Rectangle(0, 0, 48, 48), format);
        return bmp;
    }
}

/// <summary>
/// High-quality Halloween button that draws button_general_orange.png and button_general_purple.png directly on screen,
/// without static code gradients.
/// </summary>
public sealed class HalloweenButton : Control
{
    private bool _isPressed;
    private bool _isHoverTarget; // Is mouse hovering?
    private float _hoverAlpha; // 0.0 (normal) -> 1.0 (full hover) - fade transition
    private System.Windows.Forms.Timer? _hoverTimer;
    private const int HoverAnimationMs = 100; // 0.1 seconds
    private const int HoverTimerInterval = 16; // ~60fps

    public HalloweenButtonVariant Variant
    {
        get => _variant;
        set
        {
            if (_variant != value)
            {
                _variant = value;
                Invalidate();
            }
        }
    }
    HalloweenButtonVariant _variant = HalloweenButtonVariant.Orange;

    public HalloweenButton()
    {
        Cursor = Cursors.Hand;
        DoubleBuffered = true;
        // League Spartan Bold: for button labels (emojis are drawn in OnPaint via composite drawing)
        Font = HalloweenTheme.GetFontButtons(16.5f);
        ForeColor = Color.White;
        Size = new Size(200, 85);
        SetStyle(ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.AllPaintingInWmPaint | ControlStyles.ResizeRedraw | ControlStyles.SupportsTransparentBackColor, true);
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHoverTarget = true;
        StartHoverTimer();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHoverTarget = false;
        _isPressed = false;
        StartHoverTimer();
        base.OnMouseLeave(e);
    }

    private void StartHoverTimer()
    {
        if (_hoverTimer == null)
        {
            _hoverTimer = new System.Windows.Forms.Timer();
            _hoverTimer.Interval = HoverTimerInterval;
            _hoverTimer.Tick += HoverTimer_Tick;
        }
        _hoverTimer.Start();
    }

    private void HoverTimer_Tick(object? sender, EventArgs e)
    {
        // Fade toward target alpha value
        float targetAlpha = _isHoverTarget && !_isPressed && Enabled ? 1.0f : 0.0f;
        float currentAlpha = _hoverAlpha;

        // For full transition in 350ms: step by (1/350)*16 ≈ 0.046 every 16ms
        float step = (float)HoverTimerInterval / HoverAnimationMs;
        if (Math.Abs(targetAlpha - currentAlpha) > 0.005f)
        {
            _hoverAlpha = currentAlpha + (targetAlpha - currentAlpha) * step;
            // Snap to target if very close
            if (Math.Abs(targetAlpha - _hoverAlpha) < 0.01f)
                _hoverAlpha = targetAlpha;
            Invalidate();
        }
        else
        {
            _hoverAlpha = targetAlpha;
            Invalidate();
            _hoverTimer?.Stop();
        }
    }

    protected override void OnHandleDestroyed(EventArgs e)
    {
        _hoverTimer?.Stop();
        _hoverTimer?.Dispose();
        _hoverTimer = null;
        base.OnHandleDestroyed(e);
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left && Enabled)
        {
            _isPressed = true;
            Invalidate();
        }
        base.OnMouseDown(e);
    }

    protected override void OnMouseUp(MouseEventArgs e)
    {
        _isPressed = false;
        Invalidate();
        base.OnMouseUp(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

        var rect = ClientRectangle;
        if (rect.Width <= 0 || rect.Height <= 0) return;

        // Clear background with parent's background color — so no box is visible
        Color clearColor = Parent?.BackColor ?? HalloweenTheme.BgPanel;
        if (clearColor == Color.Transparent && Parent != null)
        {
            Control? p = Parent;
            while (p != null && p.BackColor == Color.Transparent)
                p = p.Parent;
            clearColor = p?.BackColor ?? HalloweenTheme.BgPanel;
        }
        g.Clear(clearColor);

        // Get the real PNG button image (Orange or Purple)
        var btnBmp = HalloweenTheme.LoadButtonImage(Variant);

        if (btnBmp != null)
        {
            if (!Enabled)
            {
                // When disabled: Grayscale + darken directly with standard luminance weights (Rec.709)
                // (Drawn in a single pass with no colored layer underneath; no purple or orange bleed)
                using var attrs = new ImageAttributes();
                float[][] matrix =
                {
                    new float[] {0.2126f * 0.45f, 0.2126f * 0.45f, 0.2126f * 0.45f, 0, 0},
                    new float[] {0.7152f * 0.45f, 0.7152f * 0.45f, 0.7152f * 0.45f, 0, 0},
                    new float[] {0.0722f * 0.45f, 0.0722f * 0.45f, 0.0722f * 0.45f, 0, 0},
                    new float[] {0,               0,               0,               0.65f, 0},
                    new float[] {0.04f,           0.04f,           0.04f,           0, 1}
                };
                attrs.SetColorMatrix(new ColorMatrix(matrix), ColorMatrixFlag.Default, ColorAdjustType.Bitmap);
                g.DrawImage(btnBmp, rect, 0, 0, btnBmp.Width, btnBmp.Height, GraphicsUnit.Pixel, attrs);
            }
            else
            {
                // Normal active button rendering
                g.DrawImage(btnBmp, rect);

                // Hover effect: fade +50% brightness + overlay according to _hoverAlpha (0.0 -> 1.0)
                // Orange button: #ff0000 (red) overlay, Purple button: #0000ff (blue) overlay
                // Applied only on active buttons when not pressed
                if (_hoverAlpha > 0.001f && !_isPressed)
                {
                    // ColorMatrix: RGB scale 1.0 -> 1.5, overlay color varies by variant
                    float scale = 1.0f + 0.5f * _hoverAlpha;
                    float offset = 0.05f * _hoverAlpha;
                    float overlay = 0.35f * _hoverAlpha;
                    float redO = Variant == HalloweenButtonVariant.Purple ? 0f : overlay; // Orange: red overlay
                    float blueO = Variant == HalloweenButtonVariant.Purple ? overlay : 0f; // Purple: blue overlay
                    using var attrs = new ImageAttributes();
                    float[][] matrix =
                    {
                        new float[] {scale,  0,     0,     0, 0},
                        new float[] {0,     scale,  0,     0, 0},
                        new float[] {0,     0,     scale,  0, 0},
                        new float[] {0,     0,     0,     1, 0},
                        new float[] {offset + redO, offset, offset + blueO, 0, 1}
                    };
                    attrs.SetColorMatrix(new ColorMatrix(matrix), ColorMatrixFlag.Default, ColorAdjustType.Bitmap);
                    g.DrawImage(btnBmp, rect, 0, 0, btnBmp.Width, btnBmp.Height,
                        GraphicsUnit.Pixel, attrs);
                }
                // Pressed effect: instant darken (no animation)
                else if (_isPressed)
                {
                    using var attrs = new ImageAttributes();
                    float[][] matrix =
                    {
                        new float[] {0.7f,  0,  0,  0, 0},
                        new float[] {0,  0.7f,  0,  0, 0},
                        new float[] {0,  0,  0.7f,  0, 0},
                        new float[] {0,  0,  0,  1, 0},
                        new float[] {0,  0,  0,  0, 1}
                    };
                    attrs.SetColorMatrix(new ColorMatrix(matrix), ColorMatrixFlag.Default, ColorAdjustType.Bitmap);
                    g.DrawImage(btnBmp, rect, 0, 0, btnBmp.Width, btnBmp.Height,
                        GraphicsUnit.Pixel, attrs);
                }
            }
        }
        else
        {
            // Emergency fallback only if image is missing
            Color fallbackColor = Variant == HalloweenButtonVariant.Purple ? HalloweenTheme.WitchPurple : HalloweenTheme.Pumpkin;
            using var brush = new SolidBrush(fallbackColor);
            g.FillRectangle(brush, rect);
        }

        // Text — Emojis drawn with noto_emoji_bold.ttf, normal characters with league_spartan_bold.ttf side-by-side
        int textOffsetY = _isPressed ? 1 : 0;

        // Shadow
        var shadowRect = new RectangleF(rect.X + 1, rect.Y + 2 + textOffsetY, rect.Width, rect.Height);
        HalloweenTheme.DrawMixedText(g, Text, Font, Color.FromArgb(190, 12, 8, 18), shadowRect);

        // Metin (Aktifken parlak beyaz, devre dışıyken soluk)
        Color textColor = Enabled ? Color.White : Color.FromArgb(170, 165, 180);
        var textRect = new RectangleF(rect.X, rect.Y + textOffsetY, rect.Width, rect.Height);
        HalloweenTheme.DrawMixedText(g, Text, Font, textColor, textRect);
    }
}

/// <summary>
/// Gömülü TTF fontlarını (League Spartan SemiBold / Bold / Black) ve Noto Emoji Bold'u
/// aynı satırda GDI+ ile yan yana birleştirerek çizen özel etiket kontrolü.
/// </summary>
public sealed class HalloweenLabel : Label
{
    public int CornerRadius { get; set; } = 0;

    public HalloweenLabel()
    {
        UseCompatibleTextRendering = true;
        DoubleBuffered = true;
        SetStyle(
            ControlStyles.UserPaint |
            ControlStyles.AllPaintingInWmPaint |
            ControlStyles.OptimizedDoubleBuffer |
            ControlStyles.ResizeRedraw |
            ControlStyles.SupportsTransparentBackColor,
            true);
    }

    public override Size GetPreferredSize(Size proposedSize)
    {
        if (string.IsNullOrEmpty(Text))
            return new Size(0, Font.Height);

        using var bmp = new Bitmap(1, 1);
        using var g = Graphics.FromImage(bmp);
        var sz = HalloweenTheme.MeasureMixedText(g, Text, Font);
        return new Size(
            (int)Math.Ceiling(sz.Width) + Padding.Horizontal + 6,
            (int)Math.Ceiling(sz.Height) + Padding.Vertical + 4);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;

        Color clearColor = BackColor != Color.Transparent
            ? BackColor
            : (Parent?.BackColor ?? HalloweenTheme.BgCard);
        if (clearColor == Color.Transparent && Parent != null)
        {
            Control? p = Parent;
            while (p != null && p.BackColor == Color.Transparent)
                p = p.Parent;
            clearColor = p?.BackColor ?? HalloweenTheme.BgCard;
        }
        g.Clear(clearColor);

        if (CornerRadius > 0 && BackColor != Color.Transparent)
        {
            var r = new Rectangle(0, 0, Width - 1, Height - 1);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, CornerRadius);
            using var bgBrush = new SolidBrush(BackColor);
            g.FillPath(bgBrush, path);
        }

        var (hAlign, vAlign) = TextAlign switch
        {
            ContentAlignment.TopLeft => (StringAlignment.Near, StringAlignment.Near),
            ContentAlignment.TopCenter => (StringAlignment.Center, StringAlignment.Near),
            ContentAlignment.TopRight => (StringAlignment.Far, StringAlignment.Near),
            ContentAlignment.MiddleLeft => (StringAlignment.Near, StringAlignment.Center),
            ContentAlignment.MiddleCenter => (StringAlignment.Center, StringAlignment.Center),
            ContentAlignment.MiddleRight => (StringAlignment.Far, StringAlignment.Center),
            ContentAlignment.BottomLeft => (StringAlignment.Near, StringAlignment.Far),
            ContentAlignment.BottomCenter => (StringAlignment.Center, StringAlignment.Far),
            ContentAlignment.BottomRight => (StringAlignment.Far, StringAlignment.Far),
            _ => (StringAlignment.Near, StringAlignment.Center)
        };

        var rect = new RectangleF(
            Padding.Left,
            Padding.Top,
            Math.Max(1, Width - Padding.Horizontal),
            Math.Max(1, Height - Padding.Vertical));

        HalloweenTheme.DrawMixedText(g, Text, Font, ForeColor, rect, hAlign, vAlign);
    }
}

/// <summary>
/// Upscayl referans görselindeki hap şeklinde (pill-shaped) Batch Process anahtarı.
/// </summary>
public sealed class HalloweenToggleSwitch : Control
{
    private bool _isChecked;
    private bool _isHover;

    public event EventHandler? CheckedChanged;

    public bool IsChecked
    {
        get => _isChecked;
        set
        {
            if (_isChecked == value) return;
            _isChecked = value;
            Invalidate();
            CheckedChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    public HalloweenToggleSwitch()
    {
        Size = new Size(46, 24);
        Cursor = Cursors.Hand;
        DoubleBuffered = true;
        BackColor = HalloweenTheme.BgPanel;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left && Enabled)
        {
            IsChecked = !IsChecked;
        }
        base.OnMouseDown(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        // Arka planı temizle — AllPaintingInWmPaint nedeniyle WinForms otomatik temizlemez
        g.Clear(HalloweenTheme.BgPanel);

        var trackRect = new Rectangle(1, 1, Width - 3, Height - 3);
        using var trackPath = HalloweenTheme.CreateRoundedRectanglePath(trackRect, (Height - 3) / 2);

        // Track rengi: Aktif = ObjectGo (cyan), Deaktif = soluk turuncu
        Color trackFill = _isChecked
            ? HalloweenTheme.ObjectGo
            : HalloweenTheme.PumpkinDim;

        using var trackBrush = new SolidBrush(trackFill);
        g.FillPath(trackBrush, trackPath);

        Color borderColor = _isHover
            ? HalloweenTheme.PumpkinLight
            : _isChecked ? HalloweenTheme.ObjectGo : HalloweenTheme.PumpkinDimBorder;

        using var borderPen = new Pen(borderColor, 1.2f);
        g.DrawPath(borderPen, trackPath);

        int thumbDiameter = Height - 8;
        int thumbX = _isChecked ? Width - thumbDiameter - 5 : 4;
        int thumbY = 4;

        // Thumb (yuvarlak) rengi: Aktif = TextDim (gri), Deaktif = soluk gri-turuncu
        using var thumbBrush = new SolidBrush(_isChecked ? HalloweenTheme.TextDim : HalloweenTheme.TextDim);
        g.FillEllipse(thumbBrush, thumbX, thumbY, thumbDiameter, thumbDiameter);
    }
}

/// <summary>
/// Upscayl referans görselindeki kalın turuncu dolgulu ve koyu göbekli (dot/ring) Scale Factor sürgüsü.
/// </summary>
public sealed class HalloweenSlider : Control
{
    private int _value = 4;
    private int _minimum = 1;
    private int _maximum = 8;
    private bool _isDragging;

    public event EventHandler? ValueChanged;

    public int Value
    {
        get => _value;
        set
        {
            int clamped = Math.Clamp(value, _minimum, _maximum);
            if (_value == clamped) return;
            _value = clamped;
            Invalidate();
            ValueChanged?.Invoke(this, EventArgs.Empty);
        }
    }

    public int Minimum
    {
        get => _minimum;
        set { _minimum = value; Invalidate(); }
    }

    public int Maximum
    {
        get => _maximum;
        set { _maximum = Math.Max(_minimum + 1, value); Invalidate(); }
    }

    public HalloweenSlider()
    {
        Height = 30;
        Cursor = Cursors.Hand;
        DoubleBuffered = true;
        SetStyle(ControlStyles.SupportsTransparentBackColor | ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = Color.Transparent;
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left && Enabled)
        {
            _isDragging = true;
            UpdateFromMouse(e.X);
        }
        base.OnMouseDown(e);
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (_isDragging && Enabled)
            UpdateFromMouse(e.X);
        base.OnMouseMove(e);
    }

    protected override void OnMouseUp(MouseEventArgs e)
    {
        _isDragging = false;
        base.OnMouseUp(e);
    }

    private void UpdateFromMouse(int mouseX)
    {
        int pad = 12;
        int usableWidth = Math.Max(1, Width - pad * 2);
        float ratio = Math.Clamp((float)(mouseX - pad) / usableWidth, 0f, 1f);
        Value = _minimum + (int)Math.Round(ratio * (_maximum - _minimum));
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        int pad = 12;
        int trackWidth = Math.Max(10, Width - pad * 2);
        int centerY = Height / 2;

        var bgTrackRect = new Rectangle(pad, centerY - 4, trackWidth, 8);
        using var bgPath = HalloweenTheme.CreateRoundedRectanglePath(bgTrackRect, 4);
        using var bgBrush = new SolidBrush(Color.FromArgb(48, 44, 58));
        g.FillPath(bgBrush, bgPath);

        float ratio = (float)(_value - _minimum) / Math.Max(1, _maximum - _minimum);
        int thumbCenterX = pad + (int)(trackWidth * ratio);

        Color activeColor = Enabled ? HalloweenTheme.Pumpkin : HalloweenTheme.PumpkinDim;

        int fillWidth = Math.Max(16, thumbCenterX - pad + 8);
        var fillRect = new Rectangle(pad - 4, centerY - 8, fillWidth, 16);
        using var fillPath = HalloweenTheme.CreateRoundedRectanglePath(fillRect, 8);
        using var fillBrush = new SolidBrush(activeColor);
        g.FillPath(fillBrush, fillPath);

        var outerThumbRect = new Rectangle(thumbCenterX - 11, centerY - 11, 22, 22);
        using var outerBrush = new SolidBrush(activeColor);
        g.FillEllipse(outerBrush, outerThumbRect);

        var innerDotRect = new Rectangle(thumbCenterX - 8, centerY - 8, 16, 16);
        using var innerBrush = new SolidBrush(Color.FromArgb(26, 22, 34));
        g.FillEllipse(innerBrush, innerDotRect);
    }
}

/// <summary>
/// Koyu Halloween temalı, özel çizimli (OwnerDrawFixed) ComboBox.
/// Dropdown ok butonu BloodRedLight renkte çizilir.
/// Dropright modunda ok sağa bakar ve sağdan panel açar.
/// </summary>
public sealed class HalloweenComboBox : ComboBox
{
    private const int CB_DROPDOWNBUTTON = 0x002E;
    private const int CB_GETDROPPEDSTATE = 0x0057;
    private const int WM_PAINT = 0x000F;
    private const int WM_ERASEBKGND = 0x0014;
    private const int WM_LBUTTONDOWN = 0x0201;
    private const int WM_CTLCOLORLISTBOX = 0x0134;
    private const int WM_CTLCOLORSTATIC = 0x0138;
    private const int WM_CTLCOLOREDIT = 0x0133;

    private static IntPtr _darkBrushHandle = IntPtr.Zero;
    private static readonly object _brushLock = new();

    private static IntPtr GetDarkBrush()
    {
        lock (_brushLock)
        {
            if (_darkBrushHandle == IntPtr.Zero)
            {
                // BgCard = rgb(24, 20, 34) -> 0x00221418 (BGR format)
                _darkBrushHandle = CreateSolidBrush(0x00221418);
            }
            return _darkBrushHandle;
        }
    }

    [System.Runtime.InteropServices.DllImport("gdi32.dll")]
    private static extern IntPtr CreateSolidBrush(int crColor);

    [System.Runtime.InteropServices.DllImport("gdi32.dll")]
    private static extern int SetBkColor(IntPtr hdc, int crColor);

    [System.Runtime.InteropServices.DllImport("gdi32.dll")]
    private static extern int SetTextColor(IntPtr hdc, int crColor);

    private bool _isHover;
    private bool _isDropright;
    private bool _isDroprightOpen;

    /// <summary>
    /// true: ok sağa bakar, sağdan panel açar (dropright modu).
    /// false: standart aşağı dropdown.
    /// </summary>
    public bool Dropright
    {
        get => _isDropright;
        set { _isDropright = value; Invalidate(); }
    }

    /// <summary>
    /// Dropright panelinin açık olup olmadığını belirtir.
    /// Açıkken sağ kenarlık dudak ile birleşmek üzere açık çizilir.
    /// </summary>
    public bool IsDroprightOpen
    {
        get => _isDroprightOpen;
        set { _isDroprightOpen = value; Invalidate(); }
    }

    /// <summary>
    /// Dropright modunda tıklandığında tetiklenir.
    /// </summary>
    public event EventHandler? DroprightToggle;

    public HalloweenComboBox()
    {
        DropDownStyle = ComboBoxStyle.DropDownList;
        DrawMode = DrawMode.OwnerDrawFixed;
        FlatStyle = FlatStyle.Flat;
        BackColor = HalloweenTheme.BgCard;
        ForeColor = HalloweenTheme.TextBright;
        Font = new Font("Segoe UI", 9.25f);
        ItemHeight = 24;
    }

    private readonly HashSet<int> _disabledIndices = new();
    private int _lastValidSelectedIndex = -1;
    private bool _revertingDisabled;

    public void SetItemEnabled(int index, bool enabled)
    {
        if (enabled) _disabledIndices.Remove(index);
        else _disabledIndices.Add(index);
        Invalidate();
    }

    public bool IsItemEnabled(int index) => !_disabledIndices.Contains(index);

    public void ClearDisabledItems()
    {
        _disabledIndices.Clear();
        _lastValidSelectedIndex = -1;
        Invalidate();
    }

    protected override void OnSelectedIndexChanged(EventArgs e)
    {
        if (!_revertingDisabled && SelectedIndex >= 0 && _disabledIndices.Contains(SelectedIndex))
        {
            _revertingDisabled = true;
            try
            {
                int fallback = (_lastValidSelectedIndex >= 0 && _lastValidSelectedIndex < Items.Count && !_disabledIndices.Contains(_lastValidSelectedIndex))
                    ? _lastValidSelectedIndex
                    : Enumerable.Range(0, Items.Count).FirstOrDefault(i => !_disabledIndices.Contains(i), -1);
                SelectedIndex = fallback;
            }
            finally
            {
                _revertingDisabled = false;
            }
            return;
        }

        if (SelectedIndex >= 0 && !_disabledIndices.Contains(SelectedIndex))
            _lastValidSelectedIndex = SelectedIndex;

        base.OnSelectedIndexChanged(e);
        Invalidate();
        Update();
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void WndProc(ref Message m)
    {
        // Dropright modunda normal dropdown'ı tamamen engelle (CB_SHOWDROPDOWN = 0x014F)
        if (_isDropright && m.Msg == 0x014F)
        {
            return; // dropdown'ı açma
        }

        // Dropright modunda tıklandığında (kutu veya ok) dropright panelini aç/kapat
        if (_isDropright && m.Msg == WM_LBUTTONDOWN)
        {
            DroprightToggle?.Invoke(this, EventArgs.Empty);
            return;
        }

        // Windows'un arka planı varsayılan beyaz renkle silmesini (flicker/beyaz piksel) tamamen önle
        if (m.Msg == WM_ERASEBKGND)
        {
            if (m.WParam != IntPtr.Zero)
            {
                using var g = Graphics.FromHdc(m.WParam);
                using var bg = new SolidBrush(HalloweenTheme.BgCard);
                g.FillRectangle(bg, ClientRectangle);
            }
            m.Result = (IntPtr)1;
            return;
        }

        // Standart açılır listenin (Popup ListBox) ve edit alt denetimlerinin arka planını koyu yapmak için
        // Windows'un varsayılan beyaz fırçasını BgCard fırçamızla değiştiriyoruz (sıfır beyaz piksel)
        if (m.Msg is WM_CTLCOLORLISTBOX or WM_CTLCOLORSTATIC or WM_CTLCOLOREDIT)
        {
            SetBkColor(m.WParam, 0x00221418); // BGR formatında BgCard (24, 20, 34)
            SetTextColor(m.WParam, 0x00F8EEF2); // BGR formatında TextPrimary
            m.Result = GetDarkBrush();
            return;
        }

        base.WndProc(ref m);

        // Dropdown ok butonunu ve çerçeveyi her zaman yeniden çiz
        if (m.Msg == WM_PAINT)
        {
            DrawArrowButton();
        }
    }

    private void DrawArrowButton()
    {
        try
        {
            using var g = Graphics.FromHwnd(Handle);
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.PixelOffsetMode = PixelOffsetMode.Default;
            float bw = HalloweenTheme.ContourThickness;
            float half = bw / 2f;
            int arrowWidth = 26;
            int arrowX = Width - arrowWidth;

            // WinForms'un varsayılan iç çerçeve kenarlarını ve buton çevresini BgCard ile tamamen temizle
            using var cardBrush = new SolidBrush(HalloweenTheme.BgCard);
            g.FillRectangle(cardBrush, 0, 0, Width, 4);
            g.FillRectangle(cardBrush, 0, Height - 4, Width, 4);
            g.FillRectangle(cardBrush, 0, 0, 4, Height);
            g.FillRectangle(cardBrush, arrowX - 4, 0, 6, Height);

            // Seçili öğe metnini (özellikle Dropright modunda) her zaman net şekilde çiz
            if (DropDownStyle == ComboBoxStyle.DropDownList && SelectedIndex >= 0 && SelectedIndex < Items.Count)
            {
                var editFill = new Rectangle(3, 3, Math.Max(1, arrowX - 5), Math.Max(1, Height - 6));
                g.FillRectangle(cardBrush, editFill);

                g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
                string selectedText = (Items[SelectedIndex] as ModelItem)?.DisplayName
                    ?? GetItemText(Items[SelectedIndex])
                    ?? string.Empty;
                var textRect = new RectangleF(8, 2, Math.Max(10, arrowX - 14), Math.Max(10, Height - 4));
                using var txtBrush = new SolidBrush(Enabled ? HalloweenTheme.TextPrimary : HalloweenTheme.TextDim);
                using var sf = new StringFormat
                {
                    Alignment = StringAlignment.Near,
                    LineAlignment = StringAlignment.Center,
                    Trimming = StringTrimming.EllipsisCharacter,
                    FormatFlags = StringFormatFlags.NoWrap
                };
                g.DrawString(selectedText, Font, txtBrush, textRect, sf);
            }

            if (_isDropright && _isDroprightOpen)
            {
                // Panel açıkken: Sağ kenar ve ok kutusu arka planı tamamen BgCard ile silinir,
                // böylece dudak ile combobox arasında hiçbir çizgi veya renk farkı kalmaz!
                g.FillRectangle(cardBrush, arrowX - 4, 0, Width - arrowX + 4, Height);
            }
            else
            {
                // Kapalıyken: Ok butonunun arka planı BloodRed
                using var bgBrush = new SolidBrush(HalloweenTheme.BloodRed);
                g.FillRectangle(bgBrush, arrowX, 0, arrowWidth, Height);
            }

            // Ok simgesi
            int centerX = arrowX + arrowWidth / 2;
            int centerY = Height / 2;
            int arrowSize = 5;
            Color arrowColor = (_isHover || (_isDropright && _isDroprightOpen)) 
                ? HalloweenTheme.Pumpkin 
                : HalloweenTheme.ZombieGreen;
            using var arrowBrush = new SolidBrush(arrowColor);

            Point[] triangle;
            if (_isDropright)
            {
                // Sağa bakan ok
                triangle = new[]
                {
                    new Point(centerX + arrowSize, centerY),
                    new Point(centerX - arrowSize + 1, centerY - arrowSize),
                    new Point(centerX - arrowSize + 1, centerY + arrowSize)
                };
            }
            else
            {
                // Aşağı bakan ok (standart)
                triangle = new[]
                {
                    new Point(centerX, centerY + arrowSize),
                    new Point(centerX - arrowSize, centerY - arrowSize / 2),
                    new Point(centerX + arrowSize, centerY - arrowSize / 2)
                };
            }
            g.FillPolygon(arrowBrush, triangle);

            // Kalın kontür çizimi
            Color borderColor = (_isHover && !_isDroprightOpen)
                ? HalloweenTheme.Pumpkin
                : HalloweenTheme.BloodRedLight;
            using var pen = new Pen(borderColor, bw)
            {
                LineJoin = LineJoin.Miter
            };

            if (_isDropright && _isDroprightOpen)
            {
                // Panel açıkken: SAĞ KENAR SİLİNİR! Sadece Üst, Sol ve Alt kenarlar çizilir;
                // Sağ uçlar panelin dudak kontürünün üzerine taşacak şekilde 6px dışarı uzatılır (kesintisiz dikiş)
                using var openPath = new GraphicsPath();
                openPath.AddLines(new PointF[]
                {
                    new PointF(Width + 6f, half),
                    new PointF(half, half),
                    new PointF(half, Height - half),
                    new PointF(Width + 6f, Height - half)
                });
                g.DrawPath(pen, openPath);
            }
            else
            {
                // Kapalıyken: 4 kenarın tamamı kalın kontürle çizilir (kapanınca sağ kenar geri gelir)
                g.DrawRectangle(pen, half, half, Width - bw, Height - bw);
            }
        }
        catch { }
    }

    protected override void OnDrawItem(DrawItemEventArgs e)
    {
        if (e.Index < 0 || e.Index >= Items.Count)
            return;

        e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
        e.Graphics.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        bool isEdit = (e.State & DrawItemState.ComboBoxEdit) == DrawItemState.ComboBoxEdit;
        bool isDisabled = _disabledIndices.Contains(e.Index);
        bool isSelected = !isDisabled && (e.State & DrawItemState.Selected) == DrawItemState.Selected && !isEdit && !_isDropright;

        Color bg = isDisabled
            ? Color.FromArgb(24, 24, 30)
            : (isSelected ? HalloweenTheme.WitchPurpleDark : HalloweenTheme.BgCard);
        using var bgBrush = new SolidBrush(bg);
        e.Graphics.FillRectangle(bgBrush, e.Bounds);

        string text = (Items[e.Index] as ModelItem)?.DisplayName
            ?? GetItemText(Items[e.Index])
            ?? string.Empty;
        Color fg = isDisabled
            ? Color.FromArgb(115, 115, 128)
            : (isSelected ? Color.White : HalloweenTheme.TextPrimary);
        using var txtBrush = new SolidBrush(fg);
        var textRect = new Rectangle(e.Bounds.X + 8, e.Bounds.Y, e.Bounds.Width - 12, e.Bounds.Height);
        using var fmt = new StringFormat
        {
            Alignment = StringAlignment.Near,
            LineAlignment = StringAlignment.Center,
            Trimming = StringTrimming.EllipsisCharacter,
            FormatFlags = StringFormatFlags.NoWrap
        };
        e.Graphics.DrawString(text, Font, txtBrush, textRect, fmt);
    }
}

/// <summary>
/// Halloween temalı NumericUpDown, spin butonları BloodRedLight renkte.
/// Windows'un kendi spin butonları gizlenir, özel çizim kullanılır.
/// </summary>
public sealed class HalloweenNumericUpDown : NumericUpDown
{
    private bool _upHover;
    private bool _downHover;
    private System.Windows.Forms.Timer? _repeatTimer;
    private bool _repeatUp;
    private int _repeatTicks;

    public HalloweenNumericUpDown()
    {
        BackColor = HalloweenTheme.BgCard;
        ForeColor = HalloweenTheme.TextBright;
        Font = new Font("Segoe UI", 8.5f);
        BorderStyle = BorderStyle.None;
        TextAlign = HorizontalAlignment.Right;
        DoubleBuffered = true;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        LayoutInnerControls();
    }

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        LayoutInnerControls();
    }

    protected override void OnLayout(LayoutEventArgs levent)
    {
        base.OnLayout(levent);
        LayoutInnerControls();
    }

    private void LayoutInnerControls()
    {
        if (!IsHandleCreated) return;
        foreach (Control child in Controls)
        {
            // Windows'un kendi iç kontrollerini gizle — OnPaint tüm kutuyu, çerçeveyi ve değeri çizer
            child.Visible = false;
            child.Width = 0;
        }
    }

    protected override void OnKeyDown(KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Up) { UpButton(); e.Handled = true; Invalidate(); return; }
        if (e.KeyCode == Keys.Down) { DownButton(); e.Handled = true; Invalidate(); return; }
        if (e.KeyCode == Keys.Back)
        {
            long v = (long)Value / 10;
            Value = Math.Clamp(v, Minimum, Maximum);
            e.Handled = true;
            Invalidate();
            return;
        }
        base.OnKeyDown(e);
    }

    protected override void OnKeyPress(KeyPressEventArgs e)
    {
        if (char.IsDigit(e.KeyChar))
        {
            int digit = e.KeyChar - '0';
            long next = (long)Value * 10 + digit;
            Value = Math.Clamp(next <= (long)Maximum ? next : digit, Minimum, Maximum);
            e.Handled = true;
            Invalidate();
            return;
        }
        base.OnKeyPress(e);
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        int btnWidth = 18;
        int upX = Width - btnWidth;
        int halfHeight = Height / 2;

        bool newUpHover = e.X >= upX && e.Y >= 0 && e.Y < halfHeight;
        bool newDownHover = e.X >= upX && e.Y >= halfHeight && e.Y <= Height;

        if (newUpHover != _upHover || newDownHover != _downHover)
        {
            _upHover = newUpHover;
            _downHover = newDownHover;
            Cursor = (newUpHover || newDownHover) ? Cursors.Hand : Cursors.IBeam;
            Invalidate();
        }
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left && Enabled && e.X >= Width - 18)
        {
            Focus();
            _repeatUp = e.Y < Height / 2;
            if (_repeatUp) UpButton();
            else DownButton();
            Invalidate();

            _repeatTicks = 0;
            _repeatTimer ??= new System.Windows.Forms.Timer { Interval = 75 };
            _repeatTimer.Tick -= OnRepeatTick;
            _repeatTimer.Tick += OnRepeatTick;
            _repeatTimer.Start();
            return;
        }
        base.OnMouseDown(e);
    }

    private void OnRepeatTick(object? sender, EventArgs e)
    {
        _repeatTicks++;
        if (_repeatTicks < 5) return; // İlk basıştan sonra ~375ms bekle, sonra hızlı tekrarla
        if (!Enabled) { StopRepeatTimer(); return; }
        if (_repeatUp) UpButton();
        else DownButton();
        Invalidate();
    }

    private void StopRepeatTimer() => _repeatTimer?.Stop();

    protected override void OnMouseUp(MouseEventArgs e)
    {
        StopRepeatTimer();
        base.OnMouseUp(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        StopRepeatTimer();
        base.OnMouseLeave(e);
        _upHover = false;
        _downHover = false;
        Cursor = Cursors.Default;
        Invalidate();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _repeatTimer?.Stop();
            _repeatTimer?.Dispose();
            _repeatTimer = null;
        }
        base.Dispose(disposing);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        int btnWidth = 18;
        int halfHeight = Height / 2;
        int upX = Width - btnWidth;

        // Tüm arka planı çiz
        using var bgBrush = new SolidBrush(HalloweenTheme.BgCard);
        g.FillRectangle(bgBrush, 0, 0, Width, Height);

        // Spin buton alanının arka planı BloodRed
        using var spinBgBrush = new SolidBrush(HalloweenTheme.BloodRed);
        g.FillRectangle(spinBgBrush, upX - 1, 0, btnWidth + 2, Height);

        // Üst ok butonu - düzgün ortalanmış üçgen
        int upCenterX = upX + btnWidth / 2;
        int upCenterY = halfHeight / 2;
        int arrowSize = 5;
        Color upColor = _upHover ? HalloweenTheme.ZombieGreenLight : HalloweenTheme.ZombieGreen;
        using var upBrush = new SolidBrush(upColor);
        var upTriangle = new[]
        {
            new Point(upCenterX, upCenterY - arrowSize),          // tepesi yukarı
            new Point(upCenterX - arrowSize, upCenterY + arrowSize / 2),  // sol alt
            new Point(upCenterX + arrowSize, upCenterY + arrowSize / 2)   // sağ alt
        };
        g.FillPolygon(upBrush, upTriangle);

        // Alt ok butonu - düzgün ortalanmış üçgen
        int downCenterX = upX + btnWidth / 2;
        int downCenterY = Height - halfHeight / 2;
        Color downColor = _downHover ? HalloweenTheme.ZombieGreenLight : HalloweenTheme.ZombieGreen;
        using var downBrush = new SolidBrush(downColor);
        var downTriangle = new[]
        {
            new Point(downCenterX, downCenterY + arrowSize),          // tepesi aşağı
            new Point(downCenterX - arrowSize, downCenterY - arrowSize / 2),  // sol üst
            new Point(downCenterX + arrowSize, downCenterY - arrowSize / 2)   // sağ üst
        };
        g.FillPolygon(downBrush, downTriangle);

        // Ayırıcı çizgi
        using var sepPen = new Pen(HalloweenTheme.BgCard);
        g.DrawLine(sepPen, upX, halfHeight, Width, halfHeight);

        // Border çizimi
        using var borderPen = new Pen(HalloweenTheme.BloodRedLight, 1);
        g.DrawRectangle(borderPen, 0, 0, Width - 1, Height - 1);

        // Metni çiz
        using var txtBrush = new SolidBrush(HalloweenTheme.TextBright);
        var textRect = new Rectangle(4, 0, upX - 6, Height);
        using var fmt = new StringFormat
        {
            Alignment = StringAlignment.Far,
            LineAlignment = StringAlignment.Center
        };
        g.DrawString(Value.ToString(), Font, txtBrush, textRect, fmt);
    }
}

/// <summary>
/// Çift arabellekli (DoubleBuffered) ve pencere boyut değişimlerinde kalıntı bırakmayan panel.
/// </summary>
public class HalloweenPanel : Panel
{
    public HalloweenPanel()
    {
        DoubleBuffered = true;
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        UpdateStyles();
    }
}

/// <summary>
/// Halloween temalı yuvarlatılmış ilerleme çubuğu.
/// </summary>
public sealed class HalloweenProgressBar : Control
{
    private int _value;
    private int _maximum = 1000;
    private float _displayValue;
    private System.Windows.Forms.Timer? _animTimer;

    public int Value
    {
        get => _value;
        set
        {
            _value = Math.Clamp(value, 0, _maximum);
            if (_value == 0)
            {
                _displayValue = 0;
                _animTimer?.Stop();
                Invalidate();
            }
            else
            {
                StartAnim();
            }
        }
    }

    public int Maximum
    {
        get => _maximum;
        set
        {
            _maximum = Math.Max(1, value);
            _value = Math.Clamp(_value, 0, _maximum);
            Invalidate();
        }
    }

    public HalloweenProgressBar()
    {
        Height = 24;
        DoubleBuffered = true;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
    }

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        Invalidate();
    }

    private void StartAnim()
    {
        if (_animTimer == null)
        {
            _animTimer = new System.Windows.Forms.Timer { Interval = 16 };
            _animTimer.Tick += (s, e) =>
            {
                float diff = _value - _displayValue;
                if (Math.Abs(diff) < 0.5f)
                {
                    _displayValue = _value;
                    _animTimer?.Stop();
                }
                else
                {
                    _displayValue += diff * 0.28f;
                }
                Invalidate();
            };
        }
        if (!_animTimer.Enabled)
            _animTimer.Start();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;

        // Arka planı parent rengi ile eksiksiz temizle (Pencere yeniden boyutlandırıldığında eski köşe kalıntılarını önler)
        Color bg = Parent?.BackColor ?? HalloweenTheme.BgPanel;
        using (var bgBrush = new SolidBrush(bg))
        {
            g.FillRectangle(bgBrush, ClientRectangle);
        }

        var rect = new Rectangle(0, 0, Width - 1, Height - 1);
        int radius = Math.Min(9, Height / 2);

        // Derin koyu kanal
        using var trackPath = HalloweenTheme.CreateRoundedRectanglePath(rect, radius);
        using var trackBrush = new SolidBrush(Color.FromArgb(14, 10, 22));
        g.FillPath(trackBrush, trackPath);
        using var trackPen = new Pen(HalloweenTheme.WitchPurpleDark, 1.4f);
        g.DrawPath(trackPen, trackPath);

        float ratio = _maximum > 0 ? Math.Clamp(_displayValue / _maximum, 0f, 1f) : 0f;
        int fillW = (int)Math.Round(rect.Width * ratio);
        if (fillW > 1)
        {
            var prevClip = g.Clip;
            g.SetClip(trackPath);

            var fillRect = new Rectangle(1, 1, Math.Max(2, fillW - 1), Math.Max(4, rect.Height - 1));
            int fillRadius = Math.Max(2, radius - 1);

            using var grad = new LinearGradientBrush(
                new Rectangle(0, 0, Math.Max(8, Width), Height),
                HalloweenTheme.WitchPurple,
                HalloweenTheme.Pumpkin,
                LinearGradientMode.Horizontal);
            var cb = new ColorBlend(4)
            {
                Colors = new[]
                {
                    HalloweenTheme.WitchPurple,
                    HalloweenTheme.BloodRedLight,
                    HalloweenTheme.Pumpkin,
                    HalloweenTheme.PumpkinLight
                },
                Positions = new[] { 0f, 0.42f, 0.82f, 1f }
            };
            grad.InterpolationColors = cb;

            if (fillRect.Width >= fillRadius * 2 + 2)
            {
                using var fillPath = HalloweenTheme.CreateRoundedRectanglePath(fillRect, fillRadius);
                g.FillPath(grad, fillPath);

                var glossRect = new Rectangle(fillRect.X + 2, fillRect.Y + 1, Math.Max(2, fillRect.Width - 4), Math.Max(2, fillRect.Height / 2 - 1));
                int glossRadius = Math.Max(2, radius - 2);
                using var glossBrush = new SolidBrush(Color.FromArgb(42, 255, 255, 255));
                if (glossRect.Width >= glossRadius * 2 + 2)
                {
                    using var glossPath = HalloweenTheme.CreateRoundedRectanglePath(glossRect, glossRadius);
                    g.FillPath(glossBrush, glossPath);
                }
                else
                {
                    g.FillRectangle(glossBrush, glossRect);
                }
            }
            else
            {
                // Küçük yüzdelerde (%0.1 - %2) köşe bükülmesini önlemek için trackPath kırpması içinde düz doldur
                g.FillRectangle(grad, fillRect);
                var glossRect = new Rectangle(fillRect.X, fillRect.Y + 1, fillRect.Width, Math.Max(2, fillRect.Height / 2 - 1));
                using var glossBrush = new SolidBrush(Color.FromArgb(42, 255, 255, 255));
                g.FillRectangle(glossBrush, glossRect);
            }

            g.Clip = prevClip;
        }

        // Ortalanmış net yüzde yazısı
        double pct = _maximum > 0 ? Math.Clamp(100.0 * _value / _maximum, 0.0, 100.0) : 0.0;
        string pctText = _value > 0 ? $"{pct:F1}%" : "0%";
        using var font = HalloweenTheme.GetFontButtons(9.5f);
        using var shadowBr = new SolidBrush(Color.FromArgb(180, 10, 6, 16));
        using var txtBr = new SolidBrush(Color.White);
        using var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(pctText, font, shadowBr, new RectangleF(1, 1, Width, Height), sf);
        g.DrawString(pctText, font, txtBr, new RectangleF(0, 0, Width, Height), sf);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _animTimer?.Stop();
            _animTimer?.Dispose();
            _animTimer = null;
        }
        base.Dispose(disposing);
    }
}

/// <summary>
/// Halloween temalı, yüksek kaliteli özel dikey kaydırma çubuğu (ScrollBar).
/// </summary>
public sealed class HalloweenScrollBar : Control
{
    private int _minimum = 0;
    private int _maximum = 100;
    private int _value = 0;
    private int _largeChange = 20;

    private bool _isDragging;
    private int _dragStartY;
    private int _dragStartValue;
    private bool _isHover;

    private float _targetValue = 0f;
    private float _currentValue = 0f;
    private System.Windows.Forms.Timer? _smoothTimer;

    public event EventHandler? ValueChanged;

    public int Minimum
    {
        get => _minimum;
        set { _minimum = value; Invalidate(); }
    }

    public int Maximum
    {
        get => _maximum;
        set { _maximum = Math.Max(_minimum, value); Invalidate(); }
    }

    public int Value
    {
        get => _value;
        set
        {
            int clamped = Math.Clamp(value, _minimum, Math.Max(_minimum, _maximum - _largeChange));
            _targetValue = clamped;
            _currentValue = clamped;
            _smoothTimer?.Stop();
            if (_value != clamped)
            {
                _value = clamped;
                ValueChanged?.Invoke(this, EventArgs.Empty);
                Invalidate();
            }
        }
    }

    public int LargeChange
    {
        get => _largeChange;
        set { _largeChange = Math.Max(1, value); Invalidate(); }
    }

    /// <summary>
    /// Pürüzsüz, gerçek zamanlı ve gecikmesiz lerp kaydırması uygular (orta hassasiyet).
    /// </summary>
    public void ScrollBySmooth(int delta)
    {
        int maxVal = Math.Max(_minimum, _maximum - _largeChange);
        _targetValue = Math.Clamp(_targetValue + delta, _minimum, maxVal);
        StartSmoothTimer();
    }

    public void SetValueSmooth(int target)
    {
        int maxVal = Math.Max(_minimum, _maximum - _largeChange);
        _targetValue = Math.Clamp(target, _minimum, maxVal);
        StartSmoothTimer();
    }

    private void StartSmoothTimer()
    {
        if (_smoothTimer == null)
        {
            _smoothTimer = new System.Windows.Forms.Timer { Interval = 16 };
            _smoothTimer.Tick += (s, e) =>
            {
                float diff = _targetValue - _currentValue;
                if (Math.Abs(diff) < 0.4f)
                {
                    _currentValue = _targetValue;
                    _smoothTimer?.Stop();
                }
                else
                {
                    // 60 FPS'te %35 yaklaşım: ~60ms içinde hedefin %95'ine ulaşır (sıfır gecikme hissi, pürüzsüz akış)
                    _currentValue += diff * 0.35f;
                }

                int intVal = (int)Math.Round(_currentValue);
                if (intVal != _value)
                {
                    _value = intVal;
                    ValueChanged?.Invoke(this, EventArgs.Empty);
                    Invalidate();
                }
            };
        }
        if (!_smoothTimer.Enabled)
            _smoothTimer.Start();
    }

    public HalloweenScrollBar()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);
        DoubleBuffered = true;
        Width = 10;
        Cursor = Cursors.Hand;
    }

    protected override void OnMouseEnter(EventArgs e) { _isHover = true; Invalidate(); base.OnMouseEnter(e); }
    protected override void OnMouseLeave(EventArgs e) { _isHover = false; Invalidate(); base.OnMouseLeave(e); }

    private Rectangle GetThumbRect()
    {
        int trackH = Height - 4;
        int range = _maximum - _minimum;
        if (range <= 0 || trackH <= 0)
            return Rectangle.Empty;

        float thumbRatio = Math.Clamp((float)_largeChange / _maximum, 0.08f, 1.0f);
        int thumbH = Math.Max(28, (int)(trackH * thumbRatio));
        int availableTrack = trackH - thumbH;

        int maxVal = Math.Max(1, _maximum - _largeChange);
        float posRatio = Math.Clamp((float)(_value - _minimum) / maxVal, 0f, 1f);
        int thumbY = 2 + (int)(availableTrack * posRatio);

        return new Rectangle(2, thumbY, Width - 4, thumbH);
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        if (e.Button == MouseButtons.Left)
        {
            var thumbRect = GetThumbRect();
            if (thumbRect.Contains(e.Location))
            {
                _isDragging = true;
                _dragStartY = e.Y;
                _dragStartValue = _value;
                Capture = true;
            }
            else
            {
                int step = _largeChange;
                if (e.Y < thumbRect.Y)
                    ScrollBySmooth(-step);
                else
                    ScrollBySmooth(step);
            }
        }
        base.OnMouseDown(e);
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        if (_isDragging)
        {
            int trackH = Height - 4;
            float thumbRatio = Math.Clamp((float)_largeChange / _maximum, 0.08f, 1.0f);
            int thumbH = Math.Max(28, (int)(trackH * thumbRatio));
            int availableTrack = trackH - thumbH;

            if (availableTrack > 0)
            {
                int deltaY = e.Y - _dragStartY;
                int maxVal = Math.Max(1, _maximum - _largeChange);
                int deltaVal = (int)((float)deltaY / availableTrack * maxVal);
                Value = _dragStartValue + deltaVal;
            }
        }
        base.OnMouseMove(e);
    }

    protected override void OnMouseUp(MouseEventArgs e)
    {
        _isDragging = false;
        Capture = false;
        Invalidate();
        base.OnMouseUp(e);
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

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.PixelOffsetMode = PixelOffsetMode.Default;
        g.Clear(HalloweenTheme.BgCard);

        // Kanal (Track) cizgisi
        var trackRect = new Rectangle(1, 0, Width - 3, Height - 1);
        using var trackPath = HalloweenTheme.CreateRoundedRectanglePath(trackRect, 4);
        using var trackBrush = new SolidBrush(HalloweenTheme.BgDeep);
        g.FillPath(trackBrush, trackPath);

        var thumb = GetThumbRect();
        if (thumb.Width > 0 && thumb.Height > 0)
        {
            Color thumbCol = (_isDragging || _isHover)
                ? HalloweenTheme.Pumpkin
                : HalloweenTheme.WitchPurpleLight;
            using var thumbPath = HalloweenTheme.CreateRoundedRectanglePath(thumb, 3);
            using var brush = new SolidBrush(thumbCol);
            g.FillPath(brush, thumbPath);
        }
    }
}

/// <summary>
/// Katalogda kategorileri genisletip daraltan, dengeli/ortalanmis ve sol wire dugumlu akordeon basligi.
/// </summary>
public sealed class CategoryHeaderControl : Control
{
    public string CategoryName { get; }
    public int ModelCount { get; }
    private bool _isExpanded;
    private bool _isHover;

    public bool IsExpanded
    {
        get => _isExpanded;
        set
        {
            _isExpanded = value;
            Height = _isExpanded ? 42 : 36;
            Invalidate();
        }
    }

    public event EventHandler? HeaderClicked;

    public CategoryHeaderControl(string categoryName, int modelCount, bool isExpanded)
    {
        CategoryName = categoryName;
        ModelCount = modelCount;
        _isExpanded = isExpanded;
        Height = isExpanded ? 42 : 36;
        Cursor = Cursors.Hand;
        DoubleBuffered = true;
        BackColor = HalloweenTheme.BgCard;
    }

    protected override void OnMouseEnter(EventArgs e) { _isHover = true; Invalidate(); base.OnMouseEnter(e); }
    protected override void OnMouseLeave(EventArgs e) { _isHover = false; Invalidate(); base.OnMouseLeave(e); }
    protected override void OnClick(EventArgs e)
    {
        IsExpanded = !IsExpanded;
        HeaderClicked?.Invoke(this, EventArgs.Empty);
        base.OnClick(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.Clear(HalloweenTheme.BgCard);

        const int wireX = 14;
        int cardH = _isExpanded ? Height - 8 : Height - 4;
        var rect = new Rectangle(1, 2, Width - 3, cardH);
        using var bgPath = HalloweenTheme.CreateRoundedRectanglePath(rect, 7);
        Color bg = _isHover
            ? Color.FromArgb(40, 30, 56)
            : _isExpanded ? Color.FromArgb(30, 24, 44) : Color.FromArgb(20, 16, 30);
        using var bgBrush = new SolidBrush(bg);
        g.FillPath(bgBrush, bgPath);

        Color borderCol = _isHover
            ? HalloweenTheme.Pumpkin
            : _isExpanded ? HalloweenTheme.WitchPurpleDark : HalloweenTheme.BorderDark;
        using var borderPen = new Pen(borderCol, 1.3f);
        g.DrawPath(borderPen, bgPath);

        // If expanded: wire-tree connection socket on bottom border line and continuous tree trunk going down
        if (_isExpanded)
        {
            using var wirePen = new Pen(HalloweenTheme.WitchPurpleDark, 2f);
            g.DrawLine(wirePen, wireX, rect.Bottom, wireX, Height);

            // Socket ring sitting on the card's bottom border (exits from bottom border port, not inside the arrow)
            using var outerSocket = new SolidBrush(HalloweenTheme.WitchPurple);
            g.FillEllipse(outerSocket, wireX - 4f, rect.Bottom - 4f, 8f, 8f);
            using var innerSocket = new SolidBrush(HalloweenTheme.Pumpkin);
            g.FillEllipse(innerSocket, wireX - 2f, rect.Bottom - 2f, 4f, 4f);
        }

        string arrow = _isExpanded ? "▾" : "▸";
        using var arrowFont = new Font("Segoe UI", 10f, FontStyle.Bold);
        using var arrowBrush = new SolidBrush(_isExpanded ? HalloweenTheme.Pumpkin : HalloweenTheme.TextDim);
        using var sfArrow = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(arrow, arrowFont, arrowBrush, new RectangleF(10, rect.Y, 18, rect.Height), sfArrow);

        // Right edge model count badge
        string countText = $"{ModelCount}";
        using var cntFont = new Font("Segoe UI", 8f, FontStyle.Bold);
        var cntSize = g.MeasureString(countText, cntFont);
        int badgeW = Math.Max(26, (int)cntSize.Width + 12);
        int badgeH = 20;
        int badgeX = Width - badgeW - 10;
        int badgeY = rect.Y + (rect.Height - badgeH) / 2;
        var badgeRect = new Rectangle(badgeX, badgeY, badgeW, badgeH);
        using var badgePath = HalloweenTheme.CreateRoundedRectanglePath(badgeRect, 5);
        using var badgeBg = new SolidBrush(Color.FromArgb(46, 34, 64));
        g.FillPath(badgeBg, badgePath);
        using var badgeTxt = new SolidBrush(HalloweenTheme.ZombieGreenLight);
        using var sfCenter = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(countText, cntFont, badgeTxt, badgeRect, sfCenter);

        // Balanced / centered category header
        int titleX = 30;
        int titleW = Math.Max(40, badgeX - titleX - 6);
        var titleRect = new RectangleF(titleX, rect.Y, titleW, rect.Height);
        using var catFont = HalloweenTheme.GetFontHeaders(9.5f);
        HalloweenTheme.DrawMixedText(g, CategoryName, catFont, _isHover ? HalloweenTheme.PumpkinLight : HalloweenTheme.TextBright, titleRect, StringAlignment.Center, StringAlignment.Center);
    }
}

/// <summary>
/// Rich-content model card with wire-tree connection branches on its left side.
/// </summary>
public sealed class ModelCardControl : Control
{
    public ModelItem Model { get; }
    public bool IsLastInGroup { get; }
    private bool _isSelected;
    private bool _isHover;

    public bool IsSelected
    {
        get => _isSelected;
        set { _isSelected = value; Invalidate(); }
    }

    public event EventHandler? CardClicked;
    public event EventHandler? CardDoubleClicked;

    public ModelCardControl(ModelItem model, bool isSelected, bool isLastInGroup = false)
    {
        Model = model;
        _isSelected = isSelected;
        IsLastInGroup = isLastInGroup;
        Height = 78;
        DoubleBuffered = true;
        Cursor = Cursors.Hand;
        BackColor = HalloweenTheme.BgCard;
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void OnClick(EventArgs e)
    {
        CardClicked?.Invoke(this, EventArgs.Empty);
        base.OnClick(e);
    }

    protected override void OnDoubleClick(EventArgs e)
    {
        CardDoubleClicked?.Invoke(this, EventArgs.Empty);
        base.OnDoubleClick(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        g.Clear(HalloweenTheme.BgCard);

        // Left wire tree trunk + smooth Bezier branch (0px gap)
        const int wireX = 14;
        const int cardLeft = 26;
        int cy = Height / 2;

        using (var trunkPen = new Pen(HalloweenTheme.WitchPurpleDark, 2f) { StartCap = LineCap.Flat, EndCap = LineCap.Flat })
        {
            if (!IsLastInGroup)
            {
                g.DrawLine(trunkPen, wireX, 0, wireX, Height);
            }
            else
            {
                g.DrawLine(trunkPen, wireX, 0, wireX, cy - 12);
            }
        }

        Color branchCol = _isSelected ? HalloweenTheme.Pumpkin : _isHover ? HalloweenTheme.BloodRedLight : HalloweenTheme.WitchPurpleDark;
        using (var branchPen = new Pen(branchCol, _isSelected ? 2f : 1.7f) { StartCap = LineCap.Round, EndCap = LineCap.Round })
        {
            using var branchPath = new GraphicsPath();
            branchPath.AddBezier(wireX, cy - 12, wireX, cy, wireX + 4, cy, cardLeft, cy);
            g.DrawPath(branchPen, branchPath);
        }

        // Main rounded model card
        var rect = new Rectangle(cardLeft, 3, Width - cardLeft - 3, Height - 6);
        using var path = HalloweenTheme.CreateRoundedRectanglePath(rect, 9);

        Color bg = _isSelected
            ? Color.FromArgb(48, 28, 62)
            : _isHover
                ? Color.FromArgb(34, 26, 48)
                : Color.FromArgb(18, 14, 26);
        using var bgBrush = new SolidBrush(bg);
        g.FillPath(bgBrush, path);

        Color borderColor = _isSelected
            ? HalloweenTheme.Pumpkin
            : _isHover
                ? HalloweenTheme.BloodRedLight
                : HalloweenTheme.BorderDark;
        using var borderPen = new Pen(borderColor, _isSelected ? 1.8f : 1f);
        g.DrawPath(borderPen, path);

        // Socket dot connecting to card's left edge
        using (var portBrush = new SolidBrush(_isSelected ? HalloweenTheme.Pumpkin : _isHover ? HalloweenTheme.BloodRedLight : HalloweenTheme.WitchPurpleLight))
        {
            g.FillEllipse(portBrush, cardLeft - 3f, cy - 3f, 6f, 6f);
        }

        // Radio selection dot
        int radioX = cardLeft + 14;
        int radioR = 6;
        if (_isSelected)
        {
            using var activeRadioBrush = new SolidBrush(HalloweenTheme.Pumpkin);
            g.FillEllipse(activeRadioBrush, radioX - radioR, cy - radioR, radioR * 2, radioR * 2);
            using var centerDot = new SolidBrush(HalloweenTheme.BgDeep);
            g.FillEllipse(centerDot, radioX - 2.5f, cy - 2.5f, 5f, 5f);
        }
        else
        {
            using var inactiveRadioPen = new Pen(_isHover ? HalloweenTheme.BloodRedLight : HalloweenTheme.TextDim, 1.5f);
            g.DrawEllipse(inactiveRadioPen, radioX - radioR, cy - radioR, radioR * 2, radioR * 2);
        }

        // Scale badge at top right
        string scaleText = Model.Scale;
        using var scaleFont = new Font("Segoe UI", 7.5f, FontStyle.Bold);
        var scaleSize = g.MeasureString(scaleText, scaleFont);
        int scaleW = Math.Max(30, (int)scaleSize.Width + 10);
        int scaleH = 18;
        int scaleX = rect.Right - scaleW - 8;
        int scaleY = rect.Y + 8;
        var scaleRect = new Rectangle(scaleX, scaleY, scaleW, scaleH);
        using var scalePath = HalloweenTheme.CreateRoundedRectanglePath(scaleRect, 4);
        Color scaleBg = _isSelected ? HalloweenTheme.BloodRed : Color.FromArgb(52, 36, 72);
        using var scaleBgBrush = new SolidBrush(scaleBg);
        g.FillPath(scaleBgBrush, scalePath);
        using var scaleTxtBrush = new SolidBrush(Color.White);
        using var sfCenter = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(scaleText, scaleFont, scaleTxtBrush, scaleRect, sfCenter);

        // Line 1: Clear, readable model name
        int textLeft = cardLeft + 28;
        int maxTitleW = Math.Max(80, scaleX - textLeft - 6);
        using var nameFont = new Font("Segoe UI", 9.25f, FontStyle.Bold);
        using var nameBrush = new SolidBrush(_isSelected ? HalloweenTheme.Pumpkin : HalloweenTheme.TextBright);
        var titleRect = new RectangleF(textLeft, rect.Y + 7, maxTitleW, 20);
        using var sfTitle = new StringFormat { Trimming = StringTrimming.EllipsisCharacter, FormatFlags = StringFormatFlags.NoWrap };
        g.DrawString(Model.DisplayName, nameFont, nameBrush, titleRect, sfTitle);

        // Line 2: Architecture + Tier/Quality Badge + Model Type label
        string archText = string.IsNullOrEmpty(Model.Architecture) ? Loc.T("model_panel.arch_fallback") : Model.Architecture;
        string tierText = string.IsNullOrEmpty(Model.TierBadge) ? "" : $" • {Model.TierBadge}";
        string modelTypeTag = Model.ModelType == "Frame Interpolate" ? Loc.T("model_panel.tag_interp") : (Model.ModelType == "Matting" ? " • ✂️ Matting" : Loc.T("model_panel.tag_upscale"));
        using var subFont = new Font("Segoe UI", 7.75f, FontStyle.Bold);
        var subRect = new RectangleF(textLeft, rect.Y + 28, rect.Width - 36, 17);
        HalloweenTheme.DrawMixedText(g, $"{archText}{tierText}{modelTypeTag}", subFont, _isSelected ? HalloweenTheme.PumpkinLight : HalloweenTheme.ZombieGreenLight, subRect, StringAlignment.Near, StringAlignment.Center);

        // Line 3: Detailed usage description
        string detail = string.IsNullOrEmpty(Model.Description) ? Path.GetFileName(Model.FullPath) : Model.Description;
        using var detFont = new Font("Segoe UI", 7.5f, FontStyle.Regular);
        using var detBrush = new SolidBrush(HalloweenTheme.TextSecondary);
        var detailRect = new RectangleF(textLeft, rect.Y + 47, rect.Width - 36, 18);
        g.DrawString(detail, detFont, detBrush, detailRect, sfTitle);
    }
}

/// <summary>
/// Custom .onnx button in the model selection panel.
/// Normal state: Dark plum/card background, orange outline, orange text.
/// On hover: Classic inversion — Dark pixels turn light (flaming bright pumpkin orange),
/// light pixels turn dark (deep dark background color) and glow with a bright golden border.
/// </summary>
public sealed class CustomOnnxButton : Control
{
    private string _buttonText = "📂 Özel .onnx";
    private bool _isHover;

    public string ButtonText
    {
        get => _buttonText;
        set
        {
            if (_buttonText != value)
            {
                _buttonText = value;
                Invalidate();
            }
        }
    }

    public CustomOnnxButton()
    {
        DoubleBuffered = true;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = HalloweenTheme.BgCard;
        Cursor = Cursors.Hand;
        Font = new Font("Segoe UI", 8.25f, FontStyle.Bold);
        Size = new Size(104, 28);
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        // base.OnPaint is not called — completely prevents WinForms Label duplicate shadow/double drawing.
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        g.Clear(HalloweenTheme.BgCard);

        var r = new Rectangle(1, 1, Width - 3, Height - 3);
        using var p = HalloweenTheme.CreateRoundedRectanglePath(r, 7);

        if (_isHover)
        {
            // GLOW: Dark pixels turn flaming orange, text turns dark contrasting color, golden glow border is added
            using var bgHover = new SolidBrush(HalloweenTheme.Pumpkin);
            g.FillPath(bgHover, p);

            using var penGlow = new Pen(Color.FromArgb(255, 240, 180), 1.5f);
            g.DrawPath(penGlow, p);

            HalloweenTheme.DrawMixedText(g, _buttonText, Font, HalloweenTheme.BgDeep, r, StringAlignment.Center, StringAlignment.Center);
        }
        else
        {
            using var bgNormal = new SolidBrush(Color.FromArgb(34, 24, 50));
            g.FillPath(bgNormal, p);

            using var penNormal = new Pen(HalloweenTheme.PumpkinDark, 1.2f);
            g.DrawPath(penNormal, p);

            HalloweenTheme.DrawMixedText(g, _buttonText, Font, HalloweenTheme.PumpkinLight, r, StringAlignment.Center, StringAlignment.Center);
        }
    }
}

/// <summary>
/// Filter tabs in the model selection panel (All / Upscale / FPS).
/// Uses a single-pass Control instead of WinForms Label to prevent duplicate shadows and drawing overlap.
/// </summary>
public sealed class ModelTabButton : Control
{
    private string _tabText = "";
    private bool _isActive;
    private bool _isHover;

    public string TabText
    {
        get => _tabText;
        set
        {
            if (_tabText != value)
            {
                _tabText = value;
                Invalidate();
            }
        }
    }

    public bool IsActive
    {
        get => _isActive;
        set
        {
            if (_isActive != value)
            {
                _isActive = value;
                Invalidate();
            }
        }
    }

    public ModelTabButton()
    {
        DoubleBuffered = true;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.SupportsTransparentBackColor, true);
        BackColor = Color.Transparent;
        Cursor = Cursors.Hand;
        Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        // base.OnPaint is not called — no duplicate shadow/blur, drawn in a single pass with ClearTypeGridFit.
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;

        Color textColor = _isActive
            ? Color.White
            : _isHover ? HalloweenTheme.PumpkinLight : HalloweenTheme.TextSecondary;

        var r = new RectangleF(0, 0, Width, Height);
        HalloweenTheme.DrawMixedText(g, _tabText, Font, textColor, r, StringAlignment.Center, StringAlignment.Center);
    }
}

/// <summary>
/// Lightweight button to collapse/expand all model categories at once.
/// </summary>
public sealed class ExpandAllButton : Control
{
    private string _buttonText = "⊟ Daralt";
    private bool _isHover;

    public string ButtonText
    {
        get => _buttonText;
        set
        {
            if (_buttonText != value)
            {
                _buttonText = value;
                Invalidate();
            }
        }
    }

    public ExpandAllButton()
    {
        DoubleBuffered = true;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = HalloweenTheme.BgDeep;
        Cursor = Cursors.Hand;
        Font = new Font("Segoe UI", 7.75f, FontStyle.Bold);
        Size = new Size(84, 24);
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        _isHover = true;
        Invalidate();
        base.OnMouseEnter(e);
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        _isHover = false;
        Invalidate();
        base.OnMouseLeave(e);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.PixelOffsetMode = PixelOffsetMode.HighQuality;
        g.Clear(HalloweenTheme.BgDeep);

        var r = new Rectangle(0, 0, Width - 1, Height - 1);
        using var p = HalloweenTheme.CreateRoundedRectanglePath(r, 5);

        Color bg = _isHover ? Color.FromArgb(48, 36, 68) : Color.FromArgb(34, 26, 48);
        using var bgBr = new SolidBrush(bg);
        g.FillPath(bgBr, p);

        Color borderCol = _isHover ? HalloweenTheme.Pumpkin : HalloweenTheme.BorderDark;
        using var pen = new Pen(borderCol, 1f);
        g.DrawPath(pen, p);

        Color txtCol = _isHover ? HalloweenTheme.PumpkinLight : HalloweenTheme.TextPrimary;
        using var txtBr = new SolidBrush(txtCol);
        using var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
        g.DrawString(_buttonText, Font, txtBr, r, sf);
    }
}

/// <summary>
/// Sleek, detailed model catalog panel in phone screen format, seamlessly connecting to the main combobox via a left lip,
/// with Model Type (Upscale / Frame Interpolate) filters, wire-tree branches, and custom scrollbar.
/// </summary>
public sealed class ModelDroprightPanel : Panel
{
    private const float BorderThickness = HalloweenTheme.ContourThickness;
    private const int CornerRadius = 12;
    private const int LipWidth = 22;
    private const int FilletRadius = 14;
    public const int BridgeLength = 8; // Horizontal connection bridge that overlaps with the combobox and eliminates the 1px gap

    private int _connectorOffsetY = 24;
    private int _connectorHeight = 30;

    private GraphicsPath? _bgPath;
    private GraphicsPath? _borderPath;

    // Smooth transition (Slide Animation) fields between tabs
    private float _tabIndicatorX = 2;
    private float _targetTabIndicatorX = 2;
    private float _tabIndicatorW = 0;
    private float _targetTabIndicatorW = 0;
    private System.Windows.Forms.Timer? _tabAnimTimer;

    private float _slideOffsetX = 0f;
    private System.Windows.Forms.Timer? _contentSlideTimer;

    public int ConnectorOffsetY
    {
        get => _connectorOffsetY;
        set
        {
            if (_connectorOffsetY != value)
            {
                _connectorOffsetY = value;
                UpdatePathAndRegion();
                Invalidate();
            }
        }
    }

    public int ConnectorHeight
    {
        get => _connectorHeight;
        set
        {
            if (_connectorHeight != value)
            {
                _connectorHeight = value;
                UpdatePathAndRegion();
                Invalidate();
            }
        }
    }

    public event EventHandler<ModelItem>? ModelSelected;
    public event EventHandler? BrowseModelRequested;
    public event EventHandler? CloseRequested;

    private ModelItem? _activeSelectedModel;
    private readonly List<ModelItem> _allModels = new();
    private readonly HashSet<string> _collapsedCategories = new(StringComparer.OrdinalIgnoreCase);
    private string _activeTypeFilter = "All"; // Visual: "All","Upscale","Frame Interpolate" | Audio: "All","Audio Synthesis","Audio Restoration"
    private string _tab1FilterKey = "Upscale";
    private string _tab2FilterKey = "Frame Interpolate";
    private bool _isAudioCatalog;
    private string _searchQuery = string.Empty;
    private bool _searchFocused;
    private bool _isSuppressingLayout;

    // Components
    private readonly HalloweenLabel _lblTitle = new();
    private readonly Label _lblSubtitle = new();
    private readonly CustomOnnxButton _btnCustomTop = new(); // Sleek custom .onnx add pin at top right instead of X (inverted flame effect on hover)
    private readonly Panel _typeTabsPanel = new();
    private readonly ModelTabButton _tabAll = new();
    private readonly ModelTabButton _tabUpscale = new();
    private readonly ModelTabButton _tabFrameInterp = new();
    private readonly ModelTabButton _tabRestoration = new();
    private string _tab3FilterKey = "Restoration";
    private readonly Panel _spotlightCard = new();
    private readonly ExpandAllButton _btnExpandAll = new();
    private readonly Panel _searchPanel = new();
    private readonly TextBox _searchBox = new();
    private readonly Label _btnClearSearch = new();

    private readonly Panel _viewportPanel = new();
    private readonly Panel _contentContainer = new();
    private readonly HalloweenScrollBar _scrollBar = new();

    private readonly HalloweenButton _btnConfirm = new();

    public ModelDroprightPanel()
    {
        DoubleBuffered = true;
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = HalloweenTheme.BgCard;
        Visible = false;
        Size = new Size(460, 680);

        InitializeLayout();
    }

    private void InitializeLayout()
    {
        // Title
        _lblTitle.Text = "🔮 AI Model Kataloğu";
        _lblTitle.Font = HalloweenTheme.GetFontHeaders(14f);
        _lblTitle.ForeColor = HalloweenTheme.PurpleViolin;
        _lblTitle.AutoSize = true;
        Controls.Add(_lblTitle);

        _lblSubtitle.Text = Loc.T("model_panel.subtitle");
        _lblSubtitle.Font = new Font("Segoe UI", 8.25f, FontStyle.Regular);
        _lblSubtitle.ForeColor = HalloweenTheme.TextDim;
        _lblSubtitle.BackColor = HalloweenTheme.BgCard;
        _lblSubtitle.AutoSize = true;
        Controls.Add(_lblSubtitle);

        // Compact Custom Model Load button at top right (glows dark->light, light->dark on hover)
        _btnCustomTop.ButtonText = "📂 Özel .onnx";
        _btnCustomTop.Size = new Size(102, 28);
        _btnCustomTop.Click += (s, e) =>
        {
            CloseRequested?.Invoke(this, EventArgs.Empty);
            BrowseModelRequested?.Invoke(this, EventArgs.Empty);
        };
        Controls.Add(_btnCustomTop);

        // Model Type Filter Tabs (with Smooth Sliding Indicator)
        _typeTabsPanel.BackColor = HalloweenTheme.BgDeep;
        _typeTabsPanel.Paint += (s, e) =>
        {
            var g = e.Graphics;
            g.SmoothingMode = SmoothingMode.HighQuality;
            g.Clear(HalloweenTheme.BgCard);
            var r = new Rectangle(0, 0, _typeTabsPanel.Width - 1, _typeTabsPanel.Height - 1);
            using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 8);
            using var br = new SolidBrush(HalloweenTheme.BgDeep);
            g.FillPath(br, path);
            using var pen = new Pen(HalloweenTheme.BorderDark, 1);
            g.DrawPath(pen, path);

            // Sliding Tab Highlight Capsule (Smooth Slide Indicator)
            if (_tabIndicatorW > 0)
            {
                var indRect = new Rectangle((int)Math.Round(_tabIndicatorX), 2, (int)Math.Round(_tabIndicatorW), _typeTabsPanel.Height - 4);
                using var indPath = HalloweenTheme.CreateRoundedRectanglePath(indRect, 6);
                using var indBr = new SolidBrush(HalloweenTheme.WitchPurpleDark);
                g.FillPath(indBr, indPath);
                using var indPen = new Pen(HalloweenTheme.Pumpkin, 1.2f);
                g.DrawPath(indPen, indPath);
            }
        };

        ConfigureTypeTab(_tabAll, Loc.T("model_panel.tab_all"), "All");
        ConfigureTypeTab(_tabUpscale, Loc.T("model_panel.tab_upscale"), "Upscale");
        ConfigureTypeTab(_tabFrameInterp, Loc.T("model_panel.tab_fps"), "Frame Interpolate");
        ConfigureTypeTab(_tabRestoration, "🧹 Restorasyon", "Restoration");
        _typeTabsPanel.Controls.Add(_tabAll);
        _typeTabsPanel.Controls.Add(_tabUpscale);
        _typeTabsPanel.Controls.Add(_tabFrameInterp);
        _typeTabsPanel.Controls.Add(_tabRestoration);
        Controls.Add(_typeTabsPanel);

        // Selected Model Summary (Spotlight Card)
        _spotlightCard.BackColor = HalloweenTheme.BgPanel;
        _spotlightCard.Paint += PaintSpotlightCard;
        _btnExpandAll.ButtonText = "⊟ Daralt";
        _btnExpandAll.Size = new Size(84, 24);
        _btnExpandAll.Click += (s, e) => ToggleExpandCollapseAll();
        _spotlightCard.Controls.Add(_btnExpandAll);
        Controls.Add(_spotlightCard);

        // Model Search Box (Embedded above viewport without removing existing components)
        _searchPanel.BackColor = HalloweenTheme.BgDeep;
        _searchPanel.Paint += PaintSearchPanel;
        _searchPanel.Click += (s, e) => _searchBox.Focus();

        _searchBox.BorderStyle = BorderStyle.None;
        _searchBox.BackColor = HalloweenTheme.BgDeep;
        _searchBox.ForeColor = HalloweenTheme.TextPrimary;
        _searchBox.Font = new Font("Segoe UI", 9.25f, FontStyle.Regular);
        _searchBox.PlaceholderText = "Model ara (ad, 4x, FP16, Anime, DAT...)";
        _searchBox.GotFocus += (s, e) => { _searchFocused = true; _searchPanel.Invalidate(); };
        _searchBox.LostFocus += (s, e) => { _searchFocused = false; _searchPanel.Invalidate(); };
        _searchBox.TextChanged += (s, e) =>
        {
            _searchQuery = _searchBox.Text.Trim();
            _btnClearSearch.Visible = _searchBox.Text.Length > 0;
            _scrollBar.Value = 0;
            RebuildCatalogUI();
        };
        _searchBox.KeyDown += HandleSearchBoxKeyDown;

        _btnClearSearch.Text = "✕";
        _btnClearSearch.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
        _btnClearSearch.ForeColor = HalloweenTheme.TextDim;
        _btnClearSearch.BackColor = HalloweenTheme.BgDeep;
        _btnClearSearch.TextAlign = ContentAlignment.MiddleCenter;
        _btnClearSearch.Cursor = Cursors.Hand;
        _btnClearSearch.Visible = false;
        _btnClearSearch.MouseEnter += (s, e) => _btnClearSearch.ForeColor = HalloweenTheme.Pumpkin;
        _btnClearSearch.MouseLeave += (s, e) => _btnClearSearch.ForeColor = HalloweenTheme.TextDim;
        _btnClearSearch.Click += (s, e) => { _searchBox.Clear(); _searchBox.Focus(); };

        _searchPanel.Controls.Add(_searchBox);
        _searchPanel.Controls.Add(_btnClearSearch);
        Controls.Add(_searchPanel);

        // Viewport and content
        _viewportPanel.BackColor = HalloweenTheme.BgCard;
        _viewportPanel.MouseWheel += HandleMouseWheelScroll;

        _contentContainer.Location = new Point(0, 0);
        _contentContainer.BackColor = HalloweenTheme.BgCard;
        _contentContainer.MouseWheel += HandleMouseWheelScroll;

        _viewportPanel.Controls.Add(_contentContainer);
        Controls.Add(_viewportPanel);

        // Custom smooth scrollbar
        _scrollBar.ValueChanged += (s, e) =>
        {
            _contentContainer.Location = new Point((int)Math.Round(_slideOffsetX), -_scrollBar.Value);
        };
        Controls.Add(_scrollBar);

        // Bottom Confirm Model button (directly on BgCard without a background box)
        _btnConfirm.Text = "✔ Confirm Model 🎃";
        _btnConfirm.Variant = HalloweenButtonVariant.Orange;
        _btnConfirm.Font = HalloweenTheme.GetFontButtons(16.5f);
        _btnConfirm.Click += (s, e) =>
        {
            if (_activeSelectedModel != null)
                ModelSelected?.Invoke(this, _activeSelectedModel);
            CloseRequested?.Invoke(this, EventArgs.Empty);
        };
        Controls.Add(_btnConfirm);

        this.MouseWheel += HandleMouseWheelScroll;

        UpdateLayout();
        UpdatePathAndRegion();
    }

    private int GetTabFilterIndex(string filter)
    {
        if (string.Equals(filter, _tab1FilterKey, StringComparison.OrdinalIgnoreCase)) return 1;
        if (string.Equals(filter, _tab2FilterKey, StringComparison.OrdinalIgnoreCase)) return 2;
        if (string.Equals(filter, _tab3FilterKey, StringComparison.OrdinalIgnoreCase)) return 3;
        return 0;
    }

    private void StartTabAnimTimer()
    {
        if (_tabAnimTimer == null)
        {
            _tabAnimTimer = new System.Windows.Forms.Timer { Interval = 16 };
            _tabAnimTimer.Tick += (s, e) =>
            {
                float diffX = _targetTabIndicatorX - _tabIndicatorX;
                float diffW = _targetTabIndicatorW - _tabIndicatorW;
                if (Math.Abs(diffX) < 0.5f && Math.Abs(diffW) < 0.5f)
                {
                    _tabIndicatorX = _targetTabIndicatorX;
                    _tabIndicatorW = _targetTabIndicatorW;
                    _tabAnimTimer?.Stop();
                }
                else
                {
                    _tabIndicatorX += diffX * 0.35f;
                    _tabIndicatorW += diffW * 0.35f;
                }
                _typeTabsPanel.Invalidate();
            };
        }
        if (!_tabAnimTimer.Enabled)
            _tabAnimTimer.Start();
    }

    private void StartContentSlideTimer()
    {
        if (_contentSlideTimer == null)
        {
            _contentSlideTimer = new System.Windows.Forms.Timer { Interval = 16 };
            _contentSlideTimer.Tick += (s, e) =>
            {
                if (Math.Abs(_slideOffsetX) < 0.5f)
                {
                    _slideOffsetX = 0f;
                    _contentSlideTimer?.Stop();
                }
                else
                {
                    _slideOffsetX += (0f - _slideOffsetX) * 0.35f;
                }
                _contentContainer.Location = new Point((int)Math.Round(_slideOffsetX), -_scrollBar.Value);
            };
        }
        if (!_contentSlideTimer.Enabled)
            _contentSlideTimer.Start();
    }

    private void ConfigureTypeTab(ModelTabButton tab, string labelText, string filterKey)
    {
        tab.TabText = labelText;
        tab.Tag = filterKey;
        tab.IsActive = string.Equals(_activeTypeFilter, filterKey, StringComparison.OrdinalIgnoreCase);
        tab.Click += (s, e) =>
        {
            string activeKey = tab.Tag as string ?? filterKey;
            if (_activeTypeFilter != activeKey)
            {
                int oldIdx = GetTabFilterIndex(_activeTypeFilter);
                int newIdx = GetTabFilterIndex(activeKey);
                int dir = newIdx > oldIdx ? 1 : -1;

                _activeTypeFilter = activeKey;
                _tabAll.IsActive = string.Equals(_activeTypeFilter, "All", StringComparison.OrdinalIgnoreCase);
                _tabUpscale.IsActive = string.Equals(_activeTypeFilter, _tab1FilterKey, StringComparison.OrdinalIgnoreCase);
                _tabFrameInterp.IsActive = string.Equals(_activeTypeFilter, _tab2FilterKey, StringComparison.OrdinalIgnoreCase);
                _tabRestoration.IsActive = !_isAudioCatalog && string.Equals(_activeTypeFilter, _tab3FilterKey, StringComparison.OrdinalIgnoreCase);

                _targetTabIndicatorX = tab.Left;
                _targetTabIndicatorW = tab.Width;
                StartTabAnimTimer();

                _scrollBar.Value = 0;
                RebuildCatalogUI();

                // Bring catalog content in with a smooth horizontal slide
                _slideOffsetX = dir * 32f;
                _contentContainer.Location = new Point((int)_slideOffsetX, 0);
                StartContentSlideTimer();
            }
        };
    }

    private void PaintSpotlightCard(object? sender, PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.Clear(HalloweenTheme.BgCard);

        var r = new Rectangle(0, 0, _spotlightCard.Width - 1, _spotlightCard.Height - 1);
        using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 8);
        using var bg = new SolidBrush(HalloweenTheme.BgDeep);
        g.FillPath(bg, path);
        using var pen = new Pen(HalloweenTheme.WitchPurpleDark, 1.2f);
        g.DrawPath(pen, path);

        string title = _activeSelectedModel != null ? _activeSelectedModel.DisplayName : "Model seçilmedi";
        string meta = _activeSelectedModel != null
            ? $"{_activeSelectedModel.ModelType} • {_activeSelectedModel.Architecture} • {_activeSelectedModel.Scale}"
            : "Listeden bir yapay zeka ağı seçin";

        int maxW = Math.Max(80, _spotlightCard.Width - _btnExpandAll.Width - 28);
        using var fTitle = new Font("Segoe UI", 8.75f, FontStyle.Bold);
        using var sf = new StringFormat { Trimming = StringTrimming.EllipsisCharacter, FormatFlags = StringFormatFlags.NoWrap };
        HalloweenTheme.DrawMixedText(g, $"🎯 {title}", fTitle, HalloweenTheme.Pumpkin, new RectangleF(10, 6, maxW, 18), StringAlignment.Near, StringAlignment.Center);

        using var fMeta = new Font("Segoe UI", 7.5f, FontStyle.Regular);
        using var brMeta = new SolidBrush(HalloweenTheme.TextSecondary);
        g.DrawString(meta, fMeta, brMeta, new RectangleF(12, 25, maxW, 16), sf);
    }

    private void HandleMouseWheelScroll(object? sender, MouseEventArgs e)
    {
        // Medium sensitivity (44px) lag-free, smooth scrolling
        int step = 44;
        _scrollBar.ScrollBySmooth(e.Delta > 0 ? -step : step);
    }

    private void ToggleExpandCollapseAll()
    {
        var visibleCats = GetFilteredModels()
            .Select(m => string.IsNullOrEmpty(m.Category) ? ModelCatalog.Categories[0] : m.Category)
            .Distinct()
            .ToList();

        bool anyExpanded = visibleCats.Any(c => !_collapsedCategories.Contains(c));
        if (anyExpanded)
        {
            foreach (var c in visibleCats) _collapsedCategories.Add(c);
            _btnExpandAll.ButtonText = "⊞ Tümünü Aç";
        }
        else
        {
            foreach (var c in visibleCats) _collapsedCategories.Remove(c);
            _btnExpandAll.ButtonText = "⊟ Daralt";
        }
        RebuildCatalogUI();
    }

    private void UpdateLayout()
    {
        if (Width < 200 || Height < 260) return;

        int contentX = LipWidth + BridgeLength + 14;
        int contentW = Width - contentX - 14;

        // 1. Top header & top-right custom .onnx button
        _lblTitle.Location = new Point(contentX, 12);
        _lblSubtitle.Location = new Point(contentX + 2, 36);
        _btnCustomTop.Location = new Point(contentX + contentW - _btnCustomTop.Width, 14);

        // 2. Model Type tabs (All / Upscale / Frame Interpolate)
        int tabsY = 60;
        int tabsH = 34;
        _typeTabsPanel.Location = new Point(contentX, tabsY);
        _typeTabsPanel.Size = new Size(contentW, tabsH);
        int innerW = contentW - 4;
        if (_isAudioCatalog)
        {
            _tabRestoration.Visible = false;
            int tabW = innerW / 3;
            _tabAll.Bounds = new Rectangle(2, 2, tabW, tabsH - 4);
            _tabUpscale.Bounds = new Rectangle(2 + tabW, 2, tabW, tabsH - 4);
            _tabFrameInterp.Bounds = new Rectangle(2 + tabW * 2, 2, innerW - tabW * 2, tabsH - 4);
        }
        else
        {
            _tabRestoration.Visible = true;
            int tabW = innerW / 4;
            _tabAll.Bounds = new Rectangle(2, 2, tabW, tabsH - 4);
            _tabUpscale.Bounds = new Rectangle(2 + tabW, 2, tabW, tabsH - 4);
            _tabFrameInterp.Bounds = new Rectangle(2 + tabW * 2, 2, tabW, tabsH - 4);
            _tabRestoration.Bounds = new Rectangle(2 + tabW * 3, 2, innerW - tabW * 3, tabsH - 4);
        }

        var curTab = string.Equals(_activeTypeFilter, _tab1FilterKey, StringComparison.OrdinalIgnoreCase) ? _tabUpscale
                   : string.Equals(_activeTypeFilter, _tab2FilterKey, StringComparison.OrdinalIgnoreCase) ? _tabFrameInterp
                   : (!_isAudioCatalog && string.Equals(_activeTypeFilter, _tab3FilterKey, StringComparison.OrdinalIgnoreCase)) ? _tabRestoration
                   : _tabAll;
        _targetTabIndicatorX = _tabIndicatorX = curTab.Left;
        _targetTabIndicatorW = _tabIndicatorW = curTab.Width;

        // 3. Spotlight card
        int spotY = tabsY + tabsH + 8;
        int spotH = 46;
        _spotlightCard.Location = new Point(contentX, spotY);
        _spotlightCard.Size = new Size(contentW, spotH);
        _btnExpandAll.Location = new Point(contentW - _btnExpandAll.Width - 8, (spotH - _btnExpandAll.Height) / 2);

        // 3.5 Arama kutusu
        int searchY = spotY + spotH + 6;
        int searchH = 30;
        _searchPanel.Bounds = new Rectangle(contentX, searchY, contentW, searchH);
        int clearW = 24;
        _btnClearSearch.Bounds = new Rectangle(contentW - clearW - 4, 2, clearW, searchH - 4);
        int boxH = _searchBox.PreferredHeight;
        int boxY = Math.Max(4, (searchH - boxH) / 2);
        _searchBox.Bounds = new Rectangle(30, boxY, Math.Max(60, contentW - 30 - clearW - 8), boxH);

        // 4. Bottom Confirm Model button (properly proportioned pumpkin PNG button)
        int btnH = 72;
        int btnY = Height - btnH - 10;
        _btnConfirm.Location = new Point(contentX, btnY);
        _btnConfirm.Size = new Size(contentW, btnH);

        // 5. Catalog Viewport & right scrollbar
        int viewTop = searchY + searchH + 6;
        int viewH = Math.Max(80, btnY - viewTop - 8);
        int scrollW = 10;
        int viewW = contentW - scrollW - 6;

        _viewportPanel.Location = new Point(contentX, viewTop);
        _viewportPanel.Size = new Size(viewW, viewH);
        _contentContainer.Width = viewW;

        _scrollBar.Location = new Point(contentX + contentW - scrollW, viewTop);
        _scrollBar.Size = new Size(scrollW, viewH);
    }

    protected override void OnSizeChanged(EventArgs e)
    {
        base.OnSizeChanged(e);
        if (_isSuppressingLayout) return;
        _isSuppressingLayout = true;
        UpdateLayout();
        UpdatePathAndRegion();
        if (_allModels.Count > 0)
            RebuildCatalogUI();
        _isSuppressingLayout = false;
    }

    private void UpdatePathAndRegion()
    {
        if (Width <= LipWidth + BridgeLength || Height <= CornerRadius * 2) return;

        _bgPath?.Dispose();
        _borderPath?.Dispose();

        _bgPath = new GraphicsPath();
        _borderPath = new GraphicsPath();

        float B = BridgeLength;
        float L = LipWidth + B;
        float R = CornerRadius;
        float W = Width;
        float H = Height;
        float Y1 = _connectorOffsetY;
        float Y2 = _connectorOffsetY + _connectorHeight;

        float maxF1 = Math.Max(2f, Y1 - R);
        float maxF2 = Math.Max(2f, H - R - Y2);
        float F = Math.Clamp(FilletRadius, 2f, Math.Min(maxF1, maxF2));

        // Outer body of the panel
        _bgPath.AddLine(L, Y1 - F, L, R);
        _bgPath.AddArc(L, 0, R * 2, R * 2, 180, 90);
        _bgPath.AddLine(L + R, 0, W - R, 0);
        _bgPath.AddArc(W - R * 2, 0, R * 2, R * 2, 270, 90);
        _bgPath.AddLine(W, R, W, H - R);
        _bgPath.AddArc(W - R * 2, H - R * 2, R * 2, R * 2, 0, 90);
        _bgPath.AddLine(W - R, H, L + R, H);
        _bgPath.AddArc(L, H - R * 2, R * 2, R * 2, 90, 90);
        _bgPath.AddLine(L, H - R, L, Y2 + F);

        // Bottom lip: curve starts from panel body and reaches point B (BridgeLength)
        _bgPath.AddBezier(L, Y2 + F, L, Y2 + F * 0.45f, B + LipWidth * 0.55f, Y2, B, Y2);
        // Straight bridge from point B to 0 (area seamlessly overlapping with combobox)
        _bgPath.AddLine(B, Y2, 0, Y2);
        _bgPath.AddLine(0, Y2, 0, Y1);
        _bgPath.AddLine(0, Y1, B, Y1);
        // Top lip: smoothly connects from point B to panel body point L
        _bgPath.AddBezier(B, Y1, B + LipWidth * 0.55f, Y1, L, Y1 - F * 0.45f, L, Y1 - F);
        _bgPath.CloseFigure();

        float half = BorderThickness / 2f;
        float bL = L + half;
        float bT = half;
        float bR = W - half;
        float bB = H - half;
        float bRad = Math.Max(2f, R - half);
        float yTop = Y1 + half;
        float yBot = Y2 - half;

        // Top edge: starts from -12px outside so start cap does not fade at the 0px seam (100% full thickness)
        _borderPath.AddLine(-12, yTop, B, yTop);
        _borderPath.AddBezier(B, yTop, B + LipWidth * 0.55f, yTop, bL, Y1 - F * 0.45f, bL, Y1 - F);
        _borderPath.AddLine(bL, Y1 - F, bL, bT + bRad);
        _borderPath.AddArc(bL, bT, bRad * 2, bRad * 2, 180, 90);
        _borderPath.AddLine(bL + bRad, bT, bR - bRad, bT);
        _borderPath.AddArc(bR - bRad * 2, bT, bRad * 2, bRad * 2, 270, 90);
        _borderPath.AddLine(bR, bT + bRad, bR, bB - bRad);
        _borderPath.AddArc(bR - bRad * 2, bB - bRad * 2, bRad * 2, bRad * 2, 0, 90);
        _borderPath.AddLine(bR - bRad, bB, bL + bRad, bB);
        _borderPath.AddArc(bL, bB - bRad * 2, bRad * 2, bRad * 2, 90, 90);
        _borderPath.AddLine(bL, bB - bRad, bL, Y2 + F);
        _borderPath.AddBezier(bL, Y2 + F, bL, Y2 + F * 0.45f, B + LipWidth * 0.55f, yBot, B, yBot);
        // Bottom edge: continues straight from point B to -12px outside
        _borderPath.AddLine(B, yBot, -12, yBot);

        this.Region = new Region(_bgPath);
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        if (_bgPath == null || _borderPath == null)
            UpdatePathAndRegion();

        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.PixelOffsetMode = PixelOffsetMode.Default;

        using var bgBrush = new SolidBrush(HalloweenTheme.BgCard);
        g.FillPath(bgBrush, _bgPath!);

        using var borderPen = new Pen(HalloweenTheme.BloodRedLight, BorderThickness)
        {
            LineJoin = LineJoin.Round,
            StartCap = LineCap.Flat,
            EndCap = LineCap.Flat
        };
        g.DrawPath(borderPen, _borderPath!);

        base.OnPaint(e);
    }

    public void SetModels(IEnumerable<ModelItem> models, ModelItem? selectedModel)
    {
        _allModels.Clear();
        _allModels.AddRange(models);
        _activeSelectedModel = selectedModel ?? _allModels.FirstOrDefault();

        bool isAudio = _allModels.Count > 0 && _allModels.All(ModelCatalog.IsAudioModel);
        if (isAudio != _isAudioCatalog)
        {
            _isAudioCatalog = isAudio;
            _activeTypeFilter = "All";
        }

        if (_isAudioCatalog)
        {
            _tab1FilterKey = "Audio Synthesis";
            _tab2FilterKey = "Audio Restoration";
            _tabUpscale.Tag = _tab1FilterKey;
            _tabFrameInterp.Tag = _tab2FilterKey;
            _tabRestoration.Visible = false;
            int synCount = _allModels.Count(m => m.ModelType == "Audio Synthesis");
            int resCount = _allModels.Count(m => m.ModelType == "Audio Restoration");
            _tabAll.TabText = $"🔍 Tümü ({_allModels.Count})";
            _tabUpscale.TabText = $"🎵 Sentez ({synCount})";
            _tabFrameInterp.TabText = $"🎙️ Restorasyon ({resCount})";
            _searchBox.PlaceholderText = "Ses modeli ara (AP-BWE, MossFormer, Hush, VoiceFixer...)";
            _lblSubtitle.Text = $"{_allModels.Count} ses yapay zeka ağı • Frekans sentezi & restorasyon";
        }
        else
        {
            _tab1FilterKey = "Upscale";
            _tab2FilterKey = "Frame Interpolate";
            _tab3FilterKey = "Restoration";
            _tabUpscale.Tag = _tab1FilterKey;
            _tabFrameInterp.Tag = _tab2FilterKey;
            _tabRestoration.Tag = _tab3FilterKey;
            _tabRestoration.Visible = true;
            int restCount = _allModels.Count(ModelCatalog.IsRestorationOrMattingModel);
            int fiCount = _allModels.Count(m => m.ModelType == "Frame Interpolate");
            int upCount = _allModels.Count(m => m.ModelType == "Upscale" && !ModelCatalog.IsRestorationOrMattingModel(m));
            _tabAll.TabText = $"🔍 Tümü ({_allModels.Count})";
            _tabUpscale.TabText = $"⚖️ Upscale ({upCount})";
            _tabFrameInterp.TabText = $"☁️ FPS ({fiCount})";
            _tabRestoration.TabText = $"🧹 Restorasyon ({restCount})";
            _searchBox.PlaceholderText = "Model ara (ad, 4x, BiRefNet, SCUNet, DAT...)";
            _lblSubtitle.Text = $"{_allModels.Count} yapay zeka ağı • Tür ve kullanım senaryosuna göre";
        }

        _tabAll.IsActive = string.Equals(_activeTypeFilter, "All", StringComparison.OrdinalIgnoreCase);
        _tabUpscale.IsActive = string.Equals(_activeTypeFilter, _tab1FilterKey, StringComparison.OrdinalIgnoreCase);
        _tabFrameInterp.IsActive = string.Equals(_activeTypeFilter, _tab2FilterKey, StringComparison.OrdinalIgnoreCase);
        _tabRestoration.IsActive = !_isAudioCatalog && string.Equals(_activeTypeFilter, _tab3FilterKey, StringComparison.OrdinalIgnoreCase);
        UpdateLayout();
        UpdateLayout();

        RebuildCatalogUI();
        _spotlightCard.Invalidate();
    }

    public void UpdateSelectedModel(ModelItem? selectedModel)
    {
        _activeSelectedModel = selectedModel;
        foreach (Control c in _contentContainer.Controls)
        {
            if (c is ModelCardControl card)
            {
                card.IsSelected = _activeSelectedModel != null &&
                    (string.Equals(card.Model.FullPath, _activeSelectedModel.FullPath, StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(card.Model.DisplayName, _activeSelectedModel.DisplayName, StringComparison.OrdinalIgnoreCase));
            }
        }
        _spotlightCard.Invalidate();
    }

    protected override void OnVisibleChanged(EventArgs e)
    {
        base.OnVisibleChanged(e);
        if (Visible)
        {
            if (!string.IsNullOrEmpty(_searchBox.Text))
                _searchBox.Clear();
            BeginInvoke(() =>
            {
                if (!IsDisposed && Visible && _searchBox.CanFocus)
                    _searchBox.Focus();
            });
        }
    }

    private void PaintSearchPanel(object? sender, PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.HighQuality;
        g.Clear(HalloweenTheme.BgCard);

        var r = new Rectangle(0, 0, _searchPanel.Width - 1, _searchPanel.Height - 1);
        using var path = HalloweenTheme.CreateRoundedRectanglePath(r, 8);
        using var bg = new SolidBrush(HalloweenTheme.BgDeep);
        g.FillPath(bg, path);
        using var borderPen = new Pen(_searchFocused ? HalloweenTheme.Pumpkin : HalloweenTheme.BorderDark, _searchFocused ? 1.3f : 1f);
        g.DrawPath(borderPen, path);

        // Left magnifying glass icon (vector, DPI-aware)
        Color iconColor = _searchFocused ? HalloweenTheme.Pumpkin : HalloweenTheme.TextDim;
        using var iconPen = new Pen(iconColor, 1.5f) { StartCap = LineCap.Round, EndCap = LineCap.Round };
        int cy = _searchPanel.Height / 2;
        g.DrawEllipse(iconPen, 10, cy - 5, 9, 9);
        g.DrawLine(iconPen, 18, cy + 3, 22, cy + 7);
    }

    private void HandleSearchBoxKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Escape)
        {
            if (!string.IsNullOrEmpty(_searchBox.Text))
                _searchBox.Clear();
            else
                CloseRequested?.Invoke(this, EventArgs.Empty);

            e.SuppressKeyPress = true;
            e.Handled = true;
        }
        else if (e.KeyCode == Keys.Enter)
        {
            var matches = GetFilteredModels().ToList();
            if (matches.Count == 1)
            {
                _activeSelectedModel = matches[0];
                UpdateSelectedModel(matches[0]);
                ModelSelected?.Invoke(this, matches[0]);
                CloseRequested?.Invoke(this, EventArgs.Empty);
            }
            else if (matches.Count > 1)
            {
                _activeSelectedModel = matches[0];
                UpdateSelectedModel(matches[0]);
            }
            e.SuppressKeyPress = true;
            e.Handled = true;
        }
    }

    private static bool MatchesSearchQuery(ModelItem model, string[] tokens)
    {
        string fileStem = string.IsNullOrEmpty(model.FullPath)
            ? string.Empty
            : Path.GetFileNameWithoutExtension(model.FullPath);

        foreach (string token in tokens)
        {
            bool hit = ContainsToken(model.DisplayName, token) ||
                       ContainsToken(model.Category, token) ||
                       ContainsToken(model.Description, token) ||
                       ContainsToken(model.Architecture, token) ||
                       ContainsToken(model.Scale, token) ||
                       ContainsToken(model.ModelType, token) ||
                       ContainsToken(model.TierBadge, token) ||
                       ContainsToken(fileStem, token);
            if (!hit)
                return false;
        }
        return true;
    }

    private static bool ContainsToken(string? text, string token) =>
        !string.IsNullOrEmpty(text) &&
        (text.IndexOf(token, StringComparison.OrdinalIgnoreCase) >= 0 ||
         text.IndexOf(token, StringComparison.CurrentCultureIgnoreCase) >= 0);

    private IEnumerable<ModelItem> GetFilteredModels()
    {
        IEnumerable<ModelItem> items = string.Equals(_activeTypeFilter, "All", StringComparison.OrdinalIgnoreCase)
            ? _allModels
            : string.Equals(_activeTypeFilter, "Restoration", StringComparison.OrdinalIgnoreCase)
                ? _allModels.Where(ModelCatalog.IsRestorationOrMattingModel)
                : string.Equals(_activeTypeFilter, "Upscale", StringComparison.OrdinalIgnoreCase)
                    ? _allModels.Where(m => string.Equals(m.ModelType, "Upscale", StringComparison.OrdinalIgnoreCase) && !ModelCatalog.IsRestorationOrMattingModel(m))
                    : _allModels.Where(m => string.Equals(m.ModelType, _activeTypeFilter, StringComparison.OrdinalIgnoreCase));

        if (!string.IsNullOrWhiteSpace(_searchQuery))
        {
            string[] tokens = _searchQuery.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (tokens.Length > 0)
                items = items.Where(m => MatchesSearchQuery(m, tokens));
        }

        return items;
    }

    private void RebuildCatalogUI()
    {
        _contentContainer.SuspendLayout();
        _contentContainer.Controls.Clear();

        int y = 0;
        int cardW = Math.Max(180, _viewportPanel.Width - 2);
        var filtered = GetFilteredModels().ToList();

        var grouped = filtered
            .GroupBy(m => string.IsNullOrEmpty(m.Category) ? ModelCatalog.Categories[0] : m.Category)
            .OrderBy(g =>
            {
                int idx = Array.IndexOf(ModelCatalog.Categories, g.Key);
                return idx >= 0 ? idx : 999;
            })
            .ToList();

        bool isSearching = !string.IsNullOrWhiteSpace(_searchQuery);
        bool anyExpanded = isSearching || grouped.Any(g => !_collapsedCategories.Contains(g.Key));
        _btnExpandAll.ButtonText = anyExpanded ? "⊟ Daralt" : "⊞ Tümünü Aç";

        if (grouped.Count == 0)
        {
            var emptyLabel = new Label
            {
                Text = "🔍 Arama kriterine uyan model bulunamadı.",
                ForeColor = HalloweenTheme.TextDim,
                BackColor = HalloweenTheme.BgCard,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Italic),
                TextAlign = ContentAlignment.MiddleCenter,
                Location = new Point(0, 12),
                Size = new Size(cardW, 72)
            };
            _contentContainer.Controls.Add(emptyLabel);
            y = 92;
        }

        foreach (var group in grouped)
        {
            string catName = group.Key;
            var catModels = group.ToList();
            bool isExpanded = isSearching || !_collapsedCategories.Contains(catName);

            var header = new CategoryHeaderControl(catName, catModels.Count, isExpanded)
            {
                Location = new Point(0, y),
                Width = cardW
            };

            header.HeaderClicked += (s, e) =>
            {
                if (header.IsExpanded)
                    _collapsedCategories.Remove(catName);
                else
                    _collapsedCategories.Add(catName);

                RebuildCatalogUI();
            };

            _contentContainer.Controls.Add(header);
            y += header.Height;

            if (isExpanded)
            {
                for (int i = 0; i < catModels.Count; i++)
                {
                    var model = catModels[i];
                    bool isLast = (i == catModels.Count - 1);
                    bool isSel = _activeSelectedModel != null &&
                        (string.Equals(model.FullPath, _activeSelectedModel.FullPath, StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(model.DisplayName, _activeSelectedModel.DisplayName, StringComparison.OrdinalIgnoreCase));

                    var card = new ModelCardControl(model, isSel, isLast)
                    {
                        Location = new Point(0, y),
                        Width = cardW
                    };

                    card.CardClicked += (s, e) =>
                    {
                        _activeSelectedModel = card.Model;
                        UpdateSelectedModel(card.Model);
                    };

                    card.CardDoubleClicked += (s, e) =>
                    {
                        _activeSelectedModel = card.Model;
                        UpdateSelectedModel(card.Model);
                        ModelSelected?.Invoke(this, card.Model);
                        CloseRequested?.Invoke(this, EventArgs.Empty);
                    };

                    _contentContainer.Controls.Add(card);
                    y += card.Height;
                }
            }

            y += 6;
        }

        _contentContainer.Height = Math.Max(y, _viewportPanel.Height);
        _contentContainer.ResumeLayout();

        _scrollBar.Minimum = 0;
        _scrollBar.Maximum = _contentContainer.Height;
        _scrollBar.LargeChange = _viewportPanel.Height;
        _scrollBar.Visible = _contentContainer.Height > _viewportPanel.Height;
        _scrollBar.Value = Math.Min(_scrollBar.Value, Math.Max(0, _scrollBar.Maximum - _scrollBar.LargeChange));
        _contentContainer.Location = new Point((int)Math.Round(_slideOffsetX), -_scrollBar.Value);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _tabAnimTimer?.Stop();
            _tabAnimTimer?.Dispose();
            _tabAnimTimer = null;
            _contentSlideTimer?.Stop();
            _contentSlideTimer?.Dispose();
            _contentSlideTimer = null;
            _bgPath?.Dispose();
            _borderPath?.Dispose();
        }
        base.Dispose(disposing);
    }
}

/// <summary>
/// Halloween-themed, unrounded (sharp/square) red box and green checkmark checkbox.
/// User request: "as checkbox, custom colored (red box green check like previous ones) with unrounded corners"
/// </summary>
public sealed class HalloweenCheckBox : Control
{
    private bool _checked;
    private bool _isHover;

    public event EventHandler? CheckedChanged;

    public bool Checked
    {
        get => _checked;
        set
        {
            if (_checked != value)
            {
                _checked = value;
                CheckedChanged?.Invoke(this, EventArgs.Empty);
                Invalidate();
            }
        }
    }

    public HalloweenCheckBox()
    {
        SetStyle(
            ControlStyles.UserPaint |
            ControlStyles.AllPaintingInWmPaint |
            ControlStyles.OptimizedDoubleBuffer |
            ControlStyles.ResizeRedraw |
            ControlStyles.SupportsTransparentBackColor, true);

        BackColor = Color.Transparent;
        ForeColor = HalloweenTheme.TextPrimary;
        Font = new Font("Segoe UI", 10f, FontStyle.Regular);
        Cursor = Cursors.Hand;
        Height = 28;
    }

    protected override void OnMouseEnter(EventArgs e)
    {
        base.OnMouseEnter(e);
        _isHover = true;
        Invalidate();
    }

    protected override void OnMouseLeave(EventArgs e)
    {
        base.OnMouseLeave(e);
        _isHover = false;
        Invalidate();
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        base.OnMouseDown(e);
        if (e.Button == MouseButtons.Left)
        {
            Checked = !Checked;
        }
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

        int boxSize = 18;
        int boxY = (Height - boxSize) / 2;
        var boxRect = new Rectangle(0, boxY, boxSize, boxSize);

        // Background box: Corners are strictly UNROUNDED (sharp rectangle)
        Color boxBg = _checked ? Color.FromArgb(42, 10, 16) : (_isHover ? Color.FromArgb(28, 12, 16) : Color.FromArgb(18, 12, 20));
        using (var brush = new SolidBrush(boxBg))
        {
            g.FillRectangle(brush, boxRect);
        }

        // Red outer border (sharp-cornered)
        Color borderColor = _isHover ? HalloweenTheme.BloodRedLight : HalloweenTheme.BloodRed;
        using (var pen = new Pen(borderColor, 1.8f))
        {
            g.DrawRectangle(pen, boxRect.X, boxRect.Y, boxRect.Width - 1, boxRect.Height - 1);
        }

        // Green Checkmark (bright zombie green checkmark drawn when Checked)
        if (_checked)
        {
            using var checkPen = new Pen(HalloweenTheme.ZombieGreen, 2.4f)
            {
                StartCap = LineCap.Round,
                EndCap = LineCap.Round,
                LineJoin = LineJoin.Round
            };

            // Checkmark coordinates
            var p1 = new PointF(boxRect.Left + 3.5f, boxRect.Top + 9.5f);
            var p2 = new PointF(boxRect.Left + 7.5f, boxRect.Top + 13.5f);
            var p3 = new PointF(boxRect.Left + 14.5f, boxRect.Top + 4.5f);

            g.DrawLines(checkPen, new[] { p1, p2, p3 });
        }

        // Text label
        if (!string.IsNullOrEmpty(Text))
        {
            var textRect = new Rectangle(boxSize + 10, 0, Width - (boxSize + 10), Height);
            var flags = TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak;
            Color textColor = Enabled ? (_isHover ? Color.White : ForeColor) : HalloweenTheme.TextSecondary;
            TextRenderer.DrawText(g, Text, Font, textRect, textColor, flags);
        }
    }
}

/// <summary>
/// Interactive preview canvas supporting single frame, video frame, and Before/After split screen (split slider),
/// offering wheel zoom (10%-1600%) and drag panning.
/// </summary>
public sealed class InteractiveComparisonBox : PictureBox
{
    private Image? _beforeImage;
    private float _splitRatio = 0.5f;
    private float _zoom = 1.0f;
    private PointF _panOffset = PointF.Empty;
    private bool _draggingSplit;

    public Image? BeforeImage
    {
        get => _beforeImage;
        set
        {
            _beforeImage = value;
            if (value == null) _splitRatio = 0.5f;
            Invalidate();
        }
    }

    public bool IsComparing => _beforeImage != null && Image != null && !ReferenceEquals(_beforeImage, Image);

    public InteractiveComparisonBox()
    {
        SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        DoubleBuffered = true;
    }

    public void ResetView()
    {
        _zoom = 1.0f;
        _panOffset = PointF.Empty;
        _splitRatio = 0.5f;
        Invalidate();
    }

    private void ClampPanToBounds()
    {
        if (Image == null || _zoom <= 1.001f || Width <= 2 || Height <= 2)
        {
            _panOffset = PointF.Empty;
            return;
        }

        float fitScale = Math.Min((float)Width / Image.Width, (float)Height / Image.Height);
        float drawW = Image.Width * fitScale * _zoom;
        float drawH = Image.Height * fitScale * _zoom;
        float maxPanX = Math.Max(0f, (drawW - Width) * 0.5f);
        float maxPanY = Math.Max(0f, (drawH - Height) * 0.5f);
        _panOffset = new PointF(
            Math.Clamp(_panOffset.X, -maxPanX, maxPanX),
            Math.Clamp(_panOffset.Y, -maxPanY, maxPanY));
    }

    protected override void OnMouseWheel(MouseEventArgs e)
    {
        base.OnMouseWheel(e);
        if (Image == null) return;

        float factor = e.Delta > 0 ? 1.18f : (1f / 1.18f);
        float oldZoom = _zoom;
        float newZoom = Math.Clamp(oldZoom * factor, 1.0f, 16.0f);
        if (Math.Abs(newZoom - oldZoom) < 0.001f)
        {
            if (newZoom <= 1.001f)
            {
                _panOffset = PointF.Empty;
                Invalidate();
            }
            return;
        }

        if (newZoom <= 1.001f)
        {
            _zoom = 1.0f;
            _panOffset = PointF.Empty;
        }
        else if (newZoom > oldZoom)
        {
            float centerX = Width * 0.5f;
            float centerY = Height * 0.5f;
            float relX = e.X - centerX - _panOffset.X;
            float relY = e.Y - centerY - _panOffset.Y;
            float ratio = newZoom / oldZoom;
            _panOffset = new PointF(
                _panOffset.X + relX * (1f - ratio),
                _panOffset.Y + relY * (1f - ratio));
            _zoom = newZoom;
            ClampPanToBounds();
        }
        else
        {
            // Smoothly return toward default center when zooming out and prevent overflow
            float t = (newZoom - 1.0f) / Math.Max(0.001f, oldZoom - 1.0f);
            _panOffset = new PointF(_panOffset.X * t, _panOffset.Y * t);
            _zoom = newZoom;
            ClampPanToBounds();
        }
        Invalidate();
    }

    protected override void OnMouseDown(MouseEventArgs e)
    {
        base.OnMouseDown(e);
        if (Image == null) return;

        if (e.Button == MouseButtons.Left && IsComparing)
        {
            int splitX = (int)Math.Round(Width * _splitRatio);
            if (Math.Abs(e.X - splitX) <= 14)
            {
                _draggingSplit = true;
                Cursor = Cursors.VSplit;
            }
        }
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        if (_draggingSplit)
        {
            _splitRatio = Math.Clamp(e.X / (float)Math.Max(1, Width), 0.02f, 0.98f);
            Invalidate();
            return;
        }

        if (IsComparing)
        {
            int splitX = (int)Math.Round(Width * _splitRatio);
            Cursor = Math.Abs(e.X - splitX) <= 10 ? Cursors.VSplit : Cursors.Default;
        }
        else if (Cursor != Cursors.Default)
        {
            Cursor = Cursors.Default;
        }
    }

    protected override void OnMouseUp(MouseEventArgs e)
    {
        base.OnMouseUp(e);
        _draggingSplit = false;
        Cursor = Cursors.Default;
    }

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        ClampPanToBounds();
    }

    protected override void OnDoubleClick(EventArgs e)
    {
        base.OnDoubleClick(e);
        ResetView();
    }

    protected override void OnPaint(PaintEventArgs pe)
    {
        var g = pe.Graphics;
        g.Clear(BackColor);

        if (Image == null || Width <= 2 || Height <= 2)
            return;

        float fitScale = Math.Min((float)Width / Image.Width, (float)Height / Image.Height);
        float drawW = Image.Width * fitScale * _zoom;
        float drawH = Image.Height * fitScale * _zoom;
        float drawX = (Width - drawW) * 0.5f + _panOffset.X;
        float drawY = (Height - drawH) * 0.5f + _panOffset.Y;
        var destRect = new RectangleF(drawX, drawY, drawW, drawH);

        g.InterpolationMode = (_zoom >= 3.0f || fitScale * _zoom >= 2.0f)
            ? InterpolationMode.NearestNeighbor
            : InterpolationMode.HighQualityBicubic;
        g.PixelOffsetMode = PixelOffsetMode.Half;

        if (!IsComparing || _beforeImage == null)
        {
            g.DrawImage(Image, destRect);
        }
        else
        {
            int splitX = (int)Math.Round(Width * _splitRatio);
            var oldClip = g.Clip;

            // Left side: Before
            g.SetClip(new Rectangle(0, 0, splitX, Height));
            g.DrawImage(_beforeImage, destRect);

            // Right side: After (AI)
            g.SetClip(new Rectangle(splitX, 0, Math.Max(0, Width - splitX), Height));
            g.DrawImage(Image, destRect);

            g.Clip = oldClip;

            // Divider line + handle
            using var linePen = new Pen(HalloweenTheme.Pumpkin, 2.2f);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.DrawLine(linePen, splitX, 0, splitX, Height);

            var knob = new Rectangle(splitX - 13, Height / 2 - 13, 26, 26);
            using var knobBg = new SolidBrush(HalloweenTheme.BgCard);
            g.FillEllipse(knobBg, knob);
            g.DrawEllipse(linePen, knob);
            TextRenderer.DrawText(g, "⇄", new Font("Segoe UI", 10f, FontStyle.Bold), knob, HalloweenTheme.PumpkinLight,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);

            DrawCornerBadge(g, "BEFORE", 12, 12, HalloweenTheme.BgCard, HalloweenTheme.TextSecondary);
            DrawCornerBadge(g, "AFTER (AI)", Math.Max(12, Width - 104), 12, HalloweenTheme.WitchPurpleDark, HalloweenTheme.ZombieGreen);
        }

        if (Math.Abs(_zoom - 1.0f) > 0.04f)
        {
            DrawCornerBadge(g, $"{(int)Math.Round(_zoom * 100)}%", 12, Math.Max(12, Height - 34), HalloweenTheme.BgCard, HalloweenTheme.PumpkinLight);
        }
    }

    private static void DrawCornerBadge(Graphics g, string text, int x, int y, Color bg, Color fg)
    {
        var rect = new Rectangle(x, y, Math.Max(68, text.Length * 9 + 18), 24);
        using var path = HalloweenTheme.CreateRoundedRectanglePath(rect, 6);
        using var br = new SolidBrush(Color.FromArgb(215, bg));
        g.FillPath(br, path);
        using var pen = new Pen(HalloweenTheme.BorderDark, 1f);
        g.DrawPath(pen, path);
        TextRenderer.DrawText(g, text, new Font("Segoe UI", 8f, FontStyle.Bold), rect, fg,
            TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
    }
}
