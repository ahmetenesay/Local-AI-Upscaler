using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Numerics;

namespace LocalAIUpscaler;

/// <summary>
/// High-precision audio DSP engine:
/// - Fast Mixed-Radix FFT/IFFT for 2^k, 3^a*5^b*2^c (320, 960, 1024, 2048, 4096, etc.) sizes
/// - COLA-normalized Hann window STFT / iSTFT (magnitude+phase and real+imag)
/// - Mel filterbank (80 / 128 / 160 / 256 bands)
/// - Peak normalization (-1 dBTP) + DC offset removal
/// - Halloween-themed waveform & FFT spectrum comparison visualizer for the right viewport
/// </summary>
public static class AudioDsp
{
    public readonly record struct StftData(
        int NumFrames,
        int NumBins,
        int FftSize,
        int HopSize,
        float[] Real,
        float[] Imag);

    public static float[] CreatePeriodicHannWindow(int n)
    {
        float[] win = new float[n];
        double scale = (2.0 * Math.PI) / n;
        for (int i = 0; i < n; i++)
            win[i] = (float)(0.5 * (1.0 - Math.Cos(scale * i)));
        return win;
    }

    public static float[] CreateSymmetricHannWindow(int n)
    {
        float[] win = new float[n];
        if (n <= 1) { if (n == 1) win[0] = 1f; return win; }
        double scale = (2.0 * Math.PI) / (n - 1);
        for (int i = 0; i < n; i++)
            win[i] = (float)(0.5 * (1.0 - Math.Cos(scale * i)));
        return win;
    }

    public static bool IsPowerOfTwo(int n) => n > 0 && (n & (n - 1)) == 0;

    /// <summary>
    /// Computes in-place forward or inverse FFT on a complex [N] array.
    /// Uses direct Radix-2 Cooley-Tukey for powers of 2, and Mixed-Radix (2/3/5) for composite sizes like 960/320.
    /// On inverse FFT (inverse == true), output is automatically scaled by 1/N.
    /// </summary>
    public static void TransformComplex(double[] real, double[] imag, bool inverse)
    {
        int n = real.Length;
        if (n <= 1) return;

        if (IsPowerOfTwo(n))
            Radix2Transform(real, imag, inverse);
        else
            MixedRadixTransform(real, imag, inverse);

        if (inverse)
        {
            double invN = 1.0 / n;
            for (int i = 0; i < n; i++)
            {
                real[i] *= invN;
                imag[i] *= invN;
            }
        }
    }

    private static void Radix2Transform(double[] real, double[] imag, bool inverse)
    {
        int n = real.Length;
        int j = 0;
        for (int i = 0; i < n; i++)
        {
            if (i < j)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imag[i], imag[j]) = (imag[j], imag[i]);
            }
            int bit = n >> 1;
            while (bit > 0 && (j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
        }

        double sign = inverse ? 1.0 : -1.0;
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            double angle = sign * 2.0 * Math.PI / len;
            double wStepR = Math.Cos(angle);
            double wStepI = Math.Sin(angle);

            for (int start = 0; start < n; start += len)
            {
                double wr = 1.0;
                double wi = 0.0;
                for (int k = 0; k < half; k++)
                {
                    int even = start + k;
                    int odd = even + half;
                    double tr = wr * real[odd] - wi * imag[odd];
                    double ti = wr * imag[odd] + wi * real[odd];

                    real[odd] = real[even] - tr;
                    imag[odd] = imag[even] - ti;
                    real[even] += tr;
                    imag[even] += ti;

                    double nextWr = wr * wStepR - wi * wStepI;
                    wi = wr * wStepI + wi * wStepR;
                    wr = nextWr;
                }
            }
        }
    }

    private static void MixedRadixTransform(double[] real, double[] imag, bool inverse)
    {
        int n = real.Length;
        int radix = ChooseRadix(n);
        if (radix == n)
        {
            // Direct DFT for small prime factor
            double[] outR = new double[n];
            double[] outI = new double[n];
            double sign = inverse ? 1.0 : -1.0;
            for (int k = 0; k < n; k++)
            {
                double sumR = 0.0, sumI = 0.0;
                double baseAng = sign * 2.0 * Math.PI * k / n;
                for (int m = 0; m < n; m++)
                {
                    double ang = baseAng * m;
                    double c = Math.Cos(ang);
                    double s = Math.Sin(ang);
                    sumR += real[m] * c - imag[m] * s;
                    sumI += real[m] * s + imag[m] * c;
                }
                outR[k] = sumR;
                outI[k] = sumI;
            }
            Array.Copy(outR, real, n);
            Array.Copy(outI, imag, n);
            return;
        }

        int mLen = n / radix;
        double[][] subR = new double[radix][];
        double[][] subI = new double[radix][];
        for (int r = 0; r < radix; r++)
        {
            subR[r] = new double[mLen];
            subI[r] = new double[mLen];
            for (int j = 0; j < mLen; j++)
            {
                subR[r][j] = real[j * radix + r];
                subI[r][j] = imag[j * radix + r];
            }

            if (IsPowerOfTwo(mLen))
                Radix2Transform(subR[r], subI[r], inverse);
            else
                MixedRadixTransform(subR[r], subI[r], inverse);
        }

        double signGlobal = inverse ? 1.0 : -1.0;
        for (int k = 0; k < n; k++)
        {
            int kModM = k % mLen;
            double sumR = 0.0;
            double sumI = 0.0;
            for (int r = 0; r < radix; r++)
            {
                double ang = signGlobal * 2.0 * Math.PI * (k * r) / n;
                double c = Math.Cos(ang);
                double s = Math.Sin(ang);
                double sr = subR[r][kModM];
                double si = subI[r][kModM];
                sumR += sr * c - si * s;
                sumI += sr * s + si * c;
            }
            real[k] = sumR;
            imag[k] = sumI;
        }
    }

    private static int ChooseRadix(int n)
    {
        if (n % 2 == 0) return 2;
        if (n % 3 == 0) return 3;
        if (n % 5 == 0) return 5;
        for (int d = 7; d * d <= n; d += 2)
            if (n % d == 0) return d;
        return n;
    }

    public static StftData ComputeStft(float[] signal, int fftSize, int hopSize, bool centerPad = true, float[]? customWindow = null)
    {
        float[] window = customWindow ?? CreatePeriodicHannWindow(fftSize);
        int pad = centerPad ? fftSize / 2 : 0;
        int paddedLen = signal.Length + 2 * pad;
        if (paddedLen < fftSize)
            paddedLen = fftSize;

        float[] padded = new float[paddedLen];
        Array.Copy(signal, 0, padded, pad, signal.Length);

        // Prevent start/end click with reflect padding
        for (int i = 0; i < pad && i < signal.Length; i++)
        {
            int srcIdx = Math.Min(signal.Length - 1, pad - i);
            padded[i] = signal[srcIdx];
        }

        int numFrames = Math.Max(1, ((paddedLen - fftSize) / hopSize) + 1);
        int bins = fftSize / 2 + 1;
        float[] outReal = new float[numFrames * bins];
        float[] outImag = new float[numFrames * bins];

        Parallel.For(0, numFrames, CpuTopologyScheduler.EngineParallelOptions, frame =>
        {
            double[] r = new double[fftSize];
            double[] im = new double[fftSize];
            int offset = frame * hopSize;
            for (int n = 0; n < fftSize && offset + n < padded.Length; n++)
                r[n] = padded[offset + n] * window[n];

            TransformComplex(r, im, inverse: false);
            int row = frame * bins;
            for (int b = 0; b < bins; b++)
            {
                outReal[row + b] = (float)r[b];
                outImag[row + b] = (float)im[b];
            }
        });

        return new StftData(numFrames, bins, fftSize, hopSize, outReal, outImag);
    }

    public static float[] ComputeIstft(
        float[] real,
        float[] imag,
        int numFrames,
        int fftSize,
        int hopSize,
        int? targetLength = null,
        bool centerPad = true,
        float[]? customWindow = null)
    {
        float[] window = customWindow ?? CreatePeriodicHannWindow(fftSize);
        int bins = fftSize / 2 + 1;
        int totalLen = (numFrames - 1) * hopSize + fftSize;
        double[] acc = new double[totalLen];
        double[] norm = new double[totalLen];

        double[] frameTime = new double[numFrames * fftSize];
        Parallel.For(0, numFrames, CpuTopologyScheduler.EngineParallelOptions, frame =>
        {
            double[] r = new double[fftSize];
            double[] im = new double[fftSize];
            int row = frame * bins;
            r[0] = real[row];
            im[0] = imag[row];

            int nyq = fftSize / 2;
            for (int b = 1; b < nyq; b++)
            {
                double vr = real[row + b];
                double vi = imag[row + b];
                r[b] = vr;
                im[b] = vi;
                r[fftSize - b] = vr;
                im[fftSize - b] = -vi;
            }
            if ((fftSize & 1) == 0)
            {
                r[nyq] = real[row + nyq];
                im[nyq] = imag[row + nyq];
            }

            TransformComplex(r, im, inverse: true);
            int dstBase = frame * fftSize;
            for (int n = 0; n < fftSize; n++)
                frameTime[dstBase + n] = r[n];
        });

        for (int frame = 0; frame < numFrames; frame++)
        {
            int offset = frame * hopSize;
            int srcBase = frame * fftSize;
            for (int n = 0; n < fftSize; n++)
            {
                double w = window[n];
                acc[offset + n] += frameTime[srcBase + n] * w;
                norm[offset + n] += w * w;
            }
        }

        int pad = centerPad ? fftSize / 2 : 0;
        int outLen = targetLength ?? Math.Max(1, totalLen - 2 * pad);
        float[] result = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            int idx = i + pad;
            if (idx >= totalLen) break;
            double d = norm[idx];
            result[i] = d > 1e-8 ? (float)(acc[idx] / d) : (float)acc[idx];
        }

        return result;
    }

    public static float[,] BuildMelFilterbank(int sampleRate, int fftSize, int nMels, float fMin = 0f, float? fMax = null, bool slaneyNorm = true)
    {
        float nyquist = sampleRate * 0.5f;
        float maxFreq = fMax.HasValue ? Math.Min(fMax.Value, nyquist) : nyquist;
        int nBins = fftSize / 2 + 1;
        float[,] fb = new float[nMels, nBins];

        static double HzToMel(double hz) => 2595.0 * Math.Log10(1.0 + hz / 700.0);
        static double MelToHz(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);

        double melMin = HzToMel(fMin);
        double melMax = HzToMel(maxFreq);
        double[] melPoints = new double[nMels + 2];
        double[] hzPoints = new double[nMels + 2];

        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = melMin + (melMax - melMin) * i / (nMels + 1);
            hzPoints[i] = MelToHz(melPoints[i]);
        }

        for (int m = 0; m < nMels; m++)
        {
            double fLeft = hzPoints[m];
            double fCenter = hzPoints[m + 1];
            double fRight = hzPoints[m + 2];
            double enorm = slaneyNorm && (fRight > fLeft) ? 2.0 / (fRight - fLeft) : 1.0;

            for (int k = 0; k < nBins; k++)
            {
                double freq = (double)k * sampleRate / fftSize;
                double w = 0.0;
                if (freq >= fLeft && freq <= fCenter && fCenter > fLeft)
                    w = (freq - fLeft) / (fCenter - fLeft);
                else if (freq > fCenter && freq <= fRight && fRight > fCenter)
                    w = (fRight - freq) / (fRight - fCenter);

                fb[m, k] = (float)(w * enorm);
            }
        }

        return fb;
    }

    /// <summary>
    /// Scales multi-channel audio signals without distortion to the specified dBTP limit and zeroes DC offset.
    /// </summary>
    public static void RemoveDcAndNormalizePeak(float[][] channels, float targetPeakLinear = 0.89125f)
    {
        double globalPeak = 0.0;
        for (int c = 0; c < channels.Length; c++)
        {
            float[] ch = channels[c];
            if (ch.Length == 0) continue;

            double sum = 0.0;
            for (int i = 0; i < ch.Length; i++) sum += ch[i];
            float mean = (float)(sum / ch.Length);

            for (int i = 0; i < ch.Length; i++)
            {
                float v = ch[i] - mean;
                if (!float.IsFinite(v)) v = 0f;
                ch[i] = v;
                double av = Math.Abs(v);
                if (av > globalPeak) globalPeak = av;
            }
        }

        if (globalPeak > 1e-6 && (globalPeak > targetPeakLinear || globalPeak < targetPeakLinear * 0.92))
        {
            float gain = (float)(targetPeakLinear / globalPeak);
            for (int c = 0; c < channels.Length; c++)
                SimdMatrix.ScaleAndClamp(channels[c], gain, -0.999f, 0.999f);
        }
    }

    public static float ComputeRms(float[] mono) => SimdMatrix.ComputeRms(mono);

    /// <summary>
    /// Mixes channels down to a single mono signal average.
    /// </summary>
    public static float[] MixToMono(float[][] channels)
    {
        if (channels.Length == 0) return Array.Empty<float>();
        if (channels.Length == 1) return (float[])channels[0].Clone();

        int len = channels.Min(c => c.Length);
        float[] mono = new float[len];
        float inv = 1f / channels.Length;
        for (int i = 0; i < len; i++)
        {
            float sum = 0f;
            for (int c = 0; c < channels.Length; c++)
                sum += channels[c][i];
            mono[i] = sum * inv;
        }
        return mono;
    }

    /// <summary>
    /// Generates a Halloween-themed waveform + 0..Nyquist power spectrum image for the right preview canvas.
    /// Optionally overlays a Before/After spectrum comparison curve.
    /// </summary>
    public static Bitmap RenderSpectrumBitmap(
        float[] primaryMono,
        int primarySampleRate,
        string title,
        string subtitle,
        float[]? comparisonBeforeMono = null,
        int comparisonBeforeSampleRate = 0,
        int width = 1280,
        int height = 720)
    {
        var bmp = new Bitmap(width, height, System.Drawing.Imaging.PixelFormat.Format32bppArgb);
        using var g = Graphics.FromImage(bmp);
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
        g.Clear(HalloweenTheme.BgDeep);

        // Top header card
        var headerRect = new Rectangle(24, 20, width - 48, 68);
        using (var path = HalloweenTheme.CreateRoundedRectanglePath(headerRect, 12))
        using (var br = new SolidBrush(HalloweenTheme.BgCard))
        using (var pen = new Pen(HalloweenTheme.BorderDark, 1.5f))
        {
            g.FillPath(br, path);
            g.DrawPath(pen, path);
        }

        using (var fTitle = new Font("Segoe UI", 13.5f, FontStyle.Bold))
        using (var fSub = new Font("Segoe UI", 9.5f, FontStyle.Regular))
        {
            HalloweenTheme.DrawMixedText(g, title, fTitle, HalloweenTheme.PumpkinLight, new RectangleF(40, 26, width - 80, 28), StringAlignment.Near, StringAlignment.Center);
            TextRenderer.DrawText(g, subtitle, fSub, new Rectangle(40, 54, width - 80, 24), HalloweenTheme.TextSecondary, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis);
        }

        // 1. Waveform Panel
        var waveRect = new Rectangle(24, 104, width - 48, (height - 150) * 42 / 100);
        using (var path = HalloweenTheme.CreateRoundedRectanglePath(waveRect, 12))
        using (var br = new SolidBrush(HalloweenTheme.BgPanel))
        using (var pen = new Pen(HalloweenTheme.BorderDark, 1.2f))
        {
            g.FillPath(br, path);
            g.DrawPath(pen, path);
        }

        int midY = waveRect.Top + waveRect.Height / 2;
        using (var axisPen = new Pen(Color.FromArgb(70, HalloweenTheme.TextDim), 1f))
            g.DrawLine(axisPen, waveRect.Left + 12, midY, waveRect.Right - 12, midY);

        if (primaryMono.Length > 0)
        {
            int drawW = waveRect.Width - 28;
            int halfH = (waveRect.Height - 28) / 2;
            int step = Math.Max(1, primaryMono.Length / Math.Max(1, drawW));
            using var wavePen = new Pen(comparisonBeforeMono != null ? HalloweenTheme.ZombieGreen : HalloweenTheme.Pumpkin, 1.4f);

            for (int x = 0; x < drawW; x++)
            {
                int start = (int)((long)x * primaryMono.Length / drawW);
                int end = Math.Min(primaryMono.Length, start + step);
                float maxAbs = 0f;
                for (int k = start; k < end; k++)
                {
                    float v = Math.Abs(primaryMono[k]);
                    if (v > maxAbs) maxAbs = v;
                }
                int barH = Math.Max(1, (int)(Math.Clamp(maxAbs, 0f, 1f) * halfH));
                int px = waveRect.Left + 14 + x;
                g.DrawLine(wavePen, px, midY - barH, px, midY + barH);
            }
        }
        using (var fTag = new Font("Segoe UI", 8.5f, FontStyle.Bold))
            TextRenderer.DrawText(g, "🌊 Dalga Formu (Waveform)", fTag, new Rectangle(waveRect.Left + 14, waveRect.Top + 6, 260, 20), HalloweenTheme.TextSecondary, TextFormatFlags.Left);

        // 2. Frequency Spectrum Panel (0 Hz -> Nyquist)
        int specTop = waveRect.Bottom + 14;
        var specRect = new Rectangle(24, specTop, width - 48, height - specTop - 22);
        using (var path = HalloweenTheme.CreateRoundedRectanglePath(specRect, 12))
        using (var br = new SolidBrush(HalloweenTheme.BgPanel))
        using (var pen = new Pen(HalloweenTheme.BorderDark, 1.2f))
        {
            g.FillPath(br, path);
            g.DrawPath(pen, path);
        }

        const int fftN = 2048;
        float maxDisplayFreq = Math.Max(24000f, Math.Max(primarySampleRate, comparisonBeforeSampleRate) * 0.5f);
        float[] primarySpectrum = ComputeAverageMagnitudeDb(primaryMono, primarySampleRate, fftN, maxDisplayFreq, 240);
        float[]? beforeSpectrum = comparisonBeforeMono != null && comparisonBeforeSampleRate > 0
            ? ComputeAverageMagnitudeDb(comparisonBeforeMono, comparisonBeforeSampleRate, fftN, maxDisplayFreq, 240)
            : null;

        int plotL = specRect.Left + 44;
        int plotR = specRect.Right - 20;
        int plotT = specRect.Top + 30;
        int plotB = specRect.Bottom - 28;
        int plotW = Math.Max(40, plotR - plotL);
        int plotH = Math.Max(40, plotB - plotT);

        // Grid and frequency markers (8k, 16k MP3 cutoff, 24k 48kHz, 48k 96kHz)
        using var gridPen = new Pen(Color.FromArgb(45, HalloweenTheme.TextDim), 1f) { DashStyle = DashStyle.Dot };
        using var fAxis = new Font("Segoe UI", 8f, FontStyle.Regular);
        float[] freqMarks = maxDisplayFreq >= 45000f
            ? new[] { 4000f, 8000f, 16000f, 24000f, 36000f, 48000f }
            : new[] { 4000f, 8000f, 12000f, 16000f, 20000f, 24000f };

        foreach (float fMark in freqMarks)
        {
            if (fMark > maxDisplayFreq) continue;
            float px = plotL + (fMark / maxDisplayFreq) * plotW;
            g.DrawLine(gridPen, px, plotT, px, plotB);
            string lbl = $"{fMark / 1000f:0.#} kHz";
            TextRenderer.DrawText(g, lbl, fAxis, new Rectangle((int)px - 26, plotB + 4, 52, 18),
                Math.Abs(fMark - 16000f) < 100 ? HalloweenTheme.PumpkinLight : HalloweenTheme.TextDim,
                TextFormatFlags.HorizontalCenter);
        }

        if (beforeSpectrum != null)
            DrawSpectrumCurve(g, beforeSpectrum, plotL, plotT, plotW, plotH, HalloweenTheme.TextSecondary, fillAlpha: 45, dash: DashStyle.Dash);

        Color activeSpecColor = comparisonBeforeMono != null ? HalloweenTheme.ZombieGreen : HalloweenTheme.PurpleViolin;
        DrawSpectrumCurve(g, primarySpectrum, plotL, plotT, plotW, plotH, activeSpecColor, fillAlpha: 95, dash: DashStyle.Solid);

        using (var fTag = new Font("Segoe UI", 8.5f, FontStyle.Bold))
        {
            string specLabel = beforeSpectrum != null
                ? $"📊 Güç Spektrumu (Kesikli: Kaynak | Yeşil: Yapay Zeka 0–{maxDisplayFreq / 1000f:0.#} kHz)"
                : $"📊 Güç Spektrumu (0–{maxDisplayFreq / 1000f:0.#} kHz)";
            TextRenderer.DrawText(g, specLabel, fTag, new Rectangle(specRect.Left + 14, specRect.Top + 6, specRect.Width - 28, 22), HalloweenTheme.TextSecondary, TextFormatFlags.Left);
        }

        return bmp;
    }

    private static float[] ComputeAverageMagnitudeDb(float[] mono, int sampleRate, int fftN, float maxDisplayFreq, int outPoints)
    {
        float[] db = new float[outPoints];
        Array.Fill(db, -110f);
        if (mono.Length == 0 || sampleRate <= 0) return db;

        var win = CreatePeriodicHannWindow(fftN);
        int bins = fftN / 2 + 1;
        double[] avgPower = new double[bins];
        int framesToSample = Math.Min(24, Math.Max(1, mono.Length / fftN));
        int stride = Math.Max(1, Math.Max(1, mono.Length - fftN) / Math.Max(1, framesToSample));

        double[] re = new double[fftN];
        double[] im = new double[fftN];
        int actualFrames = 0;

        for (int f = 0; f < framesToSample; f++)
        {
            int start = Math.Min(Math.Max(0, mono.Length - fftN), f * stride);
            Array.Clear(re);
            Array.Clear(im);
            for (int i = 0; i < fftN && start + i < mono.Length; i++)
                re[i] = mono[start + i] * win[i];

            TransformComplex(re, im, inverse: false);
            for (int b = 0; b < bins; b++)
                avgPower[b] += re[b] * re[b] + im[b] * im[b];
            actualFrames++;
        }

        if (actualFrames > 0)
        {
            double norm = 1.0 / (actualFrames * fftN * fftN * 0.25);
            for (int p = 0; p < outPoints; p++)
            {
                float targetHz = (p / (float)(outPoints - 1)) * maxDisplayFreq;
                if (targetHz > sampleRate * 0.5f)
                {
                    db[p] = -110f;
                    continue;
                }
                double binExact = targetHz * fftN / sampleRate;
                int b0 = Math.Clamp((int)Math.Floor(binExact), 0, bins - 1);
                int b1 = Math.Clamp(b0 + 1, 0, bins - 1);
                double t = binExact - b0;
                double pwr = (avgPower[b0] * (1.0 - t) + avgPower[b1] * t) * norm;
                db[p] = (float)Math.Clamp(10.0 * Math.Log10(Math.Max(1e-11, pwr)), -110.0, 0.0);
            }
        }

        return db;
    }

    private static void DrawSpectrumCurve(Graphics g, float[] dbValues, int left, int top, int width, int height, Color color, int fillAlpha, DashStyle dash)
    {
        var pts = new PointF[dbValues.Length];
        for (int i = 0; i < dbValues.Length; i++)
        {
            float x = left + (i / (float)(dbValues.Length - 1)) * width;
            float normY = Math.Clamp((dbValues[i] + 100f) / 100f, 0f, 1f);
            float y = top + (1f - normY) * height;
            pts[i] = new PointF(x, y);
        }

        if (fillAlpha > 0)
        {
            using var poly = new GraphicsPath();
            poly.AddLine(left, top + height, pts[0].X, pts[0].Y);
            poly.AddLines(pts);
            poly.AddLine(pts[^1].X, pts[^1].Y, left + width, top + height);
            poly.CloseFigure();
            using var fill = new SolidBrush(Color.FromArgb(fillAlpha, color));
            g.FillPath(fill, poly);
        }

        using var pen = new Pen(color, dash == DashStyle.Solid ? 2.2f : 1.6f) { DashStyle = dash };
        g.DrawLines(pen, pts);
    }
}
