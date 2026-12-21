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

    /// <summary>
    /// Creates a zero-padded periodic Hann window of length <paramref name="winSize"/> centered inside
    /// an <paramref name="fftSize"/>-sample FFT frame (matches PyTorch torch.stft(n_fft, hop_length, win_length)).
    /// </summary>
    public static float[] CreateZeroPaddedPeriodicHannWindow(int fftSize, int winSize)
    {
        if (winSize <= 0 || winSize >= fftSize)
            return CreatePeriodicHannWindow(fftSize);

        float[] win = new float[fftSize];
        int leftPad = (fftSize - winSize) / 2;
        double scale = (2.0 * Math.PI) / winSize;
        for (int i = 0; i < winSize; i++)
            win[leftPad + i] = (float)(0.5 * (1.0 - Math.Cos(scale * i)));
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

        // Prevent start/end click with symmetric reflect padding
        for (int i = 0; i < pad && i < signal.Length; i++)
        {
            int srcIdx = Math.Min(signal.Length - 1, pad - i);
            padded[i] = signal[srcIdx];
        }
        for (int i = 0; i < pad && (pad + signal.Length + i) < paddedLen; i++)
        {
            int srcIdx = Math.Max(0, signal.Length - 2 - i);
            padded[pad + signal.Length + i] = signal[srcIdx];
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

    public static float[,] BuildMelFilterbank(int sampleRate, int fftSize, int nMels, float fMin = 0f, float? fMax = null, bool slaneyNorm = true, bool useSlaneyScale = true)
    {
        float nyquist = sampleRate * 0.5f;
        float maxFreq = fMax.HasValue ? Math.Min(fMax.Value, nyquist) : nyquist;
        int nBins = fftSize / 2 + 1;
        float[,] fb = new float[nMels, nBins];

        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = minLogHz / fSp;
        double logStep = Math.Log(6.4) / 27.0;

        double HzToMel(double hz) => useSlaneyScale
            ? (hz >= minLogHz ? minLogMel + Math.Log(hz / minLogHz) / logStep : hz / fSp)
            : (2595.0 * Math.Log10(1.0 + hz / 700.0));

        double MelToHz(double mel) => useSlaneyScale
            ? (mel >= minLogMel ? minLogHz * Math.Exp(logStep * (mel - minLogMel)) : mel * fSp)
            : (700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0));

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

        if (globalPeak > 1e-4 && (globalPeak > targetPeakLinear || globalPeak < targetPeakLinear * 0.92))
        {
            float gain = Math.Clamp((float)(targetPeakLinear / globalPeak), 0.1f, 3.0f);
            for (int c = 0; c < channels.Length; c++)
                SimdMatrix.ScaleAndClamp(channels[c], gain, -0.999f, 0.999f);
        }
    }

    /// <summary>
    /// Band-limited windowed-sinc resampler for matching model-native sample rates (e.g., 48k <-> 16k or 44.1k).
    /// </summary>
    public static float[] ResampleMono(float[] input, int srcRate, int dstRate, int? targetLength = null)
    {
        if (input.Length == 0)
            return targetLength.HasValue ? new float[targetLength.Value] : Array.Empty<float>();

        if (srcRate == dstRate && (!targetLength.HasValue || targetLength.Value == input.Length))
            return (float[])input.Clone();

        double ratio = (double)dstRate / srcRate;
        int outLen = targetLength ?? Math.Max(1, (int)Math.Round(input.Length * ratio));
        float[] output = new float[outLen];

        const int halfWidth = 16;
        double cutoff = Math.Min(1.0, ratio) * 0.95;
        double filterRadius = halfWidth / Math.Min(1.0, ratio);

        Action<int> computeSample = i =>
        {
            double srcPos = i / ratio;
            int left = Math.Max(0, (int)Math.Ceiling(srcPos - filterRadius));
            int right = Math.Min(input.Length - 1, (int)Math.Floor(srcPos + filterRadius));
            double sum = 0.0;
            double weightSum = 0.0;

            for (int j = left; j <= right; j++)
            {
                double dx = srcPos - j;
                double x = dx * cutoff;
                double sinc = Math.Abs(x) < 1e-9 ? 1.0 : Math.Sin(Math.PI * x) / (Math.PI * x);
                double u = dx / filterRadius;
                double win = 0.5 * (1.0 + Math.Cos(Math.PI * u));
                double w = sinc * win;
                sum += input[j] * w;
                weightSum += w;
            }

            output[i] = weightSum > 1e-9 ? (float)(sum / weightSum) : 0f;
        };

        if (outLen >= 16384)
            Parallel.For(0, outLen, computeSample);
        else
            for (int i = 0; i < outLen; i++) computeSample(i);

        return output;
    }

    public static float ComputeRms(float[] mono) => SimdMatrix.ComputeRms(mono);

    /// <summary>
    /// Automatically detects the natural spectral brickwall cutoff frequency (Hz) of a lossy/band-limited audio track
    /// by scanning down from <paramref name="maxCutoffHz"/> until active energy rises above -52 dB relative to the
    /// 300–3500 Hz baseband reference.
    /// </summary>
    public static float DetectSpectralCutoffHz(
        float[] mono,
        int sampleRate,
        float minCutoffHz = 3500f,
        float maxCutoffHz = 18500f)
    {
        if (mono.Length < 2048 || sampleRate < 16000)
            return Math.Clamp(12000f, minCutoffHz, sampleRate * 0.45f);

        const int nFft = 2048;
        const int hop = 1024;
        int bins = nFft / 2 + 1;
        var stft = ComputeStft(mono, nFft, hop, centerPad: true);
        if (stft.NumFrames <= 0)
            return Math.Clamp(12000f, minCutoffHz, maxCutoffHz);

        double[] avgPower = new double[bins];
        int frameStep = Math.Max(1, stft.NumFrames / 128);
        int usedFrames = 0;
        for (int f = 0; f < stft.NumFrames; f += frameStep)
        {
            int row = f * bins;
            for (int b = 0; b < bins; b++)
            {
                double re = stft.Real[row + b];
                double im = stft.Imag[row + b];
                avgPower[b] += re * re + im * im;
            }
            usedFrames++;
        }

        if (usedFrames == 0)
            return Math.Clamp(12000f, minCutoffHz, maxCutoffHz);

        for (int b = 0; b < bins; b++)
            avgPower[b] /= usedFrames;

        float hzPerBin = (float)sampleRate / nFft;
        int refLo = Math.Clamp((int)(300f / hzPerBin), 1, bins - 2);
        int refHi = Math.Clamp((int)(3500f / hzPerBin), refLo + 1, bins - 1);
        double refSum = 0.0;
        double refPeak = 0.0;
        for (int b = refLo; b <= refHi; b++)
        {
            refSum += avgPower[b];
            if (avgPower[b] > refPeak) refPeak = avgPower[b];
        }
        double refMean = refSum / Math.Max(1, refHi - refLo + 1);
        double refPower = Math.Max(refMean, refPeak * 0.25);

        if (refPower <= 1e-12)
            return Math.Clamp(12000f, minCutoffHz, maxCutoffHz);

        // -45 dB threshold relative to active baseband energy (rejects Hann window sidelobes)
        double threshold = refPower * 3.16e-5;
        int minBin = Math.Clamp((int)(minCutoffHz / hzPerBin), 1, bins - 1);
        int maxBin = Math.Clamp((int)(Math.Min(maxCutoffHz, sampleRate * 0.48f) / hzPerBin), minBin, bins - 1);

        int detectedBin = minBin;
        int consecutiveAbove = 0;
        for (int b = maxBin; b >= minBin; b--)
        {
            if (avgPower[b] >= threshold)
            {
                consecutiveAbove++;
                if (consecutiveAbove >= 4)
                {
                    detectedBin = b + 3;
                    break;
                }
            }
            else
            {
                consecutiveAbove = 0;
            }
        }

        return Math.Clamp(detectedBin * hzPerBin, minCutoffHz, Math.Min(maxCutoffHz, sampleRate * 0.48f));
    }

    /// <summary>
    /// Zero-phase STFT spectral crossover patcher for Bandwidth Extension (BWE) &amp; Audio Super-Resolution models:
    /// Preserves 100% of the untouched original baseband below the detected cutoff frequency and patches only the
    /// AI-synthesized upper harmonics above the cutoff with per-frame boundary energy matching and an anti-screech
    /// physical roll-off ceiling.
    /// </summary>
    public static float[] PatchHighFrequenciesSpectral(
        float[] dry,
        float[] wet,
        int sampleRate,
        float highFreqBlend = 1.0f,
        float? maxModelCutoffHz = null)
    {
        int n = Math.Min(dry.Length, wet.Length);
        if (n < 1024 || sampleRate < 16000)
            return (float[])dry.Clone();

        float blend = Math.Clamp(highFreqBlend, 0f, 1f);
        if (blend <= 1e-4f)
            return (float[])dry.Clone();

        float detectedCutoff = DetectSpectralCutoffHz(dry, sampleRate, 3500f, 18500f);
        // Preserve ALL real existing harmonics up to detectedCutoff (e.g. 16.5 kHz on clean MP3/AAC music)
        // instead of overwriting real cymbals with speech-trained BWE hiss above 12 kHz.
        float cutoffHz = Math.Clamp(detectedCutoff, 3500f, sampleRate * 0.45f);
        _ = maxModelCutoffHz;

        const int nFft = 2048;
        const int hop = 512;
        int bins = nFft / 2 + 1;
        float hzPerBin = (float)sampleRate / nFft;

        float[] drySlice = dry.Length == n ? dry : dry[..n];
        float[] wetSlice = wet.Length == n ? wet : wet[..n];

        var dryStft = ComputeStft(drySlice, nFft, hop, centerPad: true);
        var wetStft = ComputeStft(wetSlice, nFft, hop, centerPad: true);
        int numFrames = Math.Min(dryStft.NumFrames, wetStft.NumFrames);

        float transHalfHz = Math.Min(750f, cutoffHz * 0.12f);
        float transLoHz = Math.Max(2000f, cutoffHz - transHalfHz);
        float transHiHz = Math.Min(sampleRate * 0.48f, cutoffHz + transHalfHz);

        int anchorLoBin = Math.Clamp((int)(Math.Max(200f, cutoffHz - 4500f) / hzPerBin), 2, bins - 3);
        int anchorHiBin = Math.Clamp((int)(cutoffHz / hzPerBin), anchorLoBin + 2, bins - 2);
        int hfStartBin = Math.Clamp((int)(transLoHz / hzPerBin), anchorHiBin, bins - 1);

        float[] outR = new float[numFrames * bins];
        float[] outI = new float[numFrames * bins];
        float nyquist = sampleRate * 0.5f;

        Parallel.For(0, numFrames, CpuTopologyScheduler.EngineParallelOptions, f =>
        {
            int row = f * bins;

            // Measure per-frame energy in the anchor band just below cutoff to match HF slope and block screeching
            double dryAnchorEnergy = 0.0;
            double wetAnchorEnergy = 0.0;
            float dryAnchorPeak = 0f;
            int anchorCount = Math.Max(1, anchorHiBin - anchorLoBin + 1);
            for (int b = anchorLoBin; b <= anchorHiBin; b++)
            {
                float dr = dryStft.Real[row + b];
                float di = dryStft.Imag[row + b];
                float wr = wetStft.Real[row + b];
                float wi = wetStft.Imag[row + b];
                float dPow = dr * dr + di * di;
                dryAnchorEnergy += dPow;
                if (dPow > dryAnchorPeak) dryAnchorPeak = dPow;
                wetAnchorEnergy += wr * wr + wi * wi;
            }

            float dryAnchorRms = MathF.Sqrt((float)(dryAnchorEnergy / anchorCount));
            float dryAnchorPeakMag = MathF.Sqrt(dryAnchorPeak);
            float dryAnchorRef = MathF.Max(dryAnchorRms * 1.5f, dryAnchorPeakMag * 0.55f);
            float wetAnchorRms = MathF.Sqrt((float)(wetAnchorEnergy / anchorCount));

            // Match wet HF gain to the real track's boundary energy; if wet anchor is silent, fall back to conservative 0.35x
            float boundaryGain = (dryAnchorRms > 1e-6f && wetAnchorRms > 1e-6f)
                ? Math.Clamp(dryAnchorRms / wetAnchorRms, 0.05f, 1.8f)
                : (dryAnchorRef > 1e-6f ? 0.35f : 0f);

            for (int b = 0; b < bins; b++)
            {
                float freq = b * hzPerBin;
                float dr = dryStft.Real[row + b];
                float di = dryStft.Imag[row + b];

                if (b < hfStartBin || freq <= transLoHz)
                {
                    // 100% untouched original baseband
                    outR[row + b] = dr;
                    outI[row + b] = di;
                    continue;
                }

                float wr = wetStft.Real[row + b];
                float wi = wetStft.Imag[row + b];
                if (!float.IsFinite(wr) || !float.IsFinite(wi))
                {
                    outR[row + b] = dr;
                    outI[row + b] = di;
                    continue;
                }

                // Scale synthesized HF bin by boundary gain and enforce physical roll-off ceiling (anti-screech)
                wr *= boundaryGain;
                wi *= boundaryGain;
                float wMag = MathF.Sqrt(wr * wr + wi * wi);
                float freqFrac = Math.Clamp((freq - transLoHz) / Math.Max(500f, nyquist - transLoHz), 0f, 1f);
                // Realistic musical HF roll-off ceiling (-22 dB to -29 dB toward Nyquist) to prevent speech-BWE fizz
                float physicalCeiling = dryAnchorRef * (0.65f * MathF.Pow(1f - freqFrac, 2.0f) + 0.035f);
                if (wMag > physicalCeiling && wMag > 1e-7f)
                {
                    float clampScale = physicalCeiling / wMag;
                    wr *= clampScale;
                    wi *= clampScale;
                }

                // Raised-cosine crossover weight from 0 at transLoHz to `blend` at transHiHz
                float alpha;
                if (freq >= transHiHz)
                {
                    alpha = blend;
                }
                else
                {
                    float u = (freq - transLoHz) / Math.Max(1f, transHiHz - transLoHz);
                    alpha = blend * (0.5f * (1f - MathF.Cos(MathF.PI * u)));
                }

                // Patch synthesized high-frequency band onto the original track (preserving existing dry energy when present)
                float dryMag = MathF.Sqrt(dr * dr + di * di);
                float wetMag = MathF.Sqrt(wr * wr + wi * wi);
                if (dryMag > wetMag * 1.15f)
                {
                    // Original track already has stronger genuine content at this bin — preserve it gently
                    outR[row + b] = dr * (1f - 0.25f * alpha) + wr * (0.25f * alpha);
                    outI[row + b] = di * (1f - 0.25f * alpha) + wi * (0.25f * alpha);
                }
                else
                {
                    outR[row + b] = dr * (1f - alpha) + wr * alpha;
                    outI[row + b] = di * (1f - alpha) + wi * alpha;
                }
            }
        });

        float[] patched = ComputeIstft(outR, outI, numFrames, nFft, hop, n, centerPad: true);
        for (int i = 0; i < patched.Length; i++)
        {
            if (!float.IsFinite(patched[i]))
                patched[i] = drySlice[i];
            else
                patched[i] = Math.Clamp(patched[i], -1.0f, 1.0f);
        }
        return patched;
    }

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
