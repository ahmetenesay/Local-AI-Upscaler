using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Text;

namespace LocalAIUpscaler;

public enum SimdWidth
{
    Scalar = 0,
    W128 = 128,
    W256 = 256,
    W512 = 512
}

public enum SimdOpKind
{
    ByteShuffle,
    FloatArithmetic,
    FloatFma,
    FloatReduce,
    AudioDsp
}

public readonly record struct SimdCapabilities(
    string Architecture,
    // x86 / x64
    bool Sse,
    bool Sse2,
    bool Sse3,
    bool Ssse3,
    bool Sse41,
    bool Sse42,
    bool Avx,
    bool Avx2,
    bool Fma,
    bool Avx512F,
    bool Avx512BW,
    bool Avx10v2,
    // ARM64
    bool AdvSimd,
    bool AdvSimdArm64,
    bool ArmDp);

/// <summary>
/// Central SIMD matrix and DSP kernels for x64 (SSE/SSSE3/SSE4.1/AVX/AVX2/FMA/AVX-512/AVX10.2) and ARM64 (AdvSimd/NEON/DP)
/// with zero false positives (runtime IsSupported) and smart width selection based on data size
/// (avoiding 512-bit waste when 128-bit is sufficient).
/// </summary>
public static unsafe class SimdMatrix
{
    public const int ByteW128Threshold = 16;
    public const int ByteW256Threshold = 64;
    public const int ByteW512Threshold = 512;

    public const int FloatW128Threshold = 8;
    public const int FloatW256Threshold = 64;
    public const int FloatW512Threshold = 2048;

    public static readonly SimdCapabilities Capabilities = DetectCapabilities();

    private static SimdCapabilities DetectCapabilities() => new(
        Architecture: RuntimeInformation.ProcessArchitecture.ToString(),
        Sse: Sse.IsSupported,
        Sse2: Sse2.IsSupported,
        Sse3: Sse3.IsSupported,
        Ssse3: Ssse3.IsSupported,
        Sse41: Sse41.IsSupported,
        Sse42: Sse42.IsSupported,
        Avx: Avx.IsSupported,
        Avx2: Avx2.IsSupported,
        Fma: Fma.IsSupported,
        Avx512F: Avx512F.IsSupported,
        Avx512BW: Avx512BW.IsSupported,
        Avx10v2: Avx10v2.IsSupported,
        AdvSimd: System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported,
        AdvSimdArm64: System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported,
        ArmDp: System.Runtime.Intrinsics.Arm.Dp.IsSupported);

    /// <summary>
    /// Selects the most efficient vector width for the given element count and operation type.
    /// Prevents unnecessary AVX-512 frequency downclocking / register waste on short arrays.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdWidth SelectOptimalWidth(int elementCount, SimdOpKind op)
    {
        if (elementCount <= 0)
            return SimdWidth.Scalar;

        if (op == SimdOpKind.ByteShuffle)
        {
            if (elementCount < ByteW128Threshold)
                return SimdWidth.Scalar;

            if (elementCount >= ByteW512Threshold && Avx512BW.IsSupported)
                return SimdWidth.W512;

            if (elementCount >= ByteW256Threshold && Avx2.IsSupported)
                return SimdWidth.W256;

            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
                return SimdWidth.W128;

            return SimdWidth.Scalar;
        }

        // Float / AudioDSP / FMA / Reduce
        if (elementCount < FloatW128Threshold)
            return SimdWidth.Scalar;

        bool can512 = Avx512F.IsSupported;
        bool can256 = op == SimdOpKind.FloatFma
            ? (Avx2.IsSupported && Fma.IsSupported) || Avx.IsSupported
            : Avx.IsSupported;
        bool can128 = Sse2.IsSupported || AdvSimd.IsSupported;

        if (elementCount >= FloatW512Threshold && can512)
            return SimdWidth.W512;

        if (elementCount >= FloatW256Threshold && can256)
            return SimdWidth.W256;

        return can128 ? SimdWidth.W128 : SimdWidth.Scalar;
    }

    public static string DescribeMatrix()
    {
        var c = Capabilities;
        var sb = new StringBuilder();
        sb.Append($"Arch={c.Architecture} | ");
        var supported = new List<string>(14);
        if (c.Sse2) supported.Add("SSE2");
        if (c.Ssse3) supported.Add("SSSE3");
        if (c.Sse41) supported.Add("SSE4.1");
        if (c.Sse42) supported.Add("SSE4.2");
        if (c.Avx) supported.Add("AVX");
        if (c.Avx2) supported.Add("AVX2");
        if (c.Fma) supported.Add("FMA");
        if (c.Avx512F) supported.Add("AVX-512F");
        if (c.Avx512BW) supported.Add("AVX-512BW");
        if (c.Avx10v2) supported.Add("AVX10.2");
        if (c.AdvSimd) supported.Add("ARM-NEON");
        if (c.AdvSimdArm64) supported.Add("ARM64-AdvSimd");
        if (c.ArmDp) supported.Add("ARM-DP");
        sb.Append(supported.Count == 0 ? "Scalar" : string.Join("+", supported));
        sb.Append($" | SmartThresholds(F:128>={FloatW128Threshold}/256>={FloatW256Threshold}/512>={FloatW512Threshold})");
        return sb.ToString();
    }

    // ==================== 1. PEAK ABSOLUTE (Audio Normalization / Clipping Protection) ====================

    public static float ComputePeakAbs(ReadOnlySpan<float> samples)
    {
        int n = samples.Length;
        if (n == 0) return 0f;

        SimdWidth width = SelectOptimalWidth(n, SimdOpKind.FloatReduce);
        float maxAbs = 0f;
        int i = 0;

        fixed (float* p = samples)
        {
            if (width == SimdWidth.W512 && Avx512F.IsSupported)
            {
                var signMask = Vector512.Create(0x7FFFFFFF).AsSingle();
                var vMax = Vector512<float>.Zero;
                int limit = n - 16;
                for (; i <= limit; i += 16)
                {
                    var v = Vector512.BitwiseAnd(Avx512F.LoadVector512(p + i), signMask);
                    vMax = Avx512F.Max(vMax, v);
                }
                for (int k = 0; k < 16; k++)
                {
                    float val = vMax.GetElement(k);
                    if (val > maxAbs) maxAbs = val;
                }
            }
            else if (width == SimdWidth.W256 && Avx.IsSupported)
            {
                var signMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var vMax = Vector256<float>.Zero;
                int limit = n - 8;
                for (; i <= limit; i += 8)
                {
                    var v = Avx.And(Avx.LoadVector256(p + i), signMask);
                    vMax = Avx.Max(vMax, v);
                }
                for (int k = 0; k < 8; k++)
                {
                    float val = vMax.GetElement(k);
                    if (val > maxAbs) maxAbs = val;
                }
            }
            else if (width == SimdWidth.W128 && Sse.IsSupported)
            {
                var signMask = Vector128.Create(0x7FFFFFFF).AsSingle();
                var vMax = Vector128<float>.Zero;
                int limit = n - 4;
                for (; i <= limit; i += 4)
                {
                    var v = Sse.And(Sse.LoadVector128(p + i), signMask);
                    vMax = Sse.Max(vMax, v);
                }
                for (int k = 0; k < 4; k++)
                {
                    float val = vMax.GetElement(k);
                    if (val > maxAbs) maxAbs = val;
                }
            }
            else if (width == SimdWidth.W128 && AdvSimd.IsSupported)
            {
                var vMax = Vector128<float>.Zero;
                int limit = n - 4;
                for (; i <= limit; i += 4)
                {
                    var v = AdvSimd.Abs(AdvSimd.LoadVector128(p + i));
                    vMax = AdvSimd.Max(vMax, v);
                }
                for (int k = 0; k < 4; k++)
                {
                    float val = vMax.GetElement(k);
                    if (val > maxAbs) maxAbs = val;
                }
            }

            for (; i < n; i++)
            {
                float a = MathF.Abs(p[i]);
                if (a > maxAbs) maxAbs = a;
            }
        }

        return maxAbs;
    }

    // ==================== 2. RMS ENERGY (FMA / AVX-512 / AVX2 / SSE / NEON) ====================

    public static float ComputeRms(ReadOnlySpan<float> samples)
    {
        int n = samples.Length;
        if (n == 0) return 0f;
        double sumSq = DotProduct(samples, samples);
        return MathF.Sqrt((float)(sumSq / n));
    }

    // ==================== 3. DOT PRODUCT (FFT / Filter / RMS) ====================

    public static double DotProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int n = Math.Min(a.Length, b.Length);
        if (n == 0) return 0.0;

        SimdWidth width = SelectOptimalWidth(n, SimdOpKind.FloatFma);
        double acc = 0.0;
        int i = 0;

        fixed (float* pa = a)
        fixed (float* pb = b)
        {
            if (width == SimdWidth.W512 && Avx512F.IsSupported)
            {
                var vAcc = Vector512<float>.Zero;
                int limit = n - 16;
                for (; i <= limit; i += 16)
                    vAcc = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(pa + i), Avx512F.LoadVector512(pb + i), vAcc);
                for (int k = 0; k < 16; k++) acc += vAcc.GetElement(k);
            }
            else if (width == SimdWidth.W256 && Avx.IsSupported)
            {
                var vAcc = Vector256<float>.Zero;
                int limit = n - 8;
                if (Fma.IsSupported)
                {
                    for (; i <= limit; i += 8)
                        vAcc = Fma.MultiplyAdd(Avx.LoadVector256(pa + i), Avx.LoadVector256(pb + i), vAcc);
                }
                else
                {
                    for (; i <= limit; i += 8)
                        vAcc = Avx.Add(vAcc, Avx.Multiply(Avx.LoadVector256(pa + i), Avx.LoadVector256(pb + i)));
                }
                for (int k = 0; k < 8; k++) acc += vAcc.GetElement(k);
            }
            else if (width == SimdWidth.W128 && Sse.IsSupported)
            {
                var vAcc = Vector128<float>.Zero;
                int limit = n - 4;
                for (; i <= limit; i += 4)
                    vAcc = Sse.Add(vAcc, Sse.Multiply(Sse.LoadVector128(pa + i), Sse.LoadVector128(pb + i)));
                for (int k = 0; k < 4; k++) acc += vAcc.GetElement(k);
            }
            else if (width == SimdWidth.W128 && AdvSimd.IsSupported)
            {
                var vAcc = Vector128<float>.Zero;
                int limit = n - 4;
                for (; i <= limit; i += 4)
                    vAcc = AdvSimd.FusedMultiplyAdd(vAcc, AdvSimd.LoadVector128(pa + i), AdvSimd.LoadVector128(pb + i));
                for (int k = 0; k < 4; k++) acc += vAcc.GetElement(k);
            }

            for (; i < n; i++)
                acc += pa[i] * pb[i];
        }

        return acc;
    }

    // ==================== 4. SCALE & CLAMP (Audio Gain & Limiter) ====================

    public static void ScaleAndClamp(Span<float> samples, float gain, float min = -1.0f, float max = 1.0f)
    {
        int n = samples.Length;
        if (n == 0) return;

        SimdWidth width = SelectOptimalWidth(n, SimdOpKind.AudioDsp);
        int i = 0;

        fixed (float* p = samples)
        {
            if (width == SimdWidth.W512 && Avx512F.IsSupported)
            {
                var vGain = Vector512.Create(gain);
                var vMin = Vector512.Create(min);
                var vMax = Vector512.Create(max);
                int limit = n - 16;
                for (; i <= limit; i += 16)
                {
                    var v = Avx512F.Multiply(Avx512F.LoadVector512(p + i), vGain);
                    v = Avx512F.Min(Avx512F.Max(v, vMin), vMax);
                    Avx512F.Store(p + i, v);
                }
            }
            else if (width == SimdWidth.W256 && Avx.IsSupported)
            {
                var vGain = Vector256.Create(gain);
                var vMin = Vector256.Create(min);
                var vMax = Vector256.Create(max);
                int limit = n - 8;
                for (; i <= limit; i += 8)
                {
                    var v = Avx.Multiply(Avx.LoadVector256(p + i), vGain);
                    v = Avx.Min(Avx.Max(v, vMin), vMax);
                    Avx.Store(p + i, v);
                }
            }
            else if (width == SimdWidth.W128 && Sse.IsSupported)
            {
                var vGain = Vector128.Create(gain);
                var vMin = Vector128.Create(min);
                var vMax = Vector128.Create(max);
                int limit = n - 4;
                for (; i <= limit; i += 4)
                {
                    var v = Sse.Multiply(Sse.LoadVector128(p + i), vGain);
                    v = Sse.Min(Sse.Max(v, vMin), vMax);
                    Sse.Store(p + i, v);
                }
            }
            else if (width == SimdWidth.W128 && AdvSimd.IsSupported)
            {
                var vGain = Vector128.Create(gain);
                var vMin = Vector128.Create(min);
                var vMax = Vector128.Create(max);
                int limit = n - 4;
                for (; i <= limit; i += 4)
                {
                    var v = AdvSimd.Multiply(AdvSimd.LoadVector128(p + i), vGain);
                    v = AdvSimd.Min(AdvSimd.Max(v, vMin), vMax);
                    AdvSimd.Store(p + i, v);
                }
            }

            for (; i < n; i++)
                p[i] = Math.Clamp(p[i] * gain, min, max);
        }
    }

    // ==================== 5. BUFFER BLEND (Tile Feathering / Audio Crossfade) ====================

    public static void BlendBuffers(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> dst, float weightA)
    {
        int n = Math.Min(Math.Min(a.Length, b.Length), dst.Length);
        if (n == 0) return;

        float weightB = 1.0f - weightA;
        SimdWidth width = SelectOptimalWidth(n, SimdOpKind.FloatFma);
        int i = 0;

        fixed (float* pa = a)
        fixed (float* pb = b)
        fixed (float* pd = dst)
        {
            if (width == SimdWidth.W512 && Avx512F.IsSupported)
            {
                var vwA = Vector512.Create(weightA);
                var vwB = Vector512.Create(weightB);
                int limit = n - 16;
                for (; i <= limit; i += 16)
                {
                    var va = Avx512F.LoadVector512(pa + i);
                    var vb = Avx512F.LoadVector512(pb + i);
                    Avx512F.Store(pd + i, Avx512F.FusedMultiplyAdd(va, vwA, Avx512F.Multiply(vb, vwB)));
                }
            }
            else if (width == SimdWidth.W256 && Avx.IsSupported)
            {
                var vwA = Vector256.Create(weightA);
                var vwB = Vector256.Create(weightB);
                int limit = n - 8;
                if (Fma.IsSupported)
                {
                    for (; i <= limit; i += 8)
                        Avx.Store(pd + i, Fma.MultiplyAdd(Avx.LoadVector256(pa + i), vwA, Avx.Multiply(Avx.LoadVector256(pb + i), vwB)));
                }
                else
                {
                    for (; i <= limit; i += 8)
                        Avx.Store(pd + i, Avx.Add(Avx.Multiply(Avx.LoadVector256(pa + i), vwA), Avx.Multiply(Avx.LoadVector256(pb + i), vwB)));
                }
            }
            else if (width == SimdWidth.W128 && Sse.IsSupported)
            {
                var vwA = Vector128.Create(weightA);
                var vwB = Vector128.Create(weightB);
                int limit = n - 4;
                for (; i <= limit; i += 4)
                    Sse.Store(pd + i, Sse.Add(Sse.Multiply(Sse.LoadVector128(pa + i), vwA), Sse.Multiply(Sse.LoadVector128(pb + i), vwB)));
            }
            else if (width == SimdWidth.W128 && AdvSimd.IsSupported)
            {
                var vwA = Vector128.Create(weightA);
                var vwB = Vector128.Create(weightB);
                int limit = n - 4;
                for (; i <= limit; i += 4)
                    AdvSimd.Store(pd + i, AdvSimd.FusedMultiplyAdd(AdvSimd.Multiply(AdvSimd.LoadVector128(pb + i), vwB), AdvSimd.LoadVector128(pa + i), vwA));
            }

            for (; i < n; i++)
                pd[i] = pa[i] * weightA + pb[i] * weightB;
        }
    }
}
