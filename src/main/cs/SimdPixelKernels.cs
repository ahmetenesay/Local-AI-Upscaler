using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace LocalAIUpscaler;

/// <summary>
/// Pixel and tensor matrix kernels that automatically select the highest SIMD instruction set
/// supported by the target CPU (via .NET 11 JIT constant branching:
/// AVX10.2 / AVX-512 / AVX2+FMA / SSSE3+SSE4.1 / ARM64 AdvSimd / Scalar).
/// </summary>
public static unsafe class SimdPixelKernels
{
    public static string ActiveIsaName =>
        Avx10v2.IsSupported ? "AVX10.2 (512-bit)" :
        (Avx512F.IsSupported && Avx512BW.IsSupported) ? "AVX-512 (512-bit)" :
        (Avx2.IsSupported && Fma.IsSupported) ? "AVX2 + FMA (256-bit)" :
        Avx2.IsSupported ? "AVX2 (256-bit)" :
        (Sse41.IsSupported && Ssse3.IsSupported) ? "SSE4.1 / SSSE3 (128-bit)" :
        AdvSimd.Arm64.IsSupported ? "ARM64 AdvSimd (128-bit)" :
        "Scalar";

    // ==================== 1. 32-BIT RGBA <-> BGRA CHANNEL SWAP ====================

    /// <summary>
    /// Swaps R and B channels in 32-bit pixels (RGBA &lt;-&gt; BGRA) in-place or by copying to a destination buffer.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SwapRedBlue32(byte* src, byte* dst, int pixelCount)
    {
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;
        if (pixelCount >= 524_288 && workers > 1)
        {
            int chunk = (pixelCount + workers - 1) / workers;
            nint srcAddr = (nint)src;
            nint dstAddr = (nint)dst;
            Parallel.For(0, workers, CpuTopologyScheduler.EngineParallelOptions, w =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                int start = w * chunk;
                int count = Math.Min(chunk, pixelCount - start);
                if (count > 0)
                    SwapRedBlue32Core((byte*)srcAddr + start * 4, (byte*)dstAddr + start * 4, count);
            });
            return;
        }

        SwapRedBlue32Core(src, dst, pixelCount);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SwapRedBlue32Core(byte* src, byte* dst, int pixelCount)
    {
        int i = 0;
        SimdWidth width = SimdMatrix.SelectOptimalWidth(pixelCount, SimdOpKind.ByteShuffle);

        if (width == SimdWidth.W512 && Avx512BW.IsSupported)
        {
            var mask512 = Vector512.Create(
                (byte)2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);

            int limit = pixelCount - 16;
            for (; i <= limit; i += 16)
            {
                var v = Avx512BW.LoadVector512(src + i * 4);
                Avx512BW.Store(dst + i * 4, Avx512BW.Shuffle(v, mask512));
            }
        }
        else if (width == SimdWidth.W256 && Avx2.IsSupported)
        {
            var mask256 = Vector256.Create(
                (byte)2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);

            int limit = pixelCount - 8;
            for (; i <= limit; i += 8)
            {
                var v = Avx.LoadVector256(src + i * 4);
                Avx.Store(dst + i * 4, Avx2.Shuffle(v, mask256));
            }
        }
        else if (width == SimdWidth.W128 && Ssse3.IsSupported)
        {
            var mask128 = Vector128.Create((byte)2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            int limit = pixelCount - 4;
            for (; i <= limit; i += 4)
            {
                var v = Sse2.LoadVector128(src + i * 4);
                Sse2.Store(dst + i * 4, Ssse3.Shuffle(v, mask128));
            }
        }
        else if (width == SimdWidth.W128 && AdvSimd.Arm64.IsSupported)
        {
            var mask128 = Vector128.Create((byte)2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
            int limit = pixelCount - 4;
            for (; i <= limit; i += 4)
            {
                var v = AdvSimd.LoadVector128(src + i * 4);
                AdvSimd.Store(dst + i * 4, AdvSimd.Arm64.VectorTableLookup(v, mask128));
            }
        }

        for (; i < pixelCount; i++)
        {
            int off = i * 4;
            byte b0 = src[off];
            byte b1 = src[off + 1];
            byte b2 = src[off + 2];
            byte b3 = src[off + 3];
            dst[off] = b2;
            dst[off + 1] = b1;
            dst[off + 2] = b0;
            dst[off + 3] = b3;
        }
    }

    // ==================== 2. BGR24 -> NCHW FP32 PLANAR ====================

    public static void Bgr24ToNchwFp32(
        byte* srcPtr,
        int srcStride,
        int width,
        int height,
        float* dstNchw,
        bool normalizeSigned,
        bool swapRb)
    {
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;
        if (height >= 128 && width * height >= 262_144 && workers > 1)
        {
            int rowsPerWorker = (height + workers - 1) / workers;
            nint sAddr = (nint)srcPtr;
            nint dAddr = (nint)dstNchw;
            Parallel.For(0, workers, CpuTopologyScheduler.EngineParallelOptions, w =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                int yStart = w * rowsPerWorker;
                int yEnd = Math.Min(height, yStart + rowsPerWorker);
                if (yStart < yEnd)
                    Bgr24ToNchwFp32Range((byte*)sAddr, srcStride, width, height, (float*)dAddr, yStart, yEnd, normalizeSigned, swapRb);
            });
            return;
        }

        Bgr24ToNchwFp32Range(srcPtr, srcStride, width, height, dstNchw, 0, height, normalizeSigned, swapRb);
    }

    private static void Bgr24ToNchwFp32Range(
        byte* srcPtr,
        int srcStride,
        int width,
        int height,
        float* dstNchw,
        int yStart,
        int yEnd,
        bool normalizeSigned,
        bool swapRb)
    {
        int hw = width * height;
        float* p0 = dstNchw;
        float* p1 = dstNchw + hw;
        float* p2 = dstNchw + hw * 2;

        float scale = normalizeSigned ? (2.0f / 255.0f) : (1.0f / 255.0f);
        float bias = normalizeSigned ? -1.0f : 0.0f;

        if (Avx512F.IsSupported)
        {
            var vScale = Vector512.Create(scale);
            var vBias = Vector512.Create(bias);
            float* bufB = stackalloc float[16];
            float* bufG = stackalloc float[16];
            float* bufR = stackalloc float[16];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = srcPtr + y * srcStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 16; x += 16)
                {
                    byte* p = row + x * 3;
                    for (int k = 0; k < 16; k++)
                    {
                        bufB[k] = p[k * 3];
                        bufG[k] = p[k * 3 + 1];
                        bufR[k] = p[k * 3 + 2];
                    }

                    var vb = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(bufB), vScale, vBias);
                    var vg = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(bufG), vScale, vBias);
                    var vr = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(bufR), vScale, vBias);

                    Avx512F.Store(p0 + rowOff + x, swapRb ? vb : vr);
                    Avx512F.Store(p1 + rowOff + x, vg);
                    Avx512F.Store(p2 + rowOff + x, swapRb ? vr : vb);
                }

                for (; x < width; x++)
                {
                    float b = row[x * 3] * scale + bias;
                    float g = row[x * 3 + 1] * scale + bias;
                    float r = row[x * 3 + 2] * scale + bias;
                    p0[rowOff + x] = swapRb ? b : r;
                    p1[rowOff + x] = g;
                    p2[rowOff + x] = swapRb ? r : b;
                }
            }
            return;
        }

        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            var vBias = Vector256.Create(bias);
            int* idxB = stackalloc int[8];
            int* idxG = stackalloc int[8];
            int* idxR = stackalloc int[8];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = srcPtr + y * srcStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 8; x += 8)
                {
                    byte* p = row + x * 3;
                    for (int k = 0; k < 8; k++)
                    {
                        idxB[k] = p[k * 3];
                        idxG[k] = p[k * 3 + 1];
                        idxR[k] = p[k * 3 + 2];
                    }

                    var vb = Avx.ConvertToVector256Single(Avx.LoadVector256(idxB));
                    var vg = Avx.ConvertToVector256Single(Avx.LoadVector256(idxG));
                    var vr = Avx.ConvertToVector256Single(Avx.LoadVector256(idxR));

                    if (Fma.IsSupported)
                    {
                        vb = Fma.MultiplyAdd(vb, vScale, vBias);
                        vg = Fma.MultiplyAdd(vg, vScale, vBias);
                        vr = Fma.MultiplyAdd(vr, vScale, vBias);
                    }
                    else
                    {
                        vb = Avx.Add(Avx.Multiply(vb, vScale), vBias);
                        vg = Avx.Add(Avx.Multiply(vg, vScale), vBias);
                        vr = Avx.Add(Avx.Multiply(vr, vScale), vBias);
                    }

                    Avx.Store(p0 + rowOff + x, swapRb ? vb : vr);
                    Avx.Store(p1 + rowOff + x, vg);
                    Avx.Store(p2 + rowOff + x, swapRb ? vr : vb);
                }

                for (; x < width; x++)
                {
                    float b = row[x * 3] * scale + bias;
                    float g = row[x * 3 + 1] * scale + bias;
                    float r = row[x * 3 + 2] * scale + bias;
                    p0[rowOff + x] = swapRb ? b : r;
                    p1[rowOff + x] = g;
                    p2[rowOff + x] = swapRb ? r : b;
                }
            }
            return;
        }

        // Scalar / 128-bit fallback
        for (int y = yStart; y < yEnd; y++)
        {
            byte* row = srcPtr + y * srcStride;
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                float b = row[x * 3] * scale + bias;
                float g = row[x * 3 + 1] * scale + bias;
                float r = row[x * 3 + 2] * scale + bias;
                p0[rowOff + x] = swapRb ? b : r;
                p1[rowOff + x] = g;
                p2[rowOff + x] = swapRb ? r : b;
            }
        }
    }

    // ==================== 3. NCHW FP32 PLANAR -> BGR24 ====================

    public static void NchwFp32ToBgr24(
        float* srcNchw,
        int width,
        int height,
        byte* dstPtr,
        int dstStride,
        bool normalizeSigned,
        bool swapRb)
    {
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;
        if (height >= 128 && width * height >= 262_144 && workers > 1)
        {
            int rowsPerWorker = (height + workers - 1) / workers;
            nint sAddr = (nint)srcNchw;
            nint dAddr = (nint)dstPtr;
            Parallel.For(0, workers, CpuTopologyScheduler.EngineParallelOptions, w =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                int yStart = w * rowsPerWorker;
                int yEnd = Math.Min(height, yStart + rowsPerWorker);
                if (yStart < yEnd)
                    NchwFp32ToBgr24Range((float*)sAddr, width, height, (byte*)dAddr, dstStride, yStart, yEnd, normalizeSigned, swapRb);
            });
            return;
        }

        NchwFp32ToBgr24Range(srcNchw, width, height, dstPtr, dstStride, 0, height, normalizeSigned, swapRb);
    }

    private static void NchwFp32ToBgr24Range(
        float* srcNchw,
        int width,
        int height,
        byte* dstPtr,
        int dstStride,
        int yStart,
        int yEnd,
        bool normalizeSigned,
        bool swapRb)
    {
        int hw = width * height;
        float* p0 = srcNchw;
        float* p1 = srcNchw + hw;
        float* p2 = srcNchw + hw * 2;

        float scale = normalizeSigned ? 127.5f : 255.0f;
        float bias = normalizeSigned ? 127.5f : 0.0f;

        if (Avx512F.IsSupported)
        {
            var vScale = Vector512.Create(scale);
            var vBias = Vector512.Create(bias);
            var vZero = Vector512.Create(0.0f);
            var v255 = Vector512.Create(255.0f);
            int* outB = stackalloc int[16];
            int* outG = stackalloc int[16];
            int* outR = stackalloc int[16];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = dstPtr + y * dstStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 16; x += 16)
                {
                    int idx = rowOff + x;
                    var vc0 = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(p0 + idx), vScale, vBias);
                    var vc1 = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(p1 + idx), vScale, vBias);
                    var vc2 = Avx512F.FusedMultiplyAdd(Avx512F.LoadVector512(p2 + idx), vScale, vBias);

                    var vr = Avx512F.Min(Avx512F.Max(swapRb ? vc2 : vc0, vZero), v255);
                    var vg = Avx512F.Min(Avx512F.Max(vc1, vZero), v255);
                    var vb = Avx512F.Min(Avx512F.Max(swapRb ? vc0 : vc2, vZero), v255);

                    Avx512F.Store(outB, Avx512F.ConvertToVector512Int32(vb));
                    Avx512F.Store(outG, Avx512F.ConvertToVector512Int32(vg));
                    Avx512F.Store(outR, Avx512F.ConvertToVector512Int32(vr));

                    byte* dst = row + x * 3;
                    for (int k = 0; k < 16; k++)
                    {
                        dst[k * 3] = (byte)outB[k];
                        dst[k * 3 + 1] = (byte)outG[k];
                        dst[k * 3 + 2] = (byte)outR[k];
                    }
                }

                for (; x < width; x++)
                {
                    int idx = rowOff + x;
                    float c0 = p0[idx] * scale + bias;
                    float c1 = p1[idx] * scale + bias;
                    float c2 = p2[idx] * scale + bias;
                    float rF = swapRb ? c2 : c0;
                    float bF = swapRb ? c0 : c2;
                    row[x * 3] = (byte)(bF <= 0f ? 0 : bF >= 255f ? 255 : (int)(bF + 0.5f));
                    row[x * 3 + 1] = (byte)(c1 <= 0f ? 0 : c1 >= 255f ? 255 : (int)(c1 + 0.5f));
                    row[x * 3 + 2] = (byte)(rF <= 0f ? 0 : rF >= 255f ? 255 : (int)(rF + 0.5f));
                }
            }
            return;
        }

        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            var vBias = Vector256.Create(bias);
            var vZero = Vector256.Create(0.0f);
            var v255 = Vector256.Create(255.0f);
            int* outB = stackalloc int[8];
            int* outG = stackalloc int[8];
            int* outR = stackalloc int[8];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = dstPtr + y * dstStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 8; x += 8)
                {
                    int idx = rowOff + x;
                    var vc0 = Avx.LoadVector256(p0 + idx);
                    var vc1 = Avx.LoadVector256(p1 + idx);
                    var vc2 = Avx.LoadVector256(p2 + idx);

                    if (Fma.IsSupported)
                    {
                        vc0 = Fma.MultiplyAdd(vc0, vScale, vBias);
                        vc1 = Fma.MultiplyAdd(vc1, vScale, vBias);
                        vc2 = Fma.MultiplyAdd(vc2, vScale, vBias);
                    }
                    else
                    {
                        vc0 = Avx.Add(Avx.Multiply(vc0, vScale), vBias);
                        vc1 = Avx.Add(Avx.Multiply(vc1, vScale), vBias);
                        vc2 = Avx.Add(Avx.Multiply(vc2, vScale), vBias);
                    }

                    var vr = Avx.Min(Avx.Max(swapRb ? vc2 : vc0, vZero), v255);
                    var vg = Avx.Min(Avx.Max(vc1, vZero), v255);
                    var vb = Avx.Min(Avx.Max(swapRb ? vc0 : vc2, vZero), v255);

                    Avx.Store(outB, Avx.ConvertToVector256Int32(vb));
                    Avx.Store(outG, Avx.ConvertToVector256Int32(vg));
                    Avx.Store(outR, Avx.ConvertToVector256Int32(vr));

                    byte* dst = row + x * 3;
                    for (int k = 0; k < 8; k++)
                    {
                        dst[k * 3] = (byte)outB[k];
                        dst[k * 3 + 1] = (byte)outG[k];
                        dst[k * 3 + 2] = (byte)outR[k];
                    }
                }

                for (; x < width; x++)
                {
                    int idx = rowOff + x;
                    float c0 = p0[idx] * scale + bias;
                    float c1 = p1[idx] * scale + bias;
                    float c2 = p2[idx] * scale + bias;
                    float rF = swapRb ? c2 : c0;
                    float bF = swapRb ? c0 : c2;
                    row[x * 3] = (byte)(bF <= 0f ? 0 : bF >= 255f ? 255 : (int)(bF + 0.5f));
                    row[x * 3 + 1] = (byte)(c1 <= 0f ? 0 : c1 >= 255f ? 255 : (int)(c1 + 0.5f));
                    row[x * 3 + 2] = (byte)(rF <= 0f ? 0 : rF >= 255f ? 255 : (int)(rF + 0.5f));
                }
            }
            return;
        }

        for (int y = yStart; y < yEnd; y++)
        {
            byte* row = dstPtr + y * dstStride;
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                int idx = rowOff + x;
                float c0 = p0[idx] * scale + bias;
                float c1 = p1[idx] * scale + bias;
                float c2 = p2[idx] * scale + bias;
                float rF = swapRb ? c2 : c0;
                float bF = swapRb ? c0 : c2;
                row[x * 3] = (byte)(bF <= 0f ? 0 : bF >= 255f ? 255 : (int)(bF + 0.5f));
                row[x * 3 + 1] = (byte)(c1 <= 0f ? 0 : c1 >= 255f ? 255 : (int)(c1 + 0.5f));
                row[x * 3 + 2] = (byte)(rF <= 0f ? 0 : rF >= 255f ? 255 : (int)(rF + 0.5f));
            }
        }
    }

    // ==================== 4. BGR24 <-> NCHW FP16 (IEEE 754 binary16) ====================

    public static void Bgr24ToNchwFp16(
        byte* srcPtr,
        int srcStride,
        int width,
        int height,
        ushort* dstNchw,
        bool normalizeSigned,
        bool swapRb)
    {
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;
        if (height >= 128 && width * height >= 262_144 && workers > 1)
        {
            int rowsPerWorker = (height + workers - 1) / workers;
            nint sAddr = (nint)srcPtr;
            nint dAddr = (nint)dstNchw;
            Parallel.For(0, workers, CpuTopologyScheduler.EngineParallelOptions, w =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                int yStart = w * rowsPerWorker;
                int yEnd = Math.Min(height, yStart + rowsPerWorker);
                if (yStart < yEnd)
                    Bgr24ToNchwFp16Range((byte*)sAddr, srcStride, width, height, (ushort*)dAddr, yStart, yEnd, normalizeSigned, swapRb);
            });
            return;
        }

        Bgr24ToNchwFp16Range(srcPtr, srcStride, width, height, dstNchw, 0, height, normalizeSigned, swapRb);
    }

    private static void Bgr24ToNchwFp16Range(
        byte* srcPtr,
        int srcStride,
        int width,
        int height,
        ushort* dstNchw,
        int yStart,
        int yEnd,
        bool normalizeSigned,
        bool swapRb)
    {
        int hw = width * height;
        ushort* p0 = dstNchw;
        ushort* p1 = dstNchw + hw;
        ushort* p2 = dstNchw + hw * 2;
        float scale = normalizeSigned ? (2.0f / 255.0f) : (1.0f / 255.0f);
        float bias = normalizeSigned ? -1.0f : 0.0f;

        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            var vBias = Vector256.Create(bias);
            int* idxB = stackalloc int[8];
            int* idxG = stackalloc int[8];
            int* idxR = stackalloc int[8];
            float* f0 = stackalloc float[8];
            float* f1 = stackalloc float[8];
            float* f2 = stackalloc float[8];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = srcPtr + y * srcStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 8; x += 8)
                {
                    byte* p = row + x * 3;
                    for (int k = 0; k < 8; k++)
                    {
                        idxB[k] = p[k * 3];
                        idxG[k] = p[k * 3 + 1];
                        idxR[k] = p[k * 3 + 2];
                    }

                    var vb = Avx.ConvertToVector256Single(Avx.LoadVector256(idxB));
                    var vg = Avx.ConvertToVector256Single(Avx.LoadVector256(idxG));
                    var vr = Avx.ConvertToVector256Single(Avx.LoadVector256(idxR));

                    if (Fma.IsSupported)
                    {
                        vb = Fma.MultiplyAdd(vb, vScale, vBias);
                        vg = Fma.MultiplyAdd(vg, vScale, vBias);
                        vr = Fma.MultiplyAdd(vr, vScale, vBias);
                    }
                    else
                    {
                        vb = Avx.Add(Avx.Multiply(vb, vScale), vBias);
                        vg = Avx.Add(Avx.Multiply(vg, vScale), vBias);
                        vr = Avx.Add(Avx.Multiply(vr, vScale), vBias);
                    }

                    Avx.Store(f0, swapRb ? vb : vr);
                    Avx.Store(f1, vg);
                    Avx.Store(f2, swapRb ? vr : vb);

                    int idx = rowOff + x;
                    for (int k = 0; k < 8; k++)
                    {
                        p0[idx + k] = BitConverter.HalfToUInt16Bits((Half)f0[k]);
                        p1[idx + k] = BitConverter.HalfToUInt16Bits((Half)f1[k]);
                        p2[idx + k] = BitConverter.HalfToUInt16Bits((Half)f2[k]);
                    }
                }

                for (; x < width; x++)
                {
                    float b = row[x * 3] * scale + bias;
                    float g = row[x * 3 + 1] * scale + bias;
                    float r = row[x * 3 + 2] * scale + bias;
                    p0[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)(swapRb ? b : r));
                    p1[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)g);
                    p2[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)(swapRb ? r : b));
                }
            }
            return;
        }

        for (int y = yStart; y < yEnd; y++)
        {
            byte* row = srcPtr + y * srcStride;
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                float b = row[x * 3] * scale + bias;
                float g = row[x * 3 + 1] * scale + bias;
                float r = row[x * 3 + 2] * scale + bias;
                p0[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)(swapRb ? b : r));
                p1[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)g);
                p2[rowOff + x] = BitConverter.HalfToUInt16Bits((Half)(swapRb ? r : b));
            }
        }
    }

    public static void NchwFp16ToBgr24(
        ushort* srcNchw,
        int width,
        int height,
        byte* dstPtr,
        int dstStride,
        bool normalizeSigned,
        bool swapRb)
    {
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;
        if (height >= 128 && width * height >= 262_144 && workers > 1)
        {
            int rowsPerWorker = (height + workers - 1) / workers;
            nint sAddr = (nint)srcNchw;
            nint dAddr = (nint)dstPtr;
            Parallel.For(0, workers, CpuTopologyScheduler.EngineParallelOptions, w =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                int yStart = w * rowsPerWorker;
                int yEnd = Math.Min(height, yStart + rowsPerWorker);
                if (yStart < yEnd)
                    NchwFp16ToBgr24Range((ushort*)sAddr, width, height, (byte*)dAddr, dstStride, yStart, yEnd, normalizeSigned, swapRb);
            });
            return;
        }

        NchwFp16ToBgr24Range(srcNchw, width, height, dstPtr, dstStride, 0, height, normalizeSigned, swapRb);
    }

    private static void NchwFp16ToBgr24Range(
        ushort* srcNchw,
        int width,
        int height,
        byte* dstPtr,
        int dstStride,
        int yStart,
        int yEnd,
        bool normalizeSigned,
        bool swapRb)
    {
        int hw = width * height;
        ushort* p0 = srcNchw;
        ushort* p1 = srcNchw + hw;
        ushort* p2 = srcNchw + hw * 2;
        float scale = normalizeSigned ? 127.5f : 255.0f;
        float bias = normalizeSigned ? 127.5f : 0.0f;

        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            var vBias = Vector256.Create(bias);
            var vZero = Vector256.Create(0.0f);
            var v255 = Vector256.Create(255.0f);
            float* f0 = stackalloc float[8];
            float* f1 = stackalloc float[8];
            float* f2 = stackalloc float[8];
            int* outB = stackalloc int[8];
            int* outG = stackalloc int[8];
            int* outR = stackalloc int[8];

            for (int y = yStart; y < yEnd; y++)
            {
                byte* row = dstPtr + y * dstStride;
                int rowOff = y * width;
                int x = 0;

                for (; x <= width - 8; x += 8)
                {
                    int idx = rowOff + x;
                    for (int k = 0; k < 8; k++)
                    {
                        f0[k] = (float)BitConverter.UInt16BitsToHalf(p0[idx + k]);
                        f1[k] = (float)BitConverter.UInt16BitsToHalf(p1[idx + k]);
                        f2[k] = (float)BitConverter.UInt16BitsToHalf(p2[idx + k]);
                    }

                    var vc0 = Avx.LoadVector256(f0);
                    var vc1 = Avx.LoadVector256(f1);
                    var vc2 = Avx.LoadVector256(f2);

                    if (Fma.IsSupported)
                    {
                        vc0 = Fma.MultiplyAdd(vc0, vScale, vBias);
                        vc1 = Fma.MultiplyAdd(vc1, vScale, vBias);
                        vc2 = Fma.MultiplyAdd(vc2, vScale, vBias);
                    }
                    else
                    {
                        vc0 = Avx.Add(Avx.Multiply(vc0, vScale), vBias);
                        vc1 = Avx.Add(Avx.Multiply(vc1, vScale), vBias);
                        vc2 = Avx.Add(Avx.Multiply(vc2, vScale), vBias);
                    }

                    var vr = Avx.Min(Avx.Max(swapRb ? vc2 : vc0, vZero), v255);
                    var vg = Avx.Min(Avx.Max(vc1, vZero), v255);
                    var vb = Avx.Min(Avx.Max(swapRb ? vc0 : vc2, vZero), v255);

                    Avx.Store(outB, Avx.ConvertToVector256Int32(vb));
                    Avx.Store(outG, Avx.ConvertToVector256Int32(vg));
                    Avx.Store(outR, Avx.ConvertToVector256Int32(vr));

                    byte* dst = row + x * 3;
                    for (int k = 0; k < 8; k++)
                    {
                        dst[k * 3] = (byte)outB[k];
                        dst[k * 3 + 1] = (byte)outG[k];
                        dst[k * 3 + 2] = (byte)outR[k];
                    }
                }

                for (; x < width; x++)
                {
                    int idx = rowOff + x;
                    float c0 = (float)BitConverter.UInt16BitsToHalf(p0[idx]) * scale + bias;
                    float c1 = (float)BitConverter.UInt16BitsToHalf(p1[idx]) * scale + bias;
                    float c2 = (float)BitConverter.UInt16BitsToHalf(p2[idx]) * scale + bias;
                    float rF = swapRb ? c2 : c0;
                    float bF = swapRb ? c0 : c2;
                    row[x * 3] = (byte)(bF <= 0f ? 0 : bF >= 255f ? 255 : (int)(bF + 0.5f));
                    row[x * 3 + 1] = (byte)(c1 <= 0f ? 0 : c1 >= 255f ? 255 : (int)(c1 + 0.5f));
                    row[x * 3 + 2] = (byte)(rF <= 0f ? 0 : rF >= 255f ? 255 : (int)(rF + 0.5f));
                }
            }
            return;
        }

        for (int y = yStart; y < yEnd; y++)
        {
            byte* row = dstPtr + y * dstStride;
            int rowOff = y * width;
            for (int x = 0; x < width; x++)
            {
                int idx = rowOff + x;
                float c0 = (float)BitConverter.UInt16BitsToHalf(p0[idx]) * scale + bias;
                float c1 = (float)BitConverter.UInt16BitsToHalf(p1[idx]) * scale + bias;
                float c2 = (float)BitConverter.UInt16BitsToHalf(p2[idx]) * scale + bias;
                float rF = swapRb ? c2 : c0;
                float bF = swapRb ? c0 : c2;
                row[x * 3] = (byte)(bF <= 0f ? 0 : bF >= 255f ? 255 : (int)(bF + 0.5f));
                row[x * 3 + 1] = (byte)(c1 <= 0f ? 0 : c1 >= 255f ? 255 : (int)(c1 + 0.5f));
                row[x * 3 + 2] = (byte)(rF <= 0f ? 0 : rF >= 255f ? 255 : (int)(rF + 0.5f));
            }
        }
    }
}
