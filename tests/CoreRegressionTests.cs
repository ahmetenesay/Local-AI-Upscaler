using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using LocalAIUpscaler;
using Xunit;

namespace LocalAIUpscaler.Tests;

public class CoreRegressionTests
{
    [Fact]
    public void Simd_SwapRedBlue32_RoundTripExact()
    {
        const int count = 131; // SIMD (512/256/128) + skaler kuyruk
        byte[] src = new byte[count * 4];
        byte[] mid = new byte[count * 4];
        byte[] dst = new byte[count * 4];

        for (int i = 0; i < count; i++)
        {
            src[i * 4 + 0] = (byte)(i * 3 + 1);   // B
            src[i * 4 + 1] = (byte)(i * 5 + 2);   // G
            src[i * 4 + 2] = (byte)(i * 7 + 3);   // R
            src[i * 4 + 3] = (byte)(255 - (i % 50)); // A
        }

        unsafe
        {
            fixed (byte* pSrc = src)
            fixed (byte* pMid = mid)
            fixed (byte* pDst = dst)
            {
                SimdPixelKernels.SwapRedBlue32(pSrc, pMid, count);
                Assert.Equal(src[2], mid[0]);
                Assert.Equal(src[1], mid[1]);
                Assert.Equal(src[0], mid[2]);
                Assert.Equal(src[3], mid[3]);

                SimdPixelKernels.SwapRedBlue32(pMid, pDst, count);
            }
        }

        Assert.Equal(src, dst);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void Simd_Bgr24_NchwFp32_RoundTripExact(bool normalizeSigned, bool swapRb)
    {
        const int w = 37;
        const int h = 19;
        int stride = ((w * 3 + 3) / 4) * 4;
        byte[] src = new byte[stride * h];
        float[] nchw = new float[w * h * 3];
        byte[] dst = new byte[stride * h];

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int off = y * stride + x * 3;
                src[off + 0] = (byte)((x * 13 + y * 7) & 255);
                src[off + 1] = (byte)((x * 17 + y * 11) & 255);
                src[off + 2] = (byte)((x * 23 + y * 3) & 255);
            }
        }

        unsafe
        {
            fixed (byte* pSrc = src)
            fixed (float* pNchw = nchw)
            fixed (byte* pDst = dst)
            {
                SimdPixelKernels.Bgr24ToNchwFp32(pSrc, stride, w, h, pNchw, normalizeSigned, swapRb);
                SimdPixelKernels.NchwFp32ToBgr24(pNchw, w, h, pDst, stride, normalizeSigned, swapRb);
            }
        }

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w * 3; x++)
            {
                Assert.Equal(src[y * stride + x], dst[y * stride + x]);
            }
        }
    }

    [Fact]
    public void Simd_Bgr24_NchwFp16_RoundTripWithinHalfPrecision()
    {
        const int w = 29;
        const int h = 11;
        int stride = ((w * 3 + 3) / 4) * 4;
        byte[] src = new byte[stride * h];
        ushort[] nchw = new ushort[w * h * 3];
        byte[] dst = new byte[stride * h];

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w * 3; x++)
                src[y * stride + x] = (byte)((x * 19 + y * 29) & 255);
        }

        unsafe
        {
            fixed (byte* pSrc = src)
            fixed (ushort* pNchw = nchw)
            fixed (byte* pDst = dst)
            {
                SimdPixelKernels.Bgr24ToNchwFp16(pSrc, stride, w, h, pNchw, false, false);
                SimdPixelKernels.NchwFp16ToBgr24(pNchw, w, h, pDst, stride, false, false);
            }
        }

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w * 3; x++)
            {
                int diff = Math.Abs(src[y * stride + x] - dst[y * stride + x]);
                Assert.True(diff <= 1, $"FP16 sapması yüksek: {diff}");
            }
        }
    }

    [Theory]
    [InlineData("4xNomos8kSCHAT-L.onnx", 4, 3, true, 16, null)]
    [InlineData("4xNomos8kSCHAT-LP.onnx", 4, 3, false, 16, null)]
    [InlineData("4xNomos8kDAT.onnx", 4, 3, false, 32, null)]
    [InlineData("birefnet-matting.onnx", 1, 3, false, 1, 1024)]
    [InlineData("004_grayDN_DFWB_s128w8_SwinIR-M_noise15.onnx", 1, 1, false, 8, null)]
    [InlineData("006_CAR_DFWB_s126w7_SwinIR-M_jpeg20.onnx", 1, 1, false, 7, null)]
    [InlineData("2x-GameUpV2_TSCUNet_op17_fp32.onnx", 2, 15, false, 32, null)]
    [InlineData("safa_v0.5_adaptive.onnx", 2, 6, false, 16, null)]
    [InlineData("rife_v4.9.onnx", 1, 7, false, 32, null)]
    [InlineData("rife_v426_x2.onnx", 1, 3, false, 32, null)]
    [InlineData("rt_ldr.onnx", 1, 3, false, 64, 64)]
    [InlineData("swinir_realsr_x4.onnx", 4, 3, false, 64, 64)]
    public void ModelEngine_ResolveSpec_MatchesArchitecture(
        string fileName,
        int expectedScale,
        int expectedChannels,
        bool expectedFp16,
        int expectedAlign,
        int? expectedFixedW)
    {
        var spec = ModelEngine.ResolveSpec(fileName);
        Assert.Equal(expectedScale, spec.ScaleFactor);
        Assert.Equal(expectedChannels, spec.InputChannels);
        Assert.Equal(expectedFp16, spec.UseFloat16);
        Assert.Equal(expectedAlign, spec.TileAlign);
        Assert.Equal(expectedFixedW, spec.FixedWidth);
    }

    [Fact]
    public void AutoTiler_IgnoresSharedRam_OnDiscreteGpu()
    {
        var dgpuHugeSharedLowLocal = new DeviceEnumerator.DeviceInfo
        {
            DxgiIndex = 0,
            Name = "Test dGPU",
            DeviceType = DeviceEnumerator.DeviceType.dGPU,
            DedicatedVideoMemoryBytes = 12L * 1024 * 1024 * 1024,
            SharedSystemMemoryBytes = 64L * 1024 * 1024 * 1024 // Shared RAM çok yüksek olsa bile sayılmamalı
        };

        var schat = ModelEngine.ResolveSpec("4xNomos8kSCHAT-L.onnx");
        var tightCfg = ModelEngine.GetOptimalTileConfig(dgpuHugeSharedLowLocal, schat, isVideo: false, tileProcessingEnabled: true, availableDedicatedVramMb: 1800);
        var roomyCfg = ModelEngine.GetOptimalTileConfig(dgpuHugeSharedLowLocal, schat, isVideo: false, tileProcessingEnabled: true, availableDedicatedVramMb: 10500);
        var roomyTrt = ModelEngine.GetOptimalTileConfig(dgpuHugeSharedLowLocal, schat, isVideo: false, tileProcessingEnabled: true, availableDedicatedVramMb: 10500, isTensorRt: true);

        Assert.True(tightCfg.TileSize <= 128, $"Düşük boş VRAM'de sıkı karo bekleniyordu, gelen={tightCfg.TileSize}");
        Assert.True(roomyCfg.TileSize > tightCfg.TileSize && roomyCfg.TileSize >= 208, $"Geniş VRAM'de daha büyük karo bekleniyordu, gelen={roomyCfg.TileSize}");
        Assert.True(roomyTrt.TileSize >= 256, $"TensorRT ile daha büyük karo bekleniyordu, gelen={roomyTrt.TileSize}");
    }

    [Fact]
    public void CpuTopology_ReportsValidPhysicalAndSimdCounts()
    {
        var topo = CpuTopologyScheduler.Topology;
        Assert.True(topo.PhysicalCoreCount >= 1);
        Assert.True(topo.LogicalCoreCount >= topo.PhysicalCoreCount);
        Assert.Equal(topo.PhysicalCoreCount, CpuTopologyScheduler.OptimalSimdWorkers);
        Assert.False(string.IsNullOrWhiteSpace(SimdPixelKernels.ActiveIsaName));
    }

    [Fact]
    public void ImageProcessor_SaveWithOptions_SelectsExpectedFormat()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Tests_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            using var bmp24 = new Bitmap(16, 16, PixelFormat.Format24bppRgb);
            using var bmp32 = new Bitmap(16, 16, PixelFormat.Format32bppArgb);
            using (var g = Graphics.FromImage(bmp32))
                g.Clear(Color.FromArgb(128, 255, 100, 50));

            string pngPath = ImageProcessor.SaveWithOptions(bmp24, Path.Combine(tmpDir, "out_lossless"), losslessCompression: true, lossyCompression: false, quality: 95);
            string jpgPath = ImageProcessor.SaveWithOptions(bmp24, Path.Combine(tmpDir, "out_lossy_rgb"), losslessCompression: false, lossyCompression: true, quality: 82);
            string webpPath = ImageProcessor.SaveWithOptions(bmp32, Path.Combine(tmpDir, "out_lossy_alpha"), losslessCompression: false, lossyCompression: true, quality: 85);

            Assert.EndsWith(".png", pngPath);
            Assert.EndsWith(".jpg", jpgPath);
            Assert.EndsWith(".webp", webpPath);
            Assert.True(File.Exists(pngPath));
            Assert.True(File.Exists(jpgPath));
            Assert.True(File.Exists(webpPath));
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void AllModelsOnDisk_ClassifyAndResolveCleanly()
    {
        string modelsDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "src", "main", "models-onnx"));
        if (!Directory.Exists(modelsDir))
            return;

        var files = Directory.GetFiles(modelsDir, "*.onnx", SearchOption.TopDirectoryOnly);
        Assert.True(files.Length >= 50, $"Beklenen model sayısı en az 50, bulunan={files.Length}");

        foreach (var f in files)
        {
            var item = ModelCatalog.Classify(f, f);
            var spec = ModelEngine.ResolveSpec(f);
            Assert.False(string.IsNullOrWhiteSpace(item.DisplayName));
            Assert.True(spec.ScaleFactor >= 1);
            Assert.True(spec.InputChannels >= 1);
            Assert.True(spec.TileAlign >= 1);
        }
    }

    [Fact]
    public async Task CpuTopologyScheduler_GuiAndEngineWorkpoolsAreIsolatedAndDeadlockFree()
    {
        Assert.NotSame(CpuTopologyScheduler.GuiScheduler, CpuTopologyScheduler.EngineScheduler);
        Assert.Same(CpuTopologyScheduler.EngineScheduler, CpuTopologyScheduler.EngineParallelOptions.TaskScheduler);

        var guiInfo = await CpuTopologyScheduler.RunOnGuiAsync(() =>
            (IsTp: Thread.CurrentThread.IsThreadPoolThread, Scheduler: TaskScheduler.Current));
        var engineInfo = await CpuTopologyScheduler.RunOnEngineAsync(() =>
            (IsTp: Thread.CurrentThread.IsThreadPoolThread, Scheduler: TaskScheduler.Current));

        Assert.False(guiInfo.IsTp);
        Assert.False(engineInfo.IsTp);
        Assert.Same(CpuTopologyScheduler.GuiScheduler, guiInfo.Scheduler);
        Assert.Same(CpuTopologyScheduler.EngineScheduler, engineInfo.Scheduler);

        using var engineEntered = new ManualResetEventSlim(false);
        using var guiCompleted = new ManualResetEventSlim(false);
        var engineBusyTask = CpuTopologyScheduler.RunOnEngineAsync(() =>
        {
            engineEntered.Set();
            Assert.True(guiCompleted.Wait(TimeSpan.FromSeconds(5)), "GUI workpool should remain independent while Engine workpool is occupied.");

            long partial = 0;
            object gate = new();
            Parallel.For(0, 64, CpuTopologyScheduler.EngineParallelOptions,
                () => 0L,
                (i, _, acc) => acc + i,
                acc => { lock (gate) partial += acc; });
            return partial;
        });

        Assert.True(engineEntered.Wait(TimeSpan.FromSeconds(5)));

        var guiTasks = Enumerable.Range(0, 8)
            .Select(i => CpuTopologyScheduler.RunOnGuiAsync(() => i * 2))
            .ToArray();
        int[] guiResults = await Task.WhenAll(guiTasks);
        guiCompleted.Set();

        long sum = await engineBusyTask;
        Assert.Equal(2016L, sum);
        Assert.Equal(new[] { 0, 2, 4, 6, 8, 10, 12, 14 }, guiResults);
    }

    [Theory]
    [InlineData("h264", "libx264")]
    [InlineData("hevc", "libx265")]
    [InlineData("vp9", "libvpx-vp9")]
    [InlineData("h264_nvenc", "h264_nvenc")]
    [InlineData("", "libx264")]
    public void VideoProcessor_ResolveEncoderName_NormalizesAliases(string input, string expected)
    {
        Assert.Equal(expected, VideoProcessor.ResolveEncoderName(input));
    }

    [Fact]
    public void VideoProcessor_GetSupportedCodecs_UsesActualEncoderNames()
    {
        var codecs = VideoProcessor.GetSupportedCodecs();
        Assert.DoesNotContain(codecs, c => c.codecName is "h264" or "hevc" or "vp9");
        Assert.Contains(codecs, c => c.codecName == "libx264");
        Assert.Contains(codecs, c => c.codecName == "libx265");
        Assert.Contains(codecs, c => c.codecName == "libvpx-vp9");
    }

    [Fact]
    public void Ffmpeg10BitVideoWriter_WritesValid10BitMp4()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_10BitTests_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string outPath = Path.Combine(tmpDir, "test_10bit.mp4");
            var settings = VideoProcessor.EncoderSettings.HighQuality with
            {
                CodecName = "libx265",
                PixelFormat = "yuv420p10le",
                Preset = FFMediaToolkit.Encoding.EncoderPreset.UltraFast,
                GopSize = 10
            };

            byte[] rgba = new byte[64 * 64 * 4];
            for (int i = 0; i < rgba.Length; i += 4)
            {
                rgba[i] = 120;
                rgba[i + 1] = 180;
                rgba[i + 2] = 240;
                rgba[i + 3] = 255;
            }

            using (var writer = new Ffmpeg10BitVideoWriter(outPath, 64, 64, 30, settings))
            {
                writer.WriteFrameRgba32(rgba);
                writer.WriteFrameRgba32(rgba);
                writer.WriteFrameRgba32(rgba);
                writer.Finish();
            }

            Assert.True(File.Exists(outPath));
            Assert.True(new FileInfo(outPath).Length > 0);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void ModelEngine_BuildZeroProbeInputs_MatchesFp16AndMultiInputSpecs()
    {
        var fp16Spec = ModelEngine.ResolveSpec("4xNomos8kSCHAT-L.onnx");
        var fp16Inputs = ModelEngine.BuildZeroProbeInputs(fp16Spec, 128, 128);
        Assert.Single(fp16Inputs);
        Assert.Equal(fp16Spec.InputName, fp16Inputs[0].Name);

        var rifeSpec = ModelEngine.ResolveSpec("rife_v426_x2.onnx");
        var rifeInputs = ModelEngine.BuildZeroProbeInputs(rifeSpec, 64, 64);
        Assert.NotEmpty(rifeInputs);
    }

    [Fact]
    public void Ffmpeg10BitVideoWriter_Rgba64_And_D3d11Decoder_RoundTrip()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Rgba64_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string outPath = Path.Combine(tmpDir, "test_16to10bit.mp4");
            var settings = VideoProcessor.EncoderSettings.HighQuality with
            {
                CodecName = "libx265",
                PixelFormat = "yuv420p10le",
                Preset = FFMediaToolkit.Encoding.EncoderPreset.UltraFast,
                GopSize = 10
            };

            ushort[] rgba64 = new ushort[64 * 64 * 4];
            for (int i = 0; i < rgba64.Length; i += 4)
            {
                rgba64[i] = 48000;
                rgba64[i + 1] = 24000;
                rgba64[i + 2] = 12000;
                rgba64[i + 3] = 65535;
            }

            using (var writer = new Ffmpeg10BitVideoWriter(outPath, 64, 64, 30, settings))
            {
                writer.WriteFrameRgba64(rgba64);
                writer.WriteFrameRgba64(rgba64);
                writer.WriteFrameRgba64(rgba64);
                writer.Finish();
            }

            Assert.True(File.Exists(outPath));
            Assert.True(new FileInfo(outPath).Length > 0);

            using var decoder = new FfmpegD3d11VideoDecoder(outPath);
            Assert.Equal(64, decoder.Width);
            Assert.Equal(64, decoder.Height);
            Assert.True(decoder.TryReadNextFrame(out var frame));
            Assert.NotNull(frame);
            frame!.Dispose();
            Assert.True(decoder.TrySeekTo(TimeSpan.Zero, out var seekFrame));
            Assert.NotNull(seekFrame);
            seekFrame!.Dispose();
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void VideoProcessor_ComputeSceneCutScore_DetectsHardCut()
    {
        using var dark = new Bitmap(32, 32, PixelFormat.Format32bppArgb);
        using var bright = new Bitmap(32, 32, PixelFormat.Format32bppArgb);
        using (var g = Graphics.FromImage(dark)) g.Clear(Color.Black);
        using (var g = Graphics.FromImage(bright)) g.Clear(Color.White);

        Assert.True(VideoProcessor.ComputeSceneCutScore(dark, dark) < 0.01f);
        Assert.True(VideoProcessor.ComputeSceneCutScore(dark, bright) > 0.95f);
    }

    [Fact]
    public void VideoProcessor_CheckpointAndConcatenateSegments_ProducesMergedMp4()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Cp_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string seg0 = Path.Combine(tmpDir, "out.mp4.part_0.mp4");
            string seg1 = Path.Combine(tmpDir, "out.mp4.part_1.mp4");
            string finalPath = Path.Combine(tmpDir, "out.mp4");

            var settings = VideoProcessor.EncoderSettings.HighQuality with
            {
                CodecName = "libx265",
                PixelFormat = "yuv420p10le",
                Preset = FFMediaToolkit.Encoding.EncoderPreset.UltraFast,
                GopSize = 10
            };
            ushort[] rgba64 = new ushort[64 * 64 * 4];
            Array.Fill(rgba64, (ushort)32768);

            foreach (var seg in new[] { seg0, seg1 })
            {
                using var w = new Ffmpeg10BitVideoWriter(seg, 64, 64, 30, settings);
                w.WriteFrameRgba64(rgba64);
                w.WriteFrameRgba64(rgba64);
                w.Finish();
            }

            var cp = new VideoProcessor.VideoCheckpoint("in.mp4", finalPath, "model.onnx", 2, 2, 4, new List<string> { seg0 });
            VideoProcessor.SaveCheckpoint(cp);
            var loaded = VideoProcessor.TryLoadCheckpoint(finalPath);
            Assert.NotNull(loaded);
            Assert.Equal(2, loaded!.CompletedFrames);

            VideoProcessor.ConcatenateMp4Segments(new[] { seg0, seg1 }, finalPath);
            Assert.True(File.Exists(finalPath));
            Assert.True(new FileInfo(finalPath).Length > 0);
            VideoProcessor.DeleteCheckpoint(finalPath, deleteSegments: true);
            Assert.Null(VideoProcessor.TryLoadCheckpoint(finalPath));
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Theory]
    [InlineData(PngCompressionMode.Balanced)]
    [InlineData(PngCompressionMode.Maximum)]
    public void ParallelPngWriter_RoundTripsPixelExact(PngCompressionMode mode)
    {
        string path = Path.Combine(Path.GetTempPath(), "ppng_" + Guid.NewGuid().ToString("N") + ".png");
        try
        {
            using var bmp = new Bitmap(301, 517, PixelFormat.Format24bppRgb);
            var rnd = new Random(7);
            for (int y = 0; y < bmp.Height; y++)
                for (int x = 0; x < bmp.Width; x++)
                    bmp.SetPixel(x, y, Color.FromArgb(rnd.Next(256), (x * 3) & 255, (y * 5) & 255));

            ParallelPngWriter.Save(bmp, path, mode);

            using var loaded = new Bitmap(path);
            Assert.Equal(bmp.Width, loaded.Width);
            Assert.Equal(bmp.Height, loaded.Height);
            for (int y = 0; y < bmp.Height; y += 7)
                for (int x = 0; x < bmp.Width; x += 5)
                    Assert.Equal(bmp.GetPixel(x, y).ToArgb(), loaded.GetPixel(x, y).ToArgb());

            using var img = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(path);
            Assert.Equal(301, img.Width);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void ModelEngine_RawRgba32Input_And_Rgba64Resize_WorkWithoutBitmap()
    {
        var spec = ModelEngine.ResolveSpec("4x-UltraSharp-fp32-opset14.onnx");
        byte[] rgba32 = new byte[16 * 16 * 4];
        Array.Fill(rgba32, (byte)200);
        var inputs = ModelEngine.BuildInputTensorsFromRgba32(rgba32, 16, 16, 0, 0, 16, 16, 16, 16, spec);
        Assert.Single(inputs);

        ushort[] src64 = new ushort[16 * 16 * 4];
        Array.Fill(src64, (ushort)50000);
        ushort[] dst64 = new ushort[8 * 8 * 4];
        ModelEngine.ResizeRgba64Bilinear(src64, 16, 16, dst64, 8, 8);
        Assert.Equal((ushort)50000, dst64[0]);
        Assert.Equal((ushort)65535, dst64[3]);
    }

    [Theory]
    [InlineData(1024, 256)]
    [InlineData(960, 480)]
    public void AudioDsp_StftIstft_RoundTripExact(int fftSize, int hopSize)
    {
        int len = 12000;
        float[] sig = new float[len];
        for (int i = 0; i < len; i++)
            sig[i] = 0.5f * MathF.Sin(2f * MathF.PI * 440f * i / 48000f)
                   + 0.25f * MathF.Cos(2f * MathF.PI * 6000f * i / 48000f);

        var stft = AudioDsp.ComputeStft(sig, fftSize, hopSize, centerPad: true);
        float[] rec = AudioDsp.ComputeIstft(stft.Real, stft.Imag, stft.NumFrames, fftSize, hopSize, len, centerPad: true);

        Assert.Equal(len, rec.Length);
        double maxErr = 0.0;
        for (int i = fftSize; i < len - fftSize; i++)
        {
            double err = Math.Abs(sig[i] - rec[i]);
            if (err > maxErr) maxErr = err;
        }
        Assert.True(maxErr < 1e-3, $"STFT/iSTFT yeniden oluşturma hatası yüksek (FFT={fftSize}): {maxErr}");
    }

    [Fact]
    public void AudioProcessor_LibSoxr_Resample48kTo96k_28Bit_ProducesValidFlacAndWav()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_AudioSoxr_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            const int srIn = 48000;
            const int samples = 48000; // 1 saniye stereo
            float[] left = new float[samples];
            float[] right = new float[samples];
            for (int i = 0; i < samples; i++)
            {
                left[i] = 0.5f * MathF.Sin(2f * MathF.PI * 1000f * i / srIn);
                right[i] = 0.5f * MathF.Sin(2f * MathF.PI * 2500f * i / srIn);
            }
            float[][] stereo = { left, right };

            string flacPath = Path.Combine(tmpDir, "master_96k.flac");
            var flacSettings = new AudioProcessingSettings(TargetSampleRate: 96000, BitDepth: 24, OutputFormat: "flac", UseLibSoxr: true, SoxrPrecision: 28.0);
            AudioProcessor.EncodeAudioFile(flacPath, stereo, srIn, flacSettings);

            Assert.True(File.Exists(flacPath));
            var flacInfo = AudioProcessor.GetAudioInfo(flacPath);
            Assert.NotNull(flacInfo);
            Assert.Equal(96000, flacInfo!.SampleRate);
            Assert.Equal(2, flacInfo.Channels);

            string wavPath = Path.Combine(tmpDir, "master_96k_28sox.wav");
            var wavSettings = new AudioProcessingSettings(TargetSampleRate: 96000, BitDepth: 28, OutputFormat: "wav", UseLibSoxr: true, SoxrPrecision: 28.0);
            AudioProcessor.EncodeAudioFile(wavPath, stereo, srIn, wavSettings);

            var decodedWav = AudioProcessor.DecodeAudioFile(wavPath);
            Assert.Equal(96000, decodedWav.OriginalSampleRate);
            Assert.Equal(2, decodedWav.Channels.Length);
            Assert.True(decodedWav.Channels[0].Length > 90000);

            using var bmp = AudioDsp.RenderSpectrumBitmap(decodedWav.Channels[0], 96000, "Test Spectrum", "96 kHz SoX 28-bit", left, 48000, 640, 360);
            Assert.Equal(640, bmp.Width);
            Assert.Equal(360, bmp.Height);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void ModelCatalog_SeparatesAudioAndVisualModels_AndHidesCompanions()
    {
        var bwe = ModelCatalog.Classify("ap_bwe_8k_48k.onnx", "ap_bwe_8k_48k.onnx");
        var moss = ModelCatalog.Classify("mossformer2_sr_48k.onnx", "mossformer2_sr_48k.onnx");
        var vf = ModelCatalog.Classify("analysis.onnx", "analysis.onnx");
        var hush = ModelCatalog.Classify("hush-v3.onnx", "hush-v3.onnx");
        var dat = ModelCatalog.Classify("4xNomos8kDAT.onnx", "4xNomos8kDAT.onnx");
        var rife = ModelCatalog.Classify("rife_v4.9.onnx", "rife_v4.9.onnx");

        Assert.True(ModelCatalog.IsAudioModel(bwe));
        Assert.True(ModelCatalog.IsAudioModel(moss));
        Assert.True(ModelCatalog.IsAudioModel(vf));
        Assert.True(ModelCatalog.IsAudioModel(hush));
        Assert.False(ModelCatalog.IsAudioModel(dat));
        Assert.False(ModelCatalog.IsAudioModel(rife));

        Assert.True(ModelCatalog.IsHiddenCompanionModel("vocoder.onnx"));
        Assert.True(ModelCatalog.IsHiddenCompanionModel("decoder_1.onnx"));
        Assert.True(ModelCatalog.IsHiddenCompanionModel("spec_head.onnx"));
        Assert.True(ModelCatalog.IsHiddenCompanionModel("bigvgan.onnx"));
        Assert.True(ModelCatalog.IsHiddenCompanionModel("feature_extractor.onnx"));
        Assert.False(ModelCatalog.IsHiddenCompanionModel("ap_bwe_12k_48k.onnx"));
    }

    [Fact]
    public void BatchDirectoryScanner_ExcludesUncheckedFiles_AcrossAllModes()
    {
        string root = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_BatchTree_" + Guid.NewGuid().ToString("N"));
        string subA = Path.Combine(root, "SubA");
        string subB = Path.Combine(root, "SubB");
        Directory.CreateDirectory(subA);
        Directory.CreateDirectory(subB);

        try
        {
            string img1 = Path.Combine(subA, "a.png");
            string img2 = Path.Combine(subB, "b.webp");
            string vid1 = Path.Combine(subA, "clip.mp4");
            string aud1 = Path.Combine(subA, "track1.mp3");
            string aud2 = Path.Combine(subB, "track2.flac");

            File.WriteAllBytes(img1, new byte[] { 1 });
            File.WriteAllBytes(img2, new byte[] { 1 });
            File.WriteAllBytes(vid1, new byte[] { 1 });
            File.WriteAllBytes(aud1, new byte[] { 1 });
            File.WriteAllBytes(aud2, new byte[] { 1 });

            var excluded = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { img2, aud1 };

            var imgs = BatchDirectoryScanner.EnumerateSupportedFiles(root, "Image", excluded);
            Assert.Single(imgs);
            Assert.Equal(img1, imgs[0]);

            var vids = BatchDirectoryScanner.EnumerateSupportedFiles(root, "Video", excluded);
            Assert.Single(vids);
            Assert.Equal(vid1, vids[0]);

            var auds = BatchDirectoryScanner.EnumerateSupportedFiles(root, "Audio", excluded);
            Assert.Equal(2, auds.Count); // aud2 (.flac) + vid1 (.mp4 video-ses ayıklama)
            Assert.Contains(aud2, auds);
            Assert.Contains(vid1, auds);
            Assert.DoesNotContain(aud1, auds);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void BatchTreeForm_PaintsFilesAndFolders_WithoutDisposingTreeFont()
    {
        string root = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_TreeUi_" + Guid.NewGuid().ToString("N"));
        string sub = Path.Combine(root, "Sub");
        Directory.CreateDirectory(sub);
        try
        {
            File.WriteAllBytes(Path.Combine(sub, "track1.mp3"), new byte[] { 1 });
            File.WriteAllBytes(Path.Combine(sub, "track2.flac"), new byte[] { 1 });
            File.WriteAllBytes(Path.Combine(root, "root.wav"), new byte[] { 1 });

            using var form = new BatchTreeForm(root, "Audio");
            form.ShowInTaskbar = false;
            form.WindowState = FormWindowState.Minimized;
            form.Show();
            Application.DoEvents();
            form.Refresh();
            Application.DoEvents();
            form.Close();
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ImageProcessor_ExplicitFormats_TiffAndTga_SaveAndLoad()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_ImgFmt_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        string prev = ImageProcessor.PreferredOutputFormat;
        try
        {
            using var bmp = new Bitmap(24, 24, PixelFormat.Format24bppRgb);
            ImageProcessor.PreferredOutputFormat = "tiff";
            string tiffPath = ImageProcessor.SaveWithOptions(bmp, Path.Combine(tmpDir, "out_tiff"), true, false, 95);
            Assert.EndsWith(".tiff", tiffPath);
            Assert.True(File.Exists(tiffPath));

            ImageProcessor.PreferredOutputFormat = "tga";
            string tgaPath = ImageProcessor.SaveWithOptions(bmp, Path.Combine(tmpDir, "out_tga"), true, false, 95);
            Assert.EndsWith(".tga", tgaPath);
            Assert.True(File.Exists(tgaPath));
        }
        finally
        {
            ImageProcessor.PreferredOutputFormat = prev;
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void AudioProcessor_WavPack_Mp3_Aac_EncodeAndInspectCleanly()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_AudFmt_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            float[] mono = new float[24000];
            for (int i = 0; i < mono.Length; i++)
                mono[i] = 0.4f * MathF.Sin(2f * MathF.PI * 880f * i / 48000f);
            float[][] ch = { mono, mono };

            string wvPath = Path.Combine(tmpDir, "out.wv");
            AudioProcessor.EncodeAudioFile(wvPath, ch, 48000, new AudioProcessingSettings(96000, 28, "wavpack", true, 28.0));
            Assert.Equal(96000, AudioProcessor.GetAudioInfo(wvPath)?.SampleRate);

            string mp3Path = Path.Combine(tmpDir, "out.mp3");
            AudioProcessor.EncodeAudioFile(mp3Path, ch, 48000, new AudioProcessingSettings(96000, 24, "mp3", true, 24.0));
            Assert.Equal(48000, AudioProcessor.GetAudioInfo(mp3Path)?.SampleRate);

            string aacPath = Path.Combine(tmpDir, "out.m4a");
            AudioProcessor.EncodeAudioFile(aacPath, ch, 48000, new AudioProcessingSettings(96000, 24, "aac", true, 24.0));
            Assert.True(new FileInfo(aacPath).Length > 0);

            // Meta veri etiketlerinin korunması
            var tags = new Dictionary<string, string> { ["artist"] = "Halloween Studio", ["title"] = "Spooky Test" };
            string taggedFlac = Path.Combine(tmpDir, "tagged.flac");
            AudioProcessor.EncodeAudioFile(taggedFlac, ch, 48000, new AudioProcessingSettings(48000, 24, "flac", false), tags);
            var decodedTagged = AudioProcessor.DecodeAudioFile(taggedFlac);
            Assert.NotNull(decodedTagged.MetadataTags);
            Assert.Equal("Halloween Studio", decodedTagged.MetadataTags!["artist"]);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void AppSettingsStore_ResolveOutputConflict_HandlesSkipAndAutoRename()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Conflict_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string baseFile = Path.Combine(tmpDir, "photo_upscaled_4x.png");
            File.WriteAllBytes(baseFile, new byte[] { 1 });

            // 1. Üzerine yazma açık (skipExisting = false)
            string ow = AppSettingsStore.ResolveOutputConflict(baseFile, skipExisting: false, autoRename: false, out bool skip1);
            Assert.False(skip1);
            Assert.Equal(baseFile, ow);

            // 2. Atla (skipExisting = true, autoRename = false)
            string skipped = AppSettingsStore.ResolveOutputConflict(baseFile, skipExisting: true, autoRename: false, out bool skip2);
            Assert.True(skip2);
            Assert.Equal(baseFile, skipped);

            // 3. Otomatik numaralandır (skipExisting = true, autoRename = true)
            string ren2 = AppSettingsStore.ResolveOutputConflict(baseFile, skipExisting: true, autoRename: true, out bool skip3);
            Assert.False(skip3);
            Assert.EndsWith("_2.png", ren2);

            File.WriteAllBytes(ren2, new byte[] { 1 });
            string ren3 = AppSettingsStore.ResolveOutputConflict(baseFile, skipExisting: true, autoRename: true, out bool skip4);
            Assert.False(skip4);
            Assert.EndsWith("_3.png", ren3);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void TelemetryStore_TracksCountsAndPersistsCleanly()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Telemetry_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        string prevPath = TelemetryStore.StoragePath;
        try
        {
            string testJson = Path.Combine(tmpDir, "telemetry.json");
            TelemetryStore.UseCustomPathForTests(testJson);
            TelemetryStore.Reset();

            TelemetryStore.RecordImageCompleted("UltraSharp", "DirectML", 4.2, 8);
            TelemetryStore.RecordVideoCompleted("Nomos", "DirectML", 12.5, 120, isFrameInterpolation: false);
            TelemetryStore.RecordVideoCompleted("RIFE v4.9", "DirectML", 6.0, 240, isFrameInterpolation: true);
            TelemetryStore.RecordAudioCompleted("MossFormer2", "CPU", 3.1, 90.0);
            TelemetryStore.RecordBatchCompleted();
            TelemetryStore.RecordSkipped(2);
            TelemetryStore.RecordCancelled();
            TelemetryStore.RecordFailed();

            // Diskten tekrar yükleme testi
            TelemetryStore.UseCustomPathForTests(testJson);
            var snap = TelemetryStore.GetSnapshot();
            Assert.Equal(1, snap.TotalImagesUpscaled);
            Assert.Equal(1, snap.TotalVideosUpscaled);
            Assert.Equal(1, snap.TotalFrameInterpolations);
            Assert.Equal(1, snap.TotalAudioProcessed);
            Assert.Equal(1, snap.TotalBatchJobs);
            Assert.Equal(2, snap.TotalSkippedFiles);
            Assert.Equal(1, snap.TotalCancelledJobs);
            Assert.Equal(1, snap.TotalFailedJobs);
            Assert.Equal(360, snap.TotalVideoFramesProcessed);
            Assert.Equal(8, snap.TotalTilesProcessed);
            Assert.Equal(4, snap.TotalCompletedOperations);
            Assert.Equal(3, snap.BackendUsage["DirectML"]);
            Assert.Equal(1, snap.BackendUsage["CPU"]);
            Assert.True(File.Exists(testJson));
        }
        finally
        {
            TelemetryStore.UseCustomPathForTests(prevPath);
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void HalloweenTheme_ExtractIconSize_ReturnsCrispRequestedSize()
    {
        using var icon = HalloweenTheme.LoadEmbeddedIcon();
        Assert.NotNull(icon);
        using var bmp64 = HalloweenTheme.ExtractIconSize(icon!, 64);
        Assert.Equal(64, bmp64.Width);
        Assert.Equal(64, bmp64.Height);
        using var bmp256 = HalloweenTheme.ExtractIconSize(icon!, 256);
        Assert.Equal(256, bmp256.Width);
        Assert.Equal(256, bmp256.Height);
    }

    [Fact]
    public async Task CliRunner_HandlesHelpVersionEnvAndUnknownCommand()
    {
        Assert.True(CliRunner.ShouldRunCli(new[] { "--help" }));
        Assert.True(CliRunner.ShouldRunCli(new[] { "image", "-i", "a.png" }));
        Assert.False(CliRunner.ShouldRunCli(Array.Empty<string>()));
        Loc.Initialize("tr");

        var origOut = Console.Out;
        var origErr = Console.Error;
        using var swOut = new StringWriter();
        using var swErr = new StringWriter();
        try
        {
            Console.SetOut(swOut);
            Console.SetError(swErr);

            Assert.Equal(0, await CliRunner.RunAsync(new[] { "--help" }));
            Assert.Contains("LAIU", swOut.ToString());
            Assert.Contains("LAIU_MODEL", swOut.ToString());

            Assert.Equal(0, await CliRunner.RunAsync(new[] { "--version" }));
            Assert.Equal(0, await CliRunner.RunAsync(new[] { "env" }));
            Assert.Equal(2, await CliRunner.RunAsync(new[] { "nonexistent-cmd" }));
        }
        finally
        {
            Console.SetOut(origOut);
            Console.SetError(origErr);
        }
    }

    [Fact]
    public void AppLogger_WritesStructuredRollingLogFile()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "LocalAIUpscaler_Logs_" + Guid.NewGuid().ToString("N"));
        string prevDir = AppLogger.LogDirectory;
        bool prevConsole = AppLogger.ConsoleOutputEnabled;
        try
        {
            AppLogger.UseCustomDirectoryForTests(tmpDir);
            AppLogger.ConsoleOutputEnabled = false;
            AppLogger.FileLoggingEnabled = true;

            AppLogger.Info("Test event line");
            AppLogger.Warn("Test warning line");
            string logPath = AppLogger.CurrentLogFilePath;
            AppLogger.FlushAndClose();

            Assert.True(File.Exists(logPath));
            string text = File.ReadAllText(logPath);
            Assert.Contains("[INFO ] Test event line", text);
            Assert.Contains("[WARN ] Test warning line", text);
        }
        finally
        {
            AppLogger.UseCustomDirectoryForTests(prevDir);
            AppLogger.ConsoleOutputEnabled = prevConsole;
            if (Directory.Exists(tmpDir))
                Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void SimdMatrix_SmartWidth_And_Kernels_MatchScalarExact()
    {
        // Akıllı genişlik seçimi: kısa veride gereksiz 256/512-bit seçilmemeli
        Assert.Equal(SimdWidth.Scalar, SimdMatrix.SelectOptimalWidth(4, SimdOpKind.FloatArithmetic));
        Assert.Equal(SimdWidth.Scalar, SimdMatrix.SelectOptimalWidth(10, SimdOpKind.ByteShuffle));
        Assert.NotEqual(SimdWidth.W512, SimdMatrix.SelectOptimalWidth(128, SimdOpKind.FloatArithmetic));
        Assert.NotEqual(SimdWidth.W512, SimdMatrix.SelectOptimalWidth(100, SimdOpKind.ByteShuffle));

        // Çoklu boyutlarda (skaler, 128, 256, 512/büyük) skaler referans ile tam eşleşme
        int[] sizes = { 3, 17, 129, 4099 };
        var rnd = new Random(42);
        foreach (int n in sizes)
        {
            float[] a = new float[n];
            float[] b = new float[n];
            float[] dst = new float[n];
            float[] scaled = new float[n];
            for (int i = 0; i < n; i++)
            {
                a[i] = (float)(rnd.NextDouble() * 2.0 - 1.0);
                b[i] = (float)(rnd.NextDouble() * 2.0 - 1.0);
                scaled[i] = a[i];
            }

            // PeakAbs
            float expectedPeak = a.Max(x => MathF.Abs(x));
            Assert.InRange(Math.Abs(SimdMatrix.ComputePeakAbs(a) - expectedPeak), 0f, 1e-5f);

            // DotProduct & RMS
            double expectedDot = 0.0;
            for (int i = 0; i < n; i++) expectedDot += a[i] * b[i];
            Assert.InRange(Math.Abs(SimdMatrix.DotProduct(a, b) - expectedDot), 0.0, 1e-2);

            double expectedSumSq = 0.0;
            for (int i = 0; i < n; i++) expectedSumSq += a[i] * a[i];
            float expectedRms = MathF.Sqrt((float)(expectedSumSq / n));
            Assert.InRange(Math.Abs(SimdMatrix.ComputeRms(a) - expectedRms), 0f, 1e-4f);

            // ScaleAndClamp
            SimdMatrix.ScaleAndClamp(scaled, 1.5f, -0.8f, 0.8f);
            for (int i = 0; i < n; i++)
                Assert.InRange(Math.Abs(scaled[i] - Math.Clamp(a[i] * 1.5f, -0.8f, 0.8f)), 0f, 1e-5f);

            // BlendBuffers
            SimdMatrix.BlendBuffers(a, b, dst, 0.35f);
            for (int i = 0; i < n; i++)
                Assert.InRange(Math.Abs(dst[i] - (a[i] * 0.35f + b[i] * 0.65f)), 0f, 1e-5f);
        }

        string desc = SimdMatrix.DescribeMatrix();
        Assert.False(string.IsNullOrWhiteSpace(desc));
    }

    [Fact]
    public void AutoUpdater_ParsesSemanticTagsCleanly()
    {
        Assert.Equal(new Version(1, 2, 0), AutoUpdater.ParseTagVersion("v1.2.0"));
        Assert.Equal(new Version(2, 0, 1), AutoUpdater.ParseTagVersion("V2.0.1-beta.1"));
        Assert.Null(AutoUpdater.ParseTagVersion("invalid-tag"));
    }

    [Fact]
    public void Matting_OutsideInFloodFill_PreservesEnclosedInteriorPocket()
    {
        const int size = 32;
        using var src = new Bitmap(size, size, PixelFormat.Format32bppArgb);
        float[] matte = new float[size * size];

        // Outer ring = background (0), thick square object = foreground (1), inner enclosed hole = 0
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                src.SetPixel(x, y, Color.FromArgb(255, 200, 120, 80));
                bool inOuterSquare = x >= 6 && x <= 25 && y >= 6 && y <= 25;
                bool inInnerPocket = x >= 13 && x <= 18 && y >= 13 && y <= 18;
                matte[y * size + x] = (inOuterSquare && !inInnerPocket) ? 1.0f : 0.0f;
            }
        }

        using var outBmp = ModelEngine.ApplyMattingWithForegroundEstimation(src, matte, size, size, alphaCutoutMode: 2, bleedThresholdPercent: 100);
        Assert.Equal(0, outBmp.GetPixel(0, 0).A);       // Exterior must be transparent
        Assert.Equal(255, outBmp.GetPixel(8, 8).A);     // Object ring must be opaque
        Assert.Equal(255, outBmp.GetPixel(15, 15).A);   // Enclosed interior pocket must stay solid 255
    }

    [Fact]
    public void CliUi_RendersBarSparklineAndTelemetryCleanly()
    {
        string bar = CliUi.RenderBar(50.0, 20);
        Assert.False(string.IsNullOrWhiteSpace(bar));
        Assert.Contains("[", bar);
        Assert.Contains("]", bar);

        var (cpu, appRam, sysUsed, sysTot, sysPct) = CliUi.SampleCpuAndRam();
        Assert.InRange(cpu, 0.0, 100.0);
        Assert.True(appRam > 0);
        Assert.True(sysTot >= sysUsed);
        Assert.InRange(sysPct, 0.0, 100.0);

        string spark = CliUi.RenderSparkline(new double[] { 0, 25, 50, 75, 100 });
        Assert.Equal(5, spark.Length);

        // Halloween 24-bit TrueColor ANSI theme verification (Witch Purple -> Pumpkin Orange)
        string coloredBar = CliUi.RenderBar(75.0, 20, forceColor: true);
        Assert.Contains("\x1b[38;2;138;43;226m", coloredBar); // WitchPurple start
        Assert.Contains("\x1b[38;2;58;44;78m", coloredBar);   // BorderDark empty track
        string banner = CliUi.RenderBannerBox("LAIU", "Halloween CLI", width: 40, forceColor: true);
        Assert.Contains("\x1b[1;38;2;255;132;0m", banner);    // Pumpkin bold title
        Assert.Contains("╭", banner);
        Assert.Contains("╰", banner);
    }

    [Fact]
    public void AudioDsp_ZeroPaddedHannWindow_MatchesApBwe320Spec()
    {
        float[] win = AudioDsp.CreateZeroPaddedPeriodicHannWindow(1024, 320);
        Assert.Equal(1024, win.Length);
        Assert.Equal(0f, win[0]);
        Assert.Equal(0f, win[351]);
        Assert.True(win[512] > 0.99f);
        Assert.Equal(0f, win[672]);
        Assert.Equal(0f, win[1023]);

        // Round-trip STFT/iSTFT with AP-BWE (nFft=1024, win=320, hop=80)
        int n = 4800;
        float[] sig = new float[n];
        for (int i = 0; i < n; i++)
            sig[i] = 0.4f * MathF.Sin(2f * MathF.PI * 1000f * i / 48000f);

        var stft = AudioDsp.ComputeStft(sig, 1024, 80, centerPad: true, customWindow: win);
        float[] rec = AudioDsp.ComputeIstft(stft.Real, stft.Imag, stft.NumFrames, 1024, 80, n, centerPad: true, customWindow: win);

        double maxErr = 0;
        for (int i = 320; i < n - 320; i++)
            maxErr = Math.Max(maxErr, Math.Abs(sig[i] - rec[i]));
        Assert.True(maxErr < 1e-3, $"AP-BWE 320-pt STFT/iSTFT round-trip error too large: {maxErr}");
    }

    [Fact]
    public void AudioDsp_SpectralCrossoverPatch_PreservesBasebandAndBlocksScreeching()
    {
        const int sr = 48000;
        const int n = 48000; // 1.0 sec
        float[] dry = new float[n];
        float[] screechingWet = new float[n];

        for (int i = 0; i < n; i++)
        {
            float t = (float)i / sr;
            // Clean lossy-style track: energy strictly below 8 kHz (440 Hz + 2 kHz + 6.5 kHz)
            dry[i] = 0.25f * MathF.Sin(2f * MathF.PI * 440f * t)
                   + 0.15f * MathF.Sin(2f * MathF.PI * 2000f * t)
                   + 0.12f * MathF.Sin(2f * MathF.PI * 6500f * t);

            // Simulated misbehaving neural vocoder: corrupted baseband + screaming 15 kHz tone
            screechingWet[i] = 0.05f * MathF.Sin(2f * MathF.PI * 300f * t)
                             + 3.50f * MathF.Sin(2f * MathF.PI * 15000f * t);
        }

        float detectedCutoff = AudioDsp.DetectSpectralCutoffHz(dry, sr);
        Assert.InRange(detectedCutoff, 5500f, 9000f);

        float[] patched = AudioDsp.PatchHighFrequenciesSpectral(dry, screechingWet, sr, highFreqBlend: 1.0f, maxModelCutoffHz: 8000f);
        Assert.Equal(n, patched.Length);

        // Zero NaN/Inf and zero clipping
        float maxAbs = 0f;
        for (int i = 0; i < n; i++)
        {
            Assert.True(float.IsFinite(patched[i]));
            maxAbs = MathF.Max(maxAbs, MathF.Abs(patched[i]));
        }
        Assert.True(maxAbs <= 1.0f, $"Patched output clipped: {maxAbs}");

        // Compare baseband (0..6.5 kHz) vs highband (12..20 kHz) in FFT domain
        var dryStft = AudioDsp.ComputeStft(dry, 2048, 1024, centerPad: true);
        var patStft = AudioDsp.ComputeStft(patched, 2048, 1024, centerPad: true);
        int bins = 1025;
        float hzPerBin = (float)sr / 2048f;
        int loEnd = (int)(6500f / hzPerBin);
        int hiStart = (int)(12000f / hzPerBin);
        int hiEnd = (int)(20000f / hzPerBin);

        double baseErr = 0, baseRef = 0, dryHiPow = 0, patHiPow = 0;
        for (int f = 2; f < patStft.NumFrames - 2; f++)
        {
            int row = f * bins;
            for (int b = 1; b <= loEnd; b++)
            {
                double dr = dryStft.Real[row + b], di = dryStft.Imag[row + b];
                double pr = patStft.Real[row + b], pi = patStft.Imag[row + b];
                baseErr += (dr - pr) * (dr - pr) + (di - pi) * (di - pi);
                baseRef += dr * dr + di * di;
            }
            for (int b = hiStart; b <= hiEnd; b++)
            {
                double dr = dryStft.Real[row + b], di = dryStft.Imag[row + b];
                double pr = patStft.Real[row + b], pi = patStft.Imag[row + b];
                dryHiPow += dr * dr + di * di;
                patHiPow += pr * pr + pi * pi;
            }
        }

        // Baseband must remain >99% identical to original dry track
        Assert.True(baseErr / Math.Max(1e-9, baseRef) < 0.01, "Original baseband was altered by BWE patcher!");
        // Synthesized high frequencies must be patched in (> dry) yet strictly capped below screeching power
        Assert.True(patHiPow > dryHiPow * 10.0, "High-frequency harmonics were not patched onto the track!");
        Assert.True(patHiPow < baseRef * 0.5, "Anti-screech physical ceiling failed to cap screaming HF tone!");
    }

    [Fact]
    public void AutoUpdater_Security_TrustUrlAndTagSanitization()
    {
        Assert.True(AutoUpdater.IsTrustedDownloadUrl("https://github.com/ahmetenesay/Local-AI-Upscaler/releases/download/v1.2.0/LocalAIUpscaler-1.2.0-win-x64-lite.msi"));
        Assert.True(AutoUpdater.IsTrustedDownloadUrl("https://objects.githubusercontent.com/github-production-release-asset/test.msi"));
        Assert.False(AutoUpdater.IsTrustedDownloadUrl("http://github.com/ahmetenesay/Local-AI-Upscaler/test.msi")); // HTTP rejected
        Assert.False(AutoUpdater.IsTrustedDownloadUrl("https://evil.example.com/LocalAIUpscaler.msi"));
        Assert.False(AutoUpdater.IsTrustedDownloadUrl("file:///C:/Windows/System32/calc.exe"));

        Assert.Equal("v1.2.3-rc_1", AutoUpdater.SanitizeTagName("v1.2.3-rc_1"));
        string sanitized = AutoUpdater.SanitizeTagName("../../evil\\tag");
        Assert.DoesNotContain("/", sanitized);
        Assert.DoesNotContain("\\", sanitized);
    }

    [Fact]
    public void Qc_CorruptAndOddDimensionMedia_HandledSafely()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"laiu_qc_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            // 0-byte corrupt audio file must return null cleanly without throwing
            string zeroMp3 = Path.Combine(tmpDir, "empty.mp3");
            File.WriteAllBytes(zeroMp3, Array.Empty<byte>());
            Assert.Null(AudioProcessor.GetAudioInfo(zeroMp3));

            // Odd-dimension (63x47) RGBA32 image round-trip via ParallelPngWriter must be pixel-exact (infinite PSNR, zero black/NaN)
            const int w = 63, h = 47;
            using var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                    bmp.SetPixel(x, y, Color.FromArgb(255, (x * 4) & 255, (y * 5) & 255, ((x + y) * 3) & 255));
            }

            string oddPng = Path.Combine(tmpDir, "odd_63x47.png");
            ParallelPngWriter.Save(bmp, oddPng, PngCompressionMode.Balanced);
            Assert.True(File.Exists(oddPng));

            using var loaded = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgba32>(oddPng);
            Assert.Equal(w, loaded.Width);
            Assert.Equal(h, loaded.Height);
            Assert.Equal(bmp.GetPixel(0, 0).R, loaded[0, 0].R);
            Assert.Equal(bmp.GetPixel(w - 1, h - 1).B, loaded[w - 1, h - 1].B);
        }
        finally
        {
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }

    [Fact]
    public void CliRunner_ParsesAllEngineAdvancedOptions()
    {
        bool prevTile = AdvancedOptionsForm.TileProcessing;
        bool prevAiAlpha = AdvancedOptionsForm.AiAlphaUpscale;
        bool prevSuffix = AdvancedOptionsForm.AppendUpscaledSuffix;
        bool prevMeta = AdvancedOptionsForm.PreserveMetadata;
        int prevCutout = AdvancedOptionsForm.AlphaCutoutMode;
        int prevBleed = AdvancedOptionsForm.MattingBleedThresholdPercent;
        var prevPng = ImageProcessor.PngMode;
        try
        {
            CliRunner.ApplyAdvancedRuntimeOptions(new[]
            {
                "--no-tile", "--no-ai-alpha", "--no-suffix", "--no-meta",
                "--alpha-cutout", "force", "--matting-bleed", "45", "--png-mode", "maximum"
            });

            Assert.False(AdvancedOptionsForm.TileProcessing);
            Assert.False(AdvancedOptionsForm.AiAlphaUpscale);
            Assert.False(AdvancedOptionsForm.AppendUpscaledSuffix);
            Assert.False(AdvancedOptionsForm.PreserveMetadata);
            Assert.Equal(2, AdvancedOptionsForm.AlphaCutoutMode);
            Assert.Equal(45, AdvancedOptionsForm.MattingBleedThresholdPercent);
            Assert.Equal(PngCompressionMode.Maximum, ImageProcessor.PngMode);

            var vid = CliRunner.ResolveVideoEncoderSettings(new[]
            {
                "--codec", "hevc_nvenc", "--container", "mkv", "--crf", "16", "--crf-max", "24",
                "--preset", "Fast", "--bitrate", "18.5M", "--pix-fmt", "p010le",
                "--gop", "120", "--bframes", "3", "--tune", "hq", "--profile", "main10",
                "--level", "5.1", "--min-qp", "10", "--max-qp", "30", "--scene-cut", "50", "--refs", "4"
            });
            Assert.Equal("hevc_nvenc", vid.CodecName);
            Assert.Equal("mkv", vid.ContainerFormat);
            Assert.Equal(16, vid.Crf);
            Assert.Equal(24, vid.CrfMax);
            Assert.Equal(FFMediaToolkit.Encoding.EncoderPreset.Fast, vid.Preset);
            Assert.Equal(18_500_000, vid.Bitrate);
            Assert.Equal("p010le", vid.PixelFormat);
            Assert.Equal(120, vid.GopSize);
            Assert.Equal(3, vid.MaxBFrames);
            Assert.Equal("hq", vid.Tune);
            Assert.Equal("main10", vid.Profile);
            Assert.Equal("5.1", vid.Level);
            Assert.Equal(10, vid.MinQp);
            Assert.Equal(30, vid.MaxQp);
            Assert.Equal(50, vid.SceneDetection);
            Assert.Equal(4, vid.ReferenceFrames);

            var aud = CliRunner.ResolveAudioSettings(new[]
            {
                "--sr", "192000", "--bits", "28", "--format", "wavpack", "--no-soxr", "--hf-blend", "0.65", "--no-normalize"
            });
            Assert.Equal(192000, aud.TargetSampleRate);
            Assert.Equal(28, aud.BitDepth);
            Assert.Equal("wavpack", aud.OutputFormat);
            Assert.False(aud.UseLibSoxr);
            Assert.InRange(aud.HighFreqBlend, 0.64f, 0.66f);
            Assert.False(aud.NormalizePeak);
        }
        finally
        {
            AdvancedOptionsForm.TileProcessing = prevTile;
            AdvancedOptionsForm.AiAlphaUpscale = prevAiAlpha;
            AdvancedOptionsForm.AppendUpscaledSuffix = prevSuffix;
            AdvancedOptionsForm.PreserveMetadata = prevMeta;
            AdvancedOptionsForm.AlphaCutoutMode = prevCutout;
            AdvancedOptionsForm.MattingBleedThresholdPercent = prevBleed;
            ImageProcessor.PngMode = prevPng;
        }
    }

    [Fact]
    public void CliRunner_BatchCollectFiles_RespectsRecursiveAndExcludeWildcards()
    {
        string root = Path.Combine(Path.GetTempPath(), $"laiu_batch_cli_{Guid.NewGuid():N}");
        string subKeep = Path.Combine(root, "keep_sub");
        string subDraft = Path.Combine(root, "drafts");
        Directory.CreateDirectory(subKeep);
        Directory.CreateDirectory(subDraft);
        try
        {
            File.WriteAllBytes(Path.Combine(root, "a.png"), new byte[] { 1 });
            File.WriteAllBytes(Path.Combine(root, "a_thumb.png"), new byte[] { 1 });
            File.WriteAllBytes(Path.Combine(subKeep, "b.jpg"), new byte[] { 1 });
            File.WriteAllBytes(Path.Combine(subDraft, "c.png"), new byte[] { 1 });

            // Non-recursive: only root files (a.png, a_thumb.png)
            var topOnly = CliRunner.CollectBatchFiles(root, "Image", recursive: false);
            Assert.Equal(2, topOnly.Count);

            // Recursive with wildcard exclusions: skips *_thumb* and drafts folder
            var filtered = CliRunner.CollectBatchFiles(root, "Image", recursive: true, new[] { "*_thumb*", "drafts" });
            Assert.Equal(2, filtered.Count);
            Assert.Contains(filtered, f => f.EndsWith("a.png", StringComparison.OrdinalIgnoreCase));
            Assert.Contains(filtered, f => f.EndsWith("b.jpg", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain(filtered, f => f.Contains("thumb", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain(filtered, f => f.Contains("drafts", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            try { Directory.Delete(root, true); } catch { }
        }
    }

    [Fact]
    public void Matting_DecontaminatesBlackBackground_PeelsVNotch_And_RemovesSpecks()
    {
        const int w = 128, h = 128;
        using var src = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        float[] matte = new float[w * h];

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                // Pure black background
                src.SetPixel(x, y, Color.FromArgb(255, 0, 0, 0));
                matte[y * w + x] = 0f;
            }
        }

        // Bright red body [30..98, 40..108] + stem [62..66, 16..40] creating sharp V-notches at (59,38) & (69,38)
        for (int y = 40; y <= 108; y++)
        {
            for (int x = 30; x <= 98; x++)
            {
                bool isRim = x <= 31 || x >= 97 || y <= 41 || y >= 107;
                // Simulate dark/black-contaminated rim pixels
                src.SetPixel(x, y, isRim ? Color.FromArgb(255, 80, 10, 10) : Color.FromArgb(255, 220, 30, 30));
                matte[y * w + x] = isRim ? 0.72f : 1.0f;
            }
        }
        for (int y = 16; y < 40; y++)
        {
            for (int x = 62; x <= 66; x++)
            {
                src.SetPixel(x, y, Color.FromArgb(255, 140, 90, 40));
                matte[y * w + x] = 1.0f;
            }
        }

        // Disconnected 2x2 stray noise speck outside silhouette
        for (int y = 10; y <= 11; y++)
        {
            for (int x = 10; x <= 11; x++)
            {
                src.SetPixel(x, y, Color.FromArgb(255, 20, 20, 20));
                matte[y * w + x] = 0.8f;
            }
        }

        using var outBmp = ModelEngine.ApplyMattingWithForegroundEstimation(src, matte, w, h, alphaCutoutMode: 2, bleedThresholdPercent: 30);

        // 1) Concave V-notch right next to stem must remain transparent (no black triangle!)
        Assert.Equal(0, outBmp.GetPixel(60, 38).A);
        Assert.Equal(0, outBmp.GetPixel(68, 38).A);

        // 2) Floating 2x2 exterior noise speck must be removed
        Assert.Equal(0, outBmp.GetPixel(10, 10).A);

        // 3) Dark-fringed rim pixel must be decontaminated back toward bright interior red
        var rimPx = outBmp.GetPixel(31, 70);
        Assert.Equal(255, rimPx.A);
        Assert.True(rimPx.R >= 180, $"Black-fringe rim pixel was not decontaminated (R={rimPx.R})");
    }

    [Fact]
    public void Matting_CutsOutBackgroundColoredChainWindow()
    {
        const int size = 64;
        using var src = new Bitmap(size, size, PixelFormat.Format32bppArgb);
        float[] matte = new float[size * size];

        // Black exterior (0,0,0), bright teal sign+chain ring [12..52], enclosed black chain window [24..40]
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                bool inRing = x >= 12 && x <= 52 && y >= 12 && y <= 52;
                bool inWindow = x >= 24 && x <= 40 && y >= 24 && y <= 40;
                if (inRing && !inWindow)
                {
                    src.SetPixel(x, y, Color.FromArgb(255, 80, 190, 175));
                    matte[y * size + x] = 1.0f;
                }
                else
                {
                    src.SetPixel(x, y, Color.FromArgb(255, 0, 0, 0));
                    matte[y * size + x] = 0.0f;
                }
            }
        }

        using var outBmp = ModelEngine.ApplyMattingWithForegroundEstimation(src, matte, size, size, alphaCutoutMode: 2, bleedThresholdPercent: 30);
        Assert.Equal(0, outBmp.GetPixel(0, 0).A);     // Exterior transparent
        Assert.Equal(255, outBmp.GetPixel(16, 16).A); // Teal frame opaque
        Assert.Equal(0, outBmp.GetPixel(32, 32).A);   // Enclosed black chain window cleanly cut out
    }

    [Fact]
    public void Matting_TransparentSprite_ProtectsInterior_RemovesNeonDebris_And_NoCenterPatch()
    {
        const int size = 96;
        using var src = new Bitmap(size, size, PixelFormat.Format32bppArgb);
        float[] matte = new float[size * size];

        // Transparent exterior (0,0,0,A=0) + solid ring [16..80] + enclosed transparent hole [34..62]
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                bool inBody = x >= 16 && x <= 80 && y >= 16 && y <= 80;
                bool inHole = x >= 34 && x <= 62 && y >= 34 && y <= 62;
                if (inBody && !inHole)
                {
                    // Solid dark-gray cushion/object interior (test center-patch protection)
                    src.SetPixel(x, y, Color.FromArgb(255, 82, 83, 86));
                    // Simulate BiRefNet hallucinating alpha=0.10 right inside a solid opaque interior region
                    bool fakeHolePatch = x >= 22 && x <= 30 && y >= 42 && y <= 54;
                    matte[y * size + x] = fakeHolePatch ? 0.10f : 1.0f;
                }
                else
                {
                    src.SetPixel(x, y, Color.FromArgb(0, 0, 0, 0));
                    matte[y * size + x] = 0.0f;
                }
            }
        }

        // Add neon green low-alpha garbage speck (A=12, R=0, G=255, B=0) right on inner rim (34, 48)
        src.SetPixel(34, 48, Color.FromArgb(12, 0, 255, 0));
        matte[48 * size + 34] = 0.90f;

        // Add semi-transparent cyan fringe (A=120, R=0, G=255, B=255) on outer rim (16, 48)
        src.SetPixel(16, 48, Color.FromArgb(120, 0, 255, 255));
        matte[48 * size + 16] = 0.90f;

        using var outBmp = ModelEngine.ApplyMattingWithForegroundEstimation(src, matte, size, size, alphaCutoutMode: 2, bleedThresholdPercent: 30);

        // 1) Enclosed A=0 hole MUST stay transparent (never resurrected to black A=255)
        Assert.Equal(0, outBmp.GetPixel(48, 48).A);

        // 2) Neon green A=12 debris speck MUST be eliminated (A=0)
        Assert.Equal(0, outBmp.GetPixel(34, 48).A);

        // 3) Semi-transparent cyan rim MUST be 100% decontaminated toward interior gray (82,83,86)
        var rim = outBmp.GetPixel(16, 48);
        Assert.Equal(255, rim.A);
        Assert.True(Math.Abs(rim.G - 83) <= 15 && Math.Abs(rim.B - 86) <= 15, $"Cyan rim leaked: {rim}");

        // 4) Solid A=255 interior where BiRefNet hallucinated alpha=0.10 MUST stay 100% opaque AND exact original RGB
        var interior = outBmp.GetPixel(26, 48);
        Assert.Equal(255, interior.A);
        Assert.Equal(82, interior.R);
        Assert.Equal(83, interior.G);
        Assert.Equal(86, interior.B);
    }

    [Fact]
    public void Matting_SemiTransparentInterior_PreservesExactInteriorRgb()
    {
        const int size = 96;
        using var src = new Bitmap(size, size, PixelFormat.Format32bppArgb);
        float[] matte = new float[size * size];

        // Transparent exterior + body [12..84]:
        // Left half of body is opaque purple (A=255, 110, 60, 140)
        // Right half of body is intentionally semi-transparent gray-purple lining (A=180, 125, 120, 138)
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                bool inBody = x >= 12 && x <= 84 && y >= 12 && y <= 84;
                if (!inBody)
                {
                    src.SetPixel(x, y, Color.FromArgb(0, 0, 0, 0));
                    matte[y * size + x] = 0.0f;
                }
                else if (x < 44)
                {
                    src.SetPixel(x, y, Color.FromArgb(255, 110, 60, 140));
                    matte[y * size + x] = 1.0f;
                }
                else
                {
                    src.SetPixel(x, y, Color.FromArgb(180, 125, 120, 138));
                    matte[y * size + x] = 0.98f;
                }
            }
        }

        using var outBmp = ModelEngine.ApplyMattingWithForegroundEstimation(src, matte, size, size, alphaCutoutMode: 2, bleedThresholdPercent: 30);

        // Interior semi-transparent lining pixels (>4px away from transparent edge) MUST retain exact original RGB
        // and MUST NOT be overwritten by octagonal diffusion waves from the opaque left half.
        var liningPx = outBmp.GetPixel(60, 48);
        Assert.Equal(255, liningPx.A);
        Assert.Equal(125, liningPx.R);
        Assert.Equal(120, liningPx.G);
        Assert.Equal(138, liningPx.B);

        var seamPx = outBmp.GetPixel(46, 48);
        Assert.Equal(255, seamPx.A);
        Assert.Equal(125, seamPx.R);
        Assert.Equal(120, seamPx.G);
        Assert.Equal(138, seamPx.B);
    }
}
