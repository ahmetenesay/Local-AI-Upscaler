using System.Buffers;
using System.Drawing;
using System.Drawing.Imaging;
using System.Text.Json;
using System.Threading.Channels;
using FFMediaToolkit;
using FFMediaToolkit.Audio;
using FFMediaToolkit.Decoding;
using FFMediaToolkit.Encoding;
using FFMediaToolkit.Graphics;
using FFmpeg.AutoGen;

namespace LocalAIUpscaler;

/// <summary>
/// Video processing service based on FFMediaToolkit.
/// Extracts frames from MP4 videos, processes them with AI, and encodes back to video.
/// </summary>
public sealed class VideoProcessor : IDisposable
{
    private readonly OnnxDirectMlUpscaler _upscaler;
    private static bool _ffmpegInitialized;
    private static readonly object _ffmpegLock = new();

    public VideoProcessor(OnnxDirectMlUpscaler upscaler)
    {
        _upscaler = upscaler;
        EnsureFFmpegLoaded();
    }

    public static void EnsureFFmpegLoaded()
    {
        if (_ffmpegInitialized) return;
        lock (_ffmpegLock)
        {
            if (_ffmpegInitialized) return;
            try
            {
                string[] candidates =
                {
                    Path.Combine(AppContext.BaseDirectory, "binaries"),
                    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "LocalAIUpscaler", "binaries"),
                    Path.Combine(AppContext.BaseDirectory, "ffmpeg"),
                    AppContext.BaseDirectory,
                    Path.Combine(Environment.CurrentDirectory, "src", "main", "binaries"),
                    Path.Combine(Environment.CurrentDirectory, "src", "main", "ffmpeg")
                };

                foreach (var dir in candidates)
                {
                    if (Directory.Exists(dir) && File.Exists(Path.Combine(dir, "avcodec-61.dll")))
                    {
                        FFmpegLoader.FFmpegPath = dir;
                        FFmpeg.AutoGen.ffmpeg.RootPath = dir;
                        FFmpegLoader.LoadFFmpeg();
                        AppLogger.Info("FFmpeg DLL'leri yüklendi: {0}", dir);
                        break;
                    }
                }
            }
            catch (Exception ex)
            {
                AppLogger.Warn("FFmpegLoader başlatma uyarısı: {0}", ex.Message);
            }
            finally
            {
                _ffmpegInitialized = true;
            }
        }
    }

    /// <summary>
    /// Checks whether FFmpeg DLLs are available.
    /// </summary>
    public static bool IsFFmpegAvailable()
    {
        try
        {
            string localFfmpeg = Path.Combine(AppContext.BaseDirectory, "binaries", "avcodec-61.dll");
            string userFfmpeg = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "LocalAIUpscaler", "binaries", "avcodec-61.dll");
            string legacyFfmpeg = Path.Combine(AppContext.BaseDirectory, "ffmpeg", "avcodec-61.dll");
            string rootFfmpeg = Path.Combine(AppContext.BaseDirectory, "avcodec-61.dll");
            string srcFfmpeg = Path.Combine(Environment.CurrentDirectory, "src", "main", "binaries", "avcodec-61.dll");
            if (!File.Exists(localFfmpeg) && File.Exists(legacyFfmpeg))
                localFfmpeg = legacyFfmpeg;
            return File.Exists(localFfmpeg) || File.Exists(userFfmpeg) || File.Exists(rootFfmpeg) || File.Exists(srcFfmpeg);
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Returns status information about FFmpeg DLLs.
    /// </summary>
    public static string GetFFmpegStatus()
    {
        if (IsFFmpegAvailable())
            return "✅ FFmpeg DLL'leri mevcut";

        return "⚠️ FFmpeg DLL'leri bulunamadı - FFMediaToolkit otomatik indirecektir";
    }

    /// <summary>
    /// Reads video metadata.
    /// </summary>
    public VideoInfo? GetVideoInfo(string videoPath)
    {
        try
        {
            EnsureFFmpegLoaded();
            using var file = MediaFile.Open(videoPath);
            var videoStream = file.Video;

            if (videoStream == null)
                return null;

            // Audio stream info
            bool hasAudio = file.Audio != null;

            return new VideoInfo
            {
                Width = videoStream.Info.FrameSize.Width,
                Height = videoStream.Info.FrameSize.Height,
                FrameRate = videoStream.Info.AvgFrameRate,
                Duration = videoStream.Info.Duration,
                TotalFrames = videoStream.Info.NumberOfFrames ?? (int)(videoStream.Info.AvgFrameRate * videoStream.Info.Duration.TotalSeconds),
                Codec = videoStream.Info.CodecName,
                HasAudio = hasAudio
            };
        }
        catch
        {
            return null;
        }
    }

    private sealed class EncodedFrameItem : IDisposable
    {
        public Bitmap? FrameBitmap { get; init; }
        public byte[]? PooledRgba32 { get; init; }
        public ushort[]? PooledRgba64 { get; init; }

        public void Dispose()
        {
            FrameBitmap?.Dispose();
            if (PooledRgba32 != null) ArrayPool<byte>.Shared.Return(PooledRgba32);
            if (PooledRgba64 != null) ArrayPool<ushort>.Shared.Return(PooledRgba64);
        }
    }

    public sealed record VideoCheckpoint(
        string InputPath,
        string FinalOutputPath,
        string ModelPath,
        int ScaleFactor,
        int CompletedFrames,
        int TotalFrames,
        List<string> SegmentPaths);

    public static string GetCheckpointPath(string finalOutputPath) => finalOutputPath + ".checkpoint.json";

    public static VideoCheckpoint? TryLoadCheckpoint(string finalOutputPath)
    {
        try
        {
            string cpPath = GetCheckpointPath(finalOutputPath);
            if (!File.Exists(cpPath)) return null;
            var cp = JsonSerializer.Deserialize<VideoCheckpoint>(File.ReadAllText(cpPath));
            if (cp == null || cp.CompletedFrames <= 0 || cp.SegmentPaths.Count == 0) return null;
            if (!cp.SegmentPaths.All(File.Exists)) return null;
            return cp;
        }
        catch { return null; }
    }

    public static void SaveCheckpoint(VideoCheckpoint checkpoint)
    {
        try
        {
            string cpPath = GetCheckpointPath(checkpoint.FinalOutputPath);
            File.WriteAllText(cpPath, JsonSerializer.Serialize(checkpoint, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch { }
    }

    public static void DeleteCheckpoint(string finalOutputPath, bool deleteSegments = false)
    {
        try
        {
            var cp = TryLoadCheckpoint(finalOutputPath);
            if (deleteSegments && cp != null)
            {
                foreach (var seg in cp.SegmentPaths)
                    if (File.Exists(seg)) File.Delete(seg);
            }
            string cpPath = GetCheckpointPath(finalOutputPath);
            if (File.Exists(cpPath)) File.Delete(cpPath);
        }
        catch { }
    }

    /// <summary>
    /// Detects sudden scene cuts in RIFE frame interpolation (0.0 = identical, 1.0 = completely different).
    /// </summary>
    public static unsafe float ComputeSceneCutScore(Bitmap frameA, Bitmap frameB)
    {
        if (ReferenceEquals(frameA, frameB)) return 0f;
        int w = Math.Min(frameA.Width, frameB.Width);
        int h = Math.Min(frameA.Height, frameB.Height);
        if (w <= 0 || h <= 0) return 0f;

        var rect = new Rectangle(0, 0, w, h);
        BitmapData dataA = frameA.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        BitmapData dataB = frameB.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            byte* pA = (byte*)dataA.Scan0;
            byte* pB = (byte*)dataB.Scan0;
            int strideA = dataA.Stride;
            int strideB = dataB.Stride;
            const int step = 4;
            long diffSum = 0;
            long samples = 0;

            for (int y = 0; y < h; y += step)
            {
                byte* rowA = pA + y * strideA;
                byte* rowB = pB + y * strideB;
                for (int x = 0; x < w; x += step)
                {
                    int off = x * 4;
                    diffSum += Math.Abs(rowA[off] - rowB[off]);
                    diffSum += Math.Abs(rowA[off + 1] - rowB[off + 1]);
                    diffSum += Math.Abs(rowA[off + 2] - rowB[off + 2]);
                    samples += 3;
                }
            }

            return samples > 0 ? (float)(diffSum / (samples * 255.0)) : 0f;
        }
        finally
        {
            frameA.UnlockBits(dataA);
            frameB.UnlockBits(dataB);
        }
    }

    /// <summary>
    /// Merges checkpoint-split MP4 segments into a single file without re-encoding (lossless stream-copy).
    /// </summary>
    public static unsafe void ConcatenateMp4Segments(IReadOnlyList<string> segmentPaths, string finalOutputPath)
    {
        EnsureFFmpegLoaded();
        if (segmentPaths.Count == 0) return;
        if (segmentPaths.Count == 1)
        {
            if (!string.Equals(segmentPaths[0], finalOutputPath, StringComparison.OrdinalIgnoreCase))
            {
                if (File.Exists(finalOutputPath)) File.Delete(finalOutputPath);
                File.Move(segmentPaths[0], finalOutputPath);
            }
            return;
        }

        string tempMerged = finalOutputPath + ".merging.mp4";
        AVFormatContext* outCtx = null;
        AVPacket* pkt = ffmpeg.av_packet_alloc();
        try
        {
            if (ffmpeg.avformat_alloc_output_context2(&outCtx, null, null, tempMerged) < 0 || outCtx == null)
                throw new InvalidOperationException("Segment birleştirme çıkış konteyneri açılamadı.");

            // Copy stream layout from first segment
            AVFormatContext* firstIn = null;
            if (ffmpeg.avformat_open_input(&firstIn, segmentPaths[0], null, null) < 0 || firstIn == null)
                throw new InvalidOperationException("İlk video segmenti açılamadı.");

            int outVideoIdx = -1;
            int outAudioIdx = -1;
            try
            {
                ffmpeg.avformat_find_stream_info(firstIn, null);
                for (int i = 0; i < firstIn->nb_streams; i++)
                {
                    var st = firstIn->streams[i];
                    if (st->codecpar->codec_type != AVMediaType.AVMEDIA_TYPE_VIDEO &&
                        st->codecpar->codec_type != AVMediaType.AVMEDIA_TYPE_AUDIO)
                        continue;

                    var outSt = ffmpeg.avformat_new_stream(outCtx, null);
                    ffmpeg.avcodec_parameters_copy(outSt->codecpar, st->codecpar);
                    outSt->codecpar->codec_tag = 0;
                    outSt->time_base = st->time_base;
                    if (st->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_VIDEO && outVideoIdx < 0)
                        outVideoIdx = outSt->index;
                    else if (st->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_AUDIO && outAudioIdx < 0)
                        outAudioIdx = outSt->index;
                }
            }
            finally
            {
                ffmpeg.avformat_close_input(&firstIn);
            }

            if ((outCtx->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0 &&
                ffmpeg.avio_open(&outCtx->pb, tempMerged, ffmpeg.AVIO_FLAG_WRITE) < 0)
                throw new InvalidOperationException("Birleştirilmiş çıkış dosyası açılamadı.");

            if (ffmpeg.avformat_write_header(outCtx, null) < 0)
                throw new InvalidOperationException("Birleştirilmiş çıkış başlığı yazılamadı.");

            long videoPtsOffset = 0;
            long audioPtsOffset = 0;

            foreach (string seg in segmentPaths)
            {
                AVFormatContext* inCtx = null;
                if (ffmpeg.avformat_open_input(&inCtx, seg, null, null) < 0 || inCtx == null) continue;
                try
                {
                    ffmpeg.avformat_find_stream_info(inCtx, null);
                    int inVidIdx = -1, inAudIdx = -1;
                    for (int i = 0; i < inCtx->nb_streams; i++)
                    {
                        if (inCtx->streams[i]->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_VIDEO && inVidIdx < 0) inVidIdx = i;
                        if (inCtx->streams[i]->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_AUDIO && inAudIdx < 0) inAudIdx = i;
                    }

                    long maxVidPts = 0, maxAudPts = 0;
                    while (ffmpeg.av_read_frame(inCtx, pkt) >= 0)
                    {
                        int outIdx = -1;
                        long offset = 0;
                        AVStream* inSt = inCtx->streams[pkt->stream_index];
                        if (pkt->stream_index == inVidIdx && outVideoIdx >= 0) { outIdx = outVideoIdx; offset = videoPtsOffset; }
                        else if (pkt->stream_index == inAudIdx && outAudioIdx >= 0) { outIdx = outAudioIdx; offset = audioPtsOffset; }
                        else { ffmpeg.av_packet_unref(pkt); continue; }

                        AVStream* outSt = outCtx->streams[outIdx];
                        ffmpeg.av_packet_rescale_ts(pkt, inSt->time_base, outSt->time_base);
                        long dur = Math.Max(1, pkt->duration);
                        if (pkt->pts != ffmpeg.AV_NOPTS_VALUE)
                        {
                            long endPts = pkt->pts + dur;
                            if (outIdx == outVideoIdx) maxVidPts = Math.Max(maxVidPts, endPts);
                            else maxAudPts = Math.Max(maxAudPts, endPts);
                            pkt->pts += offset;
                        }
                        if (pkt->dts != ffmpeg.AV_NOPTS_VALUE)
                            pkt->dts += offset;
                        pkt->stream_index = outIdx;
                        pkt->pos = -1;
                        ffmpeg.av_interleaved_write_frame(outCtx, pkt);
                        ffmpeg.av_packet_unref(pkt);
                    }

                    videoPtsOffset += maxVidPts;
                    audioPtsOffset += maxAudPts;
                }
                finally
                {
                    ffmpeg.avformat_close_input(&inCtx);
                }
            }

            ffmpeg.av_write_trailer(outCtx);
        }
        finally
        {
            if (pkt != null) ffmpeg.av_packet_free(&pkt);
            if (outCtx != null)
            {
                if ((outCtx->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0 && outCtx->pb != null)
                    ffmpeg.avio_closep(&outCtx->pb);
                ffmpeg.avformat_free_context(outCtx);
            }
        }

        if (File.Exists(finalOutputPath)) File.Delete(finalOutputPath);
        File.Move(tempMerged, finalOutputPath);
    }

    /// <summary>
    /// Upscales the video frame-by-frame with AI and creates a new video.
    /// </summary>
    public async Task<int> UpscaleVideoAsync(
        string inputVideoPath,
        string outputVideoPath,
        int scaleFactor,
        int tileSize,
        int tilePad,
        EncoderSettings settings,
        int? maxFrames = null,
        IProgress<VideoProcessingProgress>? progress = null,
        CancellationToken cancellationToken = default,
        ManualResetEventSlim? pauseGate = null,
        int startFrameIndex = 0)
    {
        if (!_upscaler.IsLoaded)
            throw new InvalidOperationException("ONNX modeli yüklenmemiş.");

        CpuTopologyScheduler.AllowAllCoresForCurrentThread();
        EnsureFFmpegLoaded();

        using var inputFile = MediaFile.Open(inputVideoPath, new MediaOptions
        {
            VideoPixelFormat = ImagePixelFormat.Rgba32
        });

        var videoStream = inputFile.Video;
        if (videoStream == null)
            throw new InvalidOperationException("Video stream bulunamadı.");

        int originalWidth = videoStream.Info.FrameSize.Width;
        int originalHeight = videoStream.Info.FrameSize.Height;
        double frameRate = videoStream.Info.AvgFrameRate;
        int totalFrames = videoStream.Info.NumberOfFrames ?? (int)(videoStream.Info.AvgFrameRate * videoStream.Info.Duration.TotalSeconds);

        // Apply max frames limit (for demo/test)
        if (maxFrames.HasValue)
            totalFrames = Math.Min(totalFrames, maxFrames.Value);

        var spec = _upscaler.CurrentSpec;
        bool isInterpolation = spec.TaskKind == ModelTaskKind.FrameInterpolation;
        int temporalFramesNeeded = (!isInterpolation && spec.InputChannels >= 6 && spec.InputChannels % 3 == 0)
            ? spec.InputChannels / 3
            : 1;

        int spatialScale = isInterpolation ? 1 : scaleFactor;
        int interpFactor = isInterpolation ? Math.Max(2, scaleFactor) : 1;

        int outputWidth = Math.Max(2, (originalWidth * spatialScale) & ~1);
        int outputHeight = Math.Max(2, (originalHeight * spatialScale) & ~1);
        int baseFps = Math.Max(1, (int)Math.Round(frameRate));
        int outputFps = isInterpolation ? Math.Max(1, baseFps * interpFactor) : baseFps;

        progress?.Report(new VideoProcessingProgress
        {
            CurrentFrame = 0,
            TotalFrames = totalFrames,
            Status = "Video oluşturuluyor..."
        });

        bool use10BitWriter = string.Equals(settings.PixelFormat, "yuv420p10le", StringComparison.OrdinalIgnoreCase);

        // Open source audio stream (in 8-bit FFMediaToolkit mode; in 10-bit mode Ffmpeg10BitVideoWriter remuxes audio directly)
        MediaFile? inputAudioFile = null;
        AudioEncoderSettings? audioSettings = null;
        if (!use10BitWriter)
        {
            try
            {
                inputAudioFile = MediaFile.Open(inputVideoPath, new MediaOptions { StreamsToLoad = MediaMode.Audio });
                var inAudio = inputAudioFile.Audio;
                if (inAudio != null)
                {
                    int sr = Math.Max(8000, inAudio.Info.SampleRate);
                    int ch = Math.Clamp(inAudio.Info.NumChannels, 1, 8);
                    int spf = inAudio.Info.SamplesPerFrame > 0 ? inAudio.Info.SamplesPerFrame : 1024;
                    audioSettings = new AudioEncoderSettings(sr, ch, AudioCodec.AAC)
                    {
                        Bitrate = 192_000,
                        SamplesPerFrame = spf
                    };
                    AppLogger.Info("Kaynak ses akışı korunuyor: {0} Hz, {1} kanal (AAC 192 kbps)", sr, ch);
                }
                else
                {
                    inputAudioFile.Dispose();
                    inputAudioFile = null;
                }
            }
            catch (Exception aEx)
            {
                AppLogger.Debug("Ses akışı açılamadı (sessiz devam ediliyor): {0}", aEx.Message);
                inputAudioFile?.Dispose();
                inputAudioFile = null;
                audioSettings = null;
            }
        }

        // Create output video: FFmpeg.AutoGen P010LE/YUV420P10LE writer when 10-bit is requested, otherwise FFMediaToolkit 8-bit
        Ffmpeg10BitVideoWriter? writer10Bit = use10BitWriter
            ? new Ffmpeg10BitVideoWriter(outputVideoPath, outputWidth, outputHeight, outputFps, settings, maxFrames.HasValue ? null : inputVideoPath)
            : null;
        MediaOutput? outputFile = !use10BitWriter
            ? CreateOutputMediaFile(outputVideoPath, outputWidth, outputHeight, outputFps, settings, audioSettings)
            : null;

        // Create frame buffer (RGBA32)
        var frameBuffer = new byte[originalWidth * originalHeight * 4];
        var upscaledBuffer = new byte[outputWidth * outputHeight * 4];

        var (optTile, optPad) = tileSize <= 0 ? _upscaler.GetOptimalTileConfig(isVideo: true) : (tileSize, tilePad);
        AppLogger.Info("Video Oto-Tile Zekası: Tile={0}x{0}, Pad={1} (Mod={2}, Kanal={3})",
            optTile, optPad, isInterpolation ? "RIFE" : (temporalFramesNeeded > 1 ? $"{temporalFramesNeeded}xTemporal" : "SingleFrame"), spec.InputChannels);

        int processedFrames = 0;
        long writtenVideoFrames = 0;
        double audioWrittenSec = 0.0;
        bool audioEof = inputAudioFile?.Audio == null || outputFile?.Audio == null;

        void PumpAudioUpTo(double targetSec)
        {
            if (audioEof || inputAudioFile?.Audio == null || outputFile?.Audio == null || audioSettings == null)
                return;

            double sr = Math.Max(1, audioSettings.SampleRate);
            while (!audioEof && audioWrittenSec <= targetSec)
            {
                if (!inputAudioFile.Audio.TryGetNextFrame(out AudioData audioData))
                {
                    audioEof = true;
                    break;
                }
                using (audioData)
                {
                    outputFile.Audio.AddFrame(audioData);
                    audioWrittenSec += audioData.NumSamples / sr;
                }
            }
        }

        // 4-frame buffered encode channel: completely isolates GPU inference from encode delays without bloating RAM
        var encodeChannel = Channel.CreateBounded<EncodedFrameItem>(new BoundedChannelOptions(4)
        {
            SingleWriter = true,
            SingleReader = true,
            FullMode = BoundedChannelFullMode.Wait
        });

        Task encodeWorkerTask = CpuTopologyScheduler.RunOnEngineAsync(() =>
        {
            try
            {
                while (encodeChannel.Reader.WaitToReadAsync().AsTask().GetAwaiter().GetResult())
                {
                    while (encodeChannel.Reader.TryRead(out EncodedFrameItem? captured))
                    {
                        try
                        {
                            if (captured.PooledRgba64 != null && writer10Bit != null)
                            {
                                writer10Bit.WriteFrameRgba64(captured.PooledRgba64);
                                writtenVideoFrames++;
                            }
                            else if (captured.PooledRgba32 != null && outputFile != null)
                            {
                                outputFile.Video.AddFrame(new ImageData(
                                    captured.PooledRgba32,
                                    ImagePixelFormat.Rgba32,
                                    outputWidth,
                                    outputHeight));
                                writtenVideoFrames++;
                                PumpAudioUpTo(writtenVideoFrames / (double)outputFps);
                            }
                            else if (captured.FrameBitmap != null)
                            {
                                BitmapToRgbaBuffer(captured.FrameBitmap, upscaledBuffer);
                                if (writer10Bit != null)
                                {
                                    writer10Bit.WriteFrameRgba32(upscaledBuffer);
                                    writtenVideoFrames++;
                                }
                                else if (outputFile != null)
                                {
                                    outputFile.Video.AddFrame(new ImageData(
                                        upscaledBuffer,
                                        ImagePixelFormat.Rgba32,
                                        outputWidth,
                                        outputHeight));
                                    writtenVideoFrames++;
                                    PumpAudioUpTo(writtenVideoFrames / (double)outputFps);
                                }
                            }
                        }
                        finally
                        {
                            captured.Dispose();
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                while (encodeChannel.Reader.TryRead(out EncodedFrameItem? leftover))
                    leftover.Dispose();
                encodeChannel.Writer.TryComplete(ex);
                throw;
            }
        });

        async Task QueueEncodedFrameAsync(Bitmap frameToDispose)
        {
            var item = new EncodedFrameItem { FrameBitmap = frameToDispose };
            try
            {
                await encodeChannel.Writer.WriteAsync(item, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                item.Dispose();
                throw;
            }
        }

        async Task QueueEncodedRawAsync(byte[]? rgba32, ushort[]? rgba64)
        {
            var item = new EncodedFrameItem { PooledRgba32 = rgba32, PooledRgba64 = rgba64 };
            try
            {
                await encodeChannel.Writer.WriteAsync(item, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                item.Dispose();
                throw;
            }
        }

        // If resuming from checkpoint, skip previously processed frames
        if (startFrameIndex > 0)
        {
            int skipped = 0;
            while (skipped < startFrameIndex && videoStream.TryGetNextFrame(frameBuffer))
                skipped++;
            processedFrames = skipped;
            AppLogger.Info("Checkpoint devamı: İlk {0} kare atlandı, {1}. kareden devam ediliyor.", skipped, skipped + 1);
        }

        try
        {
            if (isInterpolation)
            {
                Bitmap? prevFrame = null;
                try
                {
                    if (videoStream.TryGetNextFrame(frameBuffer) && processedFrames < totalFrames)
                        prevFrame = FrameBufferToBitmap(frameBuffer, originalWidth, originalHeight);

                    while (prevFrame != null && processedFrames < totalFrames - 1 && videoStream.TryGetNextFrame(frameBuffer))
                    {
                        pauseGate?.Wait(cancellationToken);
                        cancellationToken.ThrowIfCancellationRequested();

                        await QueueEncodedFrameAsync((Bitmap)prevFrame.Clone());

                        using Bitmap currFrame = FrameBufferToBitmap(frameBuffer, originalWidth, originalHeight);
                        float sceneDiff = ComputeSceneCutScore(prevFrame, currFrame);
                        bool isSceneCut = sceneDiff >= 0.30f;
                        if (isSceneCut)
                            AppLogger.Debug("RIFE sahne kesimi algılandı (kare={0}, fark={1:F2}) — harmanlama atlandı.", processedFrames, sceneDiff);

                        for (int k = 1; k < interpFactor; k++)
                        {
                            pauseGate?.Wait(cancellationToken);
                            cancellationToken.ThrowIfCancellationRequested();
                            float t = (float)k / interpFactor;
                            Bitmap midFrame = isSceneCut
                                ? (Bitmap)(t < 0.5f ? prevFrame.Clone() : currFrame.Clone())
                                : _upscaler.InterpolateFramesTiled(prevFrame, currFrame, t, optTile, optPad, cancellationToken);
                            await QueueEncodedFrameAsync(midFrame);
                        }

                        processedFrames++;
                        prevFrame.Dispose();
                        prevFrame = (Bitmap)currFrame.Clone();

                        progress?.Report(new VideoProcessingProgress
                        {
                            CurrentFrame = processedFrames,
                            TotalFrames = Math.Max(1, totalFrames - 1),
                            Status = $"Kare enterpolasyonu: {processedFrames} / {Math.Max(1, totalFrames - 1)}"
                        });
                    }

                    if (prevFrame != null)
                    {
                        await QueueEncodedFrameAsync(prevFrame);
                        prevFrame = null;
                    }
                }
                finally
                {
                    prevFrame?.Dispose();
                }
            }
            else if (temporalFramesNeeded > 1)
            {
                // Multi-frame temporal models (GameUpV2 5 frames = 15ch, SAFA 2 frames = 6ch)
                int lead = temporalFramesNeeded == 2 ? 0 : temporalFramesNeeded / 2;
                int tail = temporalFramesNeeded - 1 - lead;

                var window = new Queue<Bitmap>(temporalFramesNeeded + 1);
                bool eof = false;

                Bitmap? ReadNextOrNull()
                {
                    if (eof || !videoStream.TryGetNextFrame(frameBuffer))
                    {
                        eof = true;
                        return null;
                    }
                    return FrameBufferToBitmap(frameBuffer, originalWidth, originalHeight);
                }

                try
                {
                    Bitmap? first = ReadNextOrNull();
                    if (first != null)
                    {
                        for (int i = 0; i < lead; i++)
                            window.Enqueue((Bitmap)first.Clone());
                        window.Enqueue(first);

                        for (int i = 0; i < tail; i++)
                        {
                            var next = ReadNextOrNull();
                            window.Enqueue(next ?? (Bitmap)window.Last().Clone());
                        }

                        while (processedFrames < totalFrames && window.Count == temporalFramesNeeded)
                        {
                            cancellationToken.ThrowIfCancellationRequested();

                            Bitmap upscaledFrame = _upscaler.UpscaleFrameWindowTiled(
                                window.ToArray(), scaleFactor, optTile, optPad, cancellationToken);
                            await QueueEncodedFrameAsync(upscaledFrame);

                            processedFrames++;
                            progress?.Report(new VideoProcessingProgress
                            {
                                CurrentFrame = processedFrames,
                                TotalFrames = totalFrames,
                                Status = $"Frame işleniyor: {processedFrames} / {totalFrames}"
                            });

                            var oldest = window.Dequeue();
                            oldest.Dispose();

                            if (processedFrames >= totalFrames)
                                break;

                            var next = ReadNextOrNull();
                            if (next != null)
                                window.Enqueue(next);
                            else if (window.Count > 0)
                                window.Enqueue((Bitmap)window.Last().Clone());
                        }
                    }
                }
                finally
                {
                    while (window.Count > 0)
                        window.Dequeue().Dispose();
                }
            }
            else
            {
                // Zero-Bitmap 3-frame raw memory pre-read (decode) channel:
                // In 10-bit mode: Tensor -> ushort[] RGBA64LE -> P010LE/YUV420P10LE (true end-to-end 10-bit!)
                int inFrameBytes = originalWidth * originalHeight * 4;
                int outPixelElems = outputWidth * outputHeight * 4;
                var decodeChannel = Channel.CreateBounded<byte[]>(new BoundedChannelOptions(3)
                {
                    SingleWriter = true,
                    SingleReader = true,
                    FullMode = BoundedChannelFullMode.Wait
                });

                int framesToDecode = Math.Max(0, totalFrames - processedFrames);
                Task decodeWorkerTask = CpuTopologyScheduler.RunOnEngineAsync(() =>
                {
                    try
                    {
                        for (int decoded = 0; decoded < framesToDecode; decoded++)
                        {
                            if (cancellationToken.IsCancellationRequested) break;
                            byte[] rawBuf = ArrayPool<byte>.Shared.Rent(inFrameBytes);
                            if (!videoStream.TryGetNextFrame(rawBuf.AsSpan(0, inFrameBytes)))
                            {
                                ArrayPool<byte>.Shared.Return(rawBuf);
                                break;
                            }

                            try
                            {
                                decodeChannel.Writer.WriteAsync(rawBuf, cancellationToken).AsTask().GetAwaiter().GetResult();
                            }
                            catch
                            {
                                ArrayPool<byte>.Shared.Return(rawBuf);
                                throw;
                            }
                        }
                        decodeChannel.Writer.TryComplete();
                    }
                    catch (OperationCanceledException)
                    {
                        decodeChannel.Writer.TryComplete();
                    }
                    catch (Exception ex)
                    {
                        decodeChannel.Writer.TryComplete(ex);
                    }
                });

                try
                {
                    while (await decodeChannel.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
                    {
                        while (decodeChannel.Reader.TryRead(out byte[]? rawIn))
                        {
                            pauseGate?.Wait(cancellationToken);
                            cancellationToken.ThrowIfCancellationRequested();

                            if (writer10Bit != null)
                            {
                                ushort[] out16 = ArrayPool<ushort>.Shared.Rent(outPixelElems);
                                try
                                {
                                    _upscaler.UpscaleRgba32ToRgba64Tiled(
                                        rawIn, originalWidth, originalHeight, scaleFactor,
                                        out16, optTile, optPad, cancellationToken);
                                }
                                catch
                                {
                                    ArrayPool<ushort>.Shared.Return(out16);
                                    throw;
                                }
                                finally
                                {
                                    ArrayPool<byte>.Shared.Return(rawIn);
                                }

                                await QueueEncodedRawAsync(null, out16).ConfigureAwait(false);
                            }
                            else
                            {
                                byte[] out8 = ArrayPool<byte>.Shared.Rent(outPixelElems);
                                try
                                {
                                    _upscaler.UpscaleRgba32ToRgba32Tiled(
                                        rawIn, originalWidth, originalHeight, scaleFactor,
                                        out8, optTile, optPad, cancellationToken);
                                }
                                catch
                                {
                                    ArrayPool<byte>.Shared.Return(out8);
                                    throw;
                                }
                                finally
                                {
                                    ArrayPool<byte>.Shared.Return(rawIn);
                                }

                                await QueueEncodedRawAsync(out8, null).ConfigureAwait(false);
                            }

                            processedFrames++;
                            progress?.Report(new VideoProcessingProgress
                            {
                                CurrentFrame = processedFrames,
                                TotalFrames = totalFrames,
                                Status = $"Frame işleniyor: {processedFrames} / {totalFrames}"
                            });
                        }
                    }

                    await decodeWorkerTask.ConfigureAwait(false);
                }
                finally
                {
                    while (decodeChannel.Reader.TryRead(out byte[]? unconsumed))
                        ArrayPool<byte>.Shared.Return(unconsumed);
                    try { await decodeWorkerTask.ConfigureAwait(false); } catch { }
                }
            }

            encodeChannel.Writer.TryComplete();
            await encodeWorkerTask.ConfigureAwait(false);

            // Flush remaining audio frames after video (unless trimmed or checkpoint segment)
            if (writer10Bit != null)
            {
                if (!maxFrames.HasValue && startFrameIndex == 0)
                    writer10Bit.PumpRemainingAudio();
                writer10Bit.Finish();
            }
            else if (!maxFrames.HasValue && startFrameIndex == 0)
            {
                PumpAudioUpTo(double.MaxValue);
            }
        }
        finally
        {
            encodeChannel.Writer.TryComplete();
            while (encodeChannel.Reader.TryRead(out EncodedFrameItem? leftover))
                leftover.Dispose();
            try { await encodeWorkerTask.ConfigureAwait(false); } catch { }
            // Even on cancellation, close written frames as a valid MP4 (for Checkpoint resume)
            try { writer10Bit?.Finish(); } catch { }
            writer10Bit?.Dispose();
            outputFile?.Dispose();
            inputAudioFile?.Dispose();
        }

        progress?.Report(new VideoProcessingProgress
        {
            CurrentFrame = processedFrames,
            TotalFrames = totalFrames,
            Status = "Tamamlandı!"
        });
        return processedFrames;
    }

    public static string ResolveEncoderName(string? codecName)
    {
        if (string.IsNullOrWhiteSpace(codecName)) return "libx264";
        return codecName.Trim().ToLowerInvariant() switch
        {
            "h264" or "x264" or "avc" => "libx264",
            "hevc" or "h265" or "x265" => "libx265",
            "vp9" => "libvpx-vp9",
            "av1" => "libsvtav1",
            _ => codecName.Trim()
        };
    }

    private static MediaOutput CreateOutputMediaFile(
        string outputVideoPath,
        int width,
        int height,
        int fps,
        EncoderSettings settings,
        AudioEncoderSettings? audioSettings = null)
    {
        string outExt = Path.GetExtension(outputVideoPath).ToLowerInvariant();
        string resolvedCodec = ResolveEncoderName(settings.CodecName);
        if (outExt == ".webm" && !resolvedCodec.Contains("vpx", StringComparison.OrdinalIgnoreCase) &&
            !resolvedCodec.Contains("av1", StringComparison.OrdinalIgnoreCase) &&
            !resolvedCodec.Contains("svtav1", StringComparison.OrdinalIgnoreCase))
        {
            resolvedCodec = "libvpx-vp9";
        }
        bool isNvenc = resolvedCodec.Contains("_nvenc", StringComparison.OrdinalIgnoreCase);
        bool isQsv = resolvedCodec.Contains("_qsv", StringComparison.OrdinalIgnoreCase);
        bool isAmf = resolvedCodec.Contains("_amf", StringComparison.OrdinalIgnoreCase);
        bool isHw = isNvenc || isQsv || isAmf;

        var hwPreset = settings.Preset switch
        {
            EncoderPreset.UltraFast or EncoderPreset.SuperFast or EncoderPreset.VeryFast or EncoderPreset.Faster or EncoderPreset.Fast => EncoderPreset.Fast,
            EncoderPreset.Slow or EncoderPreset.Slower or EncoderPreset.VerySlow => EncoderPreset.Slow,
            _ => EncoderPreset.Medium
        };

        var encoderSettings = new VideoEncoderSettings(width: width, height: height, framerate: fps)
        {
            CodecName = resolvedCodec,
            EncoderPreset = isHw ? hwPreset : settings.Preset,
            CRF = isHw ? null : settings.Crf,
            QP = settings.Qp,
            Bitrate = settings.Bitrate > 0 ? (int)settings.Bitrate : (isHw ? 16_000_000 : 0),
            KeyframeRate = settings.GopSize,
        };

        var codecOptions = new Dictionary<string, string>();
        if (!isHw)
        {
            if (!string.IsNullOrEmpty(settings.Tune)) codecOptions["tune"] = settings.Tune;
            if (settings.MinQp.HasValue && settings.MinQp.Value > 0) codecOptions["qmin"] = settings.MinQp.Value.ToString();
            if (settings.MaxQp.HasValue && settings.MaxQp.Value > 0) codecOptions["qmax"] = settings.MaxQp.Value.ToString();
            if (settings.CrfMax.HasValue && settings.CrfMax.Value > 0) codecOptions["crf_max"] = settings.CrfMax.Value.ToString();
            if (settings.SceneDetection.HasValue) codecOptions["sc_threshold"] = settings.SceneDetection.Value.ToString();
            if (settings.ReferenceFrames.HasValue && settings.ReferenceFrames.Value > 1) codecOptions["refs"] = settings.ReferenceFrames.Value.ToString();
        }
        else if (isNvenc)
        {
            codecOptions["rc"] = "vbr";
            codecOptions["cq"] = Math.Clamp(settings.Crf, 1, 51).ToString();
        }
        else if (isQsv)
        {
            codecOptions["global_quality"] = Math.Clamp(settings.Crf, 1, 51).ToString();
        }

        if (!string.IsNullOrEmpty(settings.Profile))
            codecOptions["profile"] = settings.Profile;
        if (!string.IsNullOrEmpty(settings.Level))
            codecOptions["level"] = settings.Level;
        if (settings.MaxBFrames.HasValue && !isAmf)
            codecOptions["bf"] = settings.MaxBFrames.Value.ToString();
        // Since FFMediaToolkit converts RGBA32 -> Yuv420p (8-bit), avoid passing incompatible pix_fmt to HW encoders
        if (!isHw && !string.IsNullOrEmpty(settings.PixelFormat) && settings.PixelFormat != "yuv420p")
            codecOptions["pix_fmt"] = settings.PixelFormat;

        if (codecOptions.Count > 0)
            encoderSettings.CodecOptions = codecOptions;

        try
        {
            AppLogger.Info("Video encoder açılıyor: {0} ({1}x{2} @ {3}fps)", resolvedCodec, width, height, fps);
            var builder = MediaBuilder.CreateContainer(outputVideoPath).WithVideo(encoderSettings);
            if (audioSettings != null)
                builder = builder.WithAudio(audioSettings);
            return builder.Create();
        }
        catch (Exception ex) when (!string.Equals(resolvedCodec, "libx264", StringComparison.OrdinalIgnoreCase) || audioSettings != null)
        {
            if (isHw)
            {
                try
                {
                    AppLogger.Warn("HW Encoder ({0}) özel parametrelerle açılamadı ({1}), güvenli HW varsayılanlarıyla tekrar deneniyor...", resolvedCodec, ex.Message);
                    var safeHwSettings = new VideoEncoderSettings(width: width, height: height, framerate: fps)
                    {
                        CodecName = resolvedCodec,
                        EncoderPreset = EncoderPreset.Fast,
                        Bitrate = settings.Bitrate > 0 ? (int)settings.Bitrate : 16_000_000,
                        KeyframeRate = settings.GopSize
                    };
                    if (isNvenc)
                    {
                        safeHwSettings.CodecOptions = new Dictionary<string, string>
                        {
                            ["rc"] = "vbr",
                            ["cq"] = Math.Clamp(settings.Crf, 1, 51).ToString()
                        };
                    }
                    var hwBuilder = MediaBuilder.CreateContainer(outputVideoPath).WithVideo(safeHwSettings);
                    if (audioSettings != null)
                        hwBuilder = hwBuilder.WithAudio(audioSettings);
                    return hwBuilder.Create();
                }
                catch (Exception hwEx)
                {
                    AppLogger.Warn("HW Encoder ({0}) güvenli modda da açılamadı ({1}), yedek libx264 deneniyor...", resolvedCodec, hwEx.Message);
                }
            }
            else
            {
                AppLogger.Warn("Encoder ({0}) açılamadı ({1}), yedek libx264 deneniyor...", resolvedCodec, ex.Message);
            }

            var fallbackSettings = new VideoEncoderSettings(width: width, height: height, framerate: fps)
            {
                CodecName = outExt == ".webm" ? "libvpx-vp9" : "libx264",
                EncoderPreset = EncoderPreset.Fast,
                CRF = Math.Clamp(settings.Crf, 0, 51),
                KeyframeRate = settings.GopSize
            };
            try
            {
                var fb = MediaBuilder.CreateContainer(outputVideoPath).WithVideo(fallbackSettings);
                if (audioSettings != null)
                    fb = fb.WithAudio(audioSettings);
                return fb.Create();
            }
            catch
            {
                return MediaBuilder.CreateContainer(outputVideoPath)
                    .WithVideo(fallbackSettings)
                    .Create();
            }
        }
    }

    /// <summary>
    /// Returns the list of supported codecs (software + hardware encoders).
    /// </summary>
    public static (string displayName, string codecName)[] GetSupportedCodecs()
    {
        return new[]
        {
            // H.264 Encoder'lar
            ("H.264 (Yazılım - libx264)", "libx264"),
            ("H.264 (NVENC - NVIDIA GPU)", "h264_nvenc"),
            ("H.264 (QSV - Intel GPU)", "h264_qsv"),
            ("H.264 (AMF - AMD GPU)", "h264_amf"),
            
            // H.265/HEVC Encoder'lar
            ("H.265/HEVC (Yazılım - libx265)", "libx265"),
            ("H.265/HEVC (NVENC - NVIDIA GPU)", "hevc_nvenc"),
            ("H.265/HEVC (QSV - Intel GPU)", "hevc_qsv"),
            ("H.265/HEVC (AMF - AMD GPU)", "hevc_amf"),
            
            // AV1 Encoder'lar
            ("AV1 (NVENC - NVIDIA RTX 40+)", "av1_nvenc"),
            ("AV1 (QSV - Intel Arc/Ultra)", "av1_qsv"),
            ("AV1 (AMF - AMD RDNA 3+)", "av1_amf"),
            ("AV1 (Yazılım - libsvtav1)", "libsvtav1"),
            
            // Other codecs
            ("MPEG-4", "mpeg4"),
            ("VP9", "libvpx-vp9"),
            ("WMV", "wmv2"),
            ("MJPEG", "mjpeg")
        };
    }

    /// <summary>
    /// Splits the video into frames only (without AI processing).
    /// Used for testing and debugging.
    /// </summary>
    public async Task ExtractFramesAsync(
        string inputVideoPath,
        string outputDirectory,
        int? maxFrames = null,
        IProgress<VideoProcessingProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        using var file = MediaFile.Open(inputVideoPath, new MediaOptions
        {
            VideoPixelFormat = ImagePixelFormat.Rgba32
        });

        var videoStream = file.Video;
        if (videoStream == null)
            throw new InvalidOperationException("Video stream bulunamadı.");

        int width = videoStream.Info.FrameSize.Width;
        int height = videoStream.Info.FrameSize.Height;
        int totalFrames = videoStream.Info.NumberOfFrames ?? (int)(videoStream.Info.AvgFrameRate * videoStream.Info.Duration.TotalSeconds);

        if (maxFrames.HasValue)
            totalFrames = Math.Min(totalFrames, maxFrames.Value);

        Directory.CreateDirectory(outputDirectory);

        var frameBuffer = new byte[width * height * 4];
        int extractedFrames = 0;

        while (videoStream.TryGetNextFrame(frameBuffer) && extractedFrames < totalFrames)
        {
            cancellationToken.ThrowIfCancellationRequested();

            using Bitmap bitmap = FrameBufferToBitmap(frameBuffer, width, height);

            string framePath = Path.Combine(outputDirectory, $"frame_{extractedFrames:D5}.png");
            bitmap.Save(framePath, ImageFormat.Png);

            extractedFrames++;

            progress?.Report(new VideoProcessingProgress
            {
                CurrentFrame = extractedFrames,
                TotalFrames = totalFrames,
                Status = $"Frame çıkarılıyor: {extractedFrames} / {totalFrames}"
            });

            // Yield time to UI thread
            await Task.Yield();
        }

        progress?.Report(new VideoProcessingProgress
        {
            CurrentFrame = totalFrames,
            TotalFrames = totalFrames,
            Status = "Frame çıkarma tamamlandı!"
        });
    }

    /// <summary>
    /// Converts an RGBA32 frame buffer to a Bitmap.
    /// </summary>
    private static Bitmap FrameBufferToBitmap(byte[] buffer, int width, int height)
    {
        Bitmap bitmap = new Bitmap(width, height, PixelFormat.Format32bppArgb);
        BitmapData data = bitmap.LockBits(
            new Rectangle(0, 0, width, height),
            ImageLockMode.WriteOnly,
            PixelFormat.Format32bppArgb);

        try
        {
            unsafe
            {
                byte* ptr = (byte*)data.Scan0;
                int stride = data.Stride;
                int rowBytes = width * 4;

                fixed (byte* srcBase = buffer)
                {
                    if (stride == rowBytes)
                    {
                        SimdPixelKernels.SwapRedBlue32(srcBase, ptr, width * height);
                    }
                    else
                    {
                        for (int y = 0; y < height; y++)
                        {
                            SimdPixelKernels.SwapRedBlue32(srcBase + y * rowBytes, ptr + y * stride, width);
                        }
                    }
                }
            }
        }
        finally
        {
            bitmap.UnlockBits(data);
        }

        return bitmap;
    }

    /// <summary>
    /// Converts a Bitmap to an RGBA32 buffer.
    /// </summary>
    private static void BitmapToRgbaBuffer(Bitmap bitmap, byte[] buffer)
    {
        int width = bitmap.Width;
        int height = bitmap.Height;

        BitmapData data = bitmap.LockBits(
            new Rectangle(0, 0, width, height),
            ImageLockMode.ReadOnly,
            PixelFormat.Format32bppArgb);

        try
        {
            unsafe
            {
                byte* ptr = (byte*)data.Scan0;
                int stride = data.Stride;
                int rowBytes = width * 4;

                fixed (byte* dstBase = buffer)
                {
                    if (stride == rowBytes)
                    {
                        SimdPixelKernels.SwapRedBlue32(ptr, dstBase, width * height);
                    }
                    else
                    {
                        for (int y = 0; y < height; y++)
                        {
                            SimdPixelKernels.SwapRedBlue32(ptr + y * stride, dstBase + y * rowBytes, width);
                        }
                    }
                }
            }
        }
        finally
        {
            bitmap.UnlockBits(data);
        }
    }

    public void Dispose()
    {
        // FFMediaToolkit resources are cleaned up automatically
    }

    /// <summary>
    /// Holds video metadata.
    /// </summary>
    public record VideoInfo
    {
        public int Width { get; init; }
        public int Height { get; init; }
        public double FrameRate { get; init; }
        public TimeSpan Duration { get; init; }
        public int TotalFrames { get; init; }
        public string Codec { get; init; } = string.Empty;
        public bool HasAudio { get; init; }

        public string DurationString => Duration.ToString(@"hh\:mm\:ss");
    }

    /// <summary>
    /// Video processing progress information.
    /// </summary>
    public record VideoProcessingProgress
    {
        public int CurrentFrame { get; init; }
        public int TotalFrames { get; init; }
        public string Status { get; init; } = string.Empty;

        public int Percentage => TotalFrames > 0 ? (int)((double)CurrentFrame / TotalFrames * 100) : 0;
    }

    /// <summary>
    /// Video encoder settings — all Video2X-like parameters.
    /// </summary>
    public record EncoderSettings
    {
        /// <summary>
        /// Encoder name (e.g. libx264, hevc_nvenc, h264_qsv).
        /// </summary>
        public string CodecName { get; init; } = "libx264";

        /// <summary>
        /// Constant Rate Factor (H.264/H.265). Range 0-51, lower = higher quality.
        /// Default: 18 (high quality).
        /// </summary>
        public int Crf { get; init; } = 18;

        /// <summary>
        /// Prevents VBV from dropping quality below this point in CRF mode.
        /// </summary>
        public int? CrfMax { get; init; }

        /// <summary>
        /// Quantization Parameter (H.266/VVC). Lower = higher quality.
        /// </summary>
        public int? Qp { get; init; }

        /// <summary>
        /// Encode speed vs quality balance.
        /// ultrafast, superfast, veryfast, faster, fast, medium, slow, slower, veryslow
        /// Default: Fast.
        /// </summary>
        public EncoderPreset Preset { get; init; } = EncoderPreset.Fast;

        /// <summary>
        /// Bitrate (bytes/second). 0 = use CRF.
        /// Default: 0 (CRF mode).
        /// </summary>
        public int Bitrate { get; init; } = 0;

        /// <summary>
        /// GOP (Group of Pictures) size — keyframe interval.
        /// Default: 250.
        /// </summary>
        public int GopSize { get; init; } = 250;

        /// <summary>
        /// Pixel format.
        /// YUV420p (8-bit), YUV420p10le (10-bit HDR), YUV422p, YUV444p
        /// Default: yuv420p.
        /// </summary>
        public string PixelFormat { get; init; } = "yuv420p";

        /// <summary>
        /// Optimize by content type.
        /// film, animation, grain, psnr, ssim, fastdecode, zerolatency
        /// </summary>
        public string? Tune { get; init; }

        /// <summary>
        /// Codec profile constraint.
        /// main, high, main10, baseline
        /// </summary>
        public string? Profile { get; init; }

        /// <summary>
        /// Codec level (per Annex A).
        /// 4.0, 4.1, 5.0, 5.1, 6.0
        /// </summary>
        public string? Level { get; init; }

        /// <summary>
        /// Maximum number of B-frames.
        /// Default: 4.
        /// </summary>
        public int? MaxBFrames { get; init; } = 4;

        /// <summary>
        /// Minimum quantizer value.
        /// </summary>
        public int? MinQp { get; init; }

        /// <summary>
        /// Maximum quantizer value.
        /// </summary>
        public int? MaxQp { get; init; }

        /// <summary>
        /// Scene change threshold (0-255).
        /// Default: 40.
        /// </summary>
        public int? SceneDetection { get; init; } = 40;

        /// <summary>
        /// Number of reference frames (important for NVENC).
        /// </summary>
        public int? ReferenceFrames { get; init; }

        /// <summary>
        /// Output video container format: mp4, mkv, webm.
        /// Default: mp4.
        /// </summary>
        public string ContainerFormat { get; init; } = "mp4";

        /// <summary>
        /// Default high quality settings.
        /// </summary>
        public static EncoderSettings HighQuality => new()
        {
            CodecName = "libx264",
            Crf = 18,
            Preset = EncoderPreset.Slow,
            GopSize = 250,
            PixelFormat = "yuv420p",
            Tune = "film",
            MaxBFrames = 4,
            SceneDetection = 40
        };

        /// <summary>
        /// Default fast encode settings.
        /// </summary>
        public static EncoderSettings FastEncode => new()
        {
            CodecName = "libx264",
            Crf = 20,
            Preset = EncoderPreset.Faster,
            GopSize = 250,
            PixelFormat = "yuv420p",
            MaxBFrames = 2,
            SceneDetection = 40
        };

        /// <summary>
        /// Default small file size settings.
        /// </summary>
        public static EncoderSettings SmallFile => new()
        {
            CodecName = "libx265",
            Crf = 24,
            Preset = EncoderPreset.Medium,
            GopSize = 500,
            PixelFormat = "yuv420p",
            Tune = "film",
            MaxBFrames = 4,
            SceneDetection = 40
        };
    }
}
