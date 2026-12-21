using System.Buffers;
using System.Diagnostics;
using System.Runtime.InteropServices;
using FFmpeg.AutoGen;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAIUpscaler;

public sealed record AudioProcessingSettings(
    int TargetSampleRate = 96000,
    int BitDepth = 24,
    string OutputFormat = "flac",
    bool UseLibSoxr = true,
    double SoxrPrecision = 28.0,
    float HighFreqBlend = 1.0f,
    bool NormalizePeak = true);

public sealed record AudioFileInfo(
    int Channels,
    int SampleRate,
    TimeSpan Duration,
    string CodecName,
    int BitsPerSample);

public sealed record DecodedAudio(
    float[][] Channels,
    int SampleRate,
    int OriginalSampleRate,
    TimeSpan Duration,
    string CodecName,
    IReadOnlyDictionary<string, string>? MetadataTags = null);

public sealed record AudioProcessResult(
    string OutputPath,
    float[] BeforeMono,
    int BeforeSampleRate,
    float[] AfterMono,
    int AfterSampleRate,
    TimeSpan Duration);

/// <summary>
/// FFmpeg (libavformat / libavcodec / libswresample + libsoxr 28-bit VHQ) + ONNX Audio Super-Resolution engine.
/// Re-synthesizes truncated upper frequencies of lossy audio files (MP3/OGG/AAC, etc.) at 48 kHz
/// and optionally produces 96 kHz / 192 kHz mastering output with libsoxr 28-bit precision.
/// </summary>
public static unsafe class AudioProcessor
{
    public static readonly string[] SupportedExtensions =
    {
        ".mp3", ".ogg", ".opus", ".wav", ".flac", ".aac", ".m4a", ".wma", ".aiff", ".wv", ".ac3", ".dts",
        ".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".ts"
    };

    public static string GetOpenFileDialogFilter() =>
        "Tüm Desteklenen Ses & Video (*.mp3;*.ogg;*.opus;*.wav;*.flac;*.aac;*.m4a;*.wma;*.aiff;*.wv;*.ac3;*.dts;*.mp4;*.mkv;*.webm)|*.mp3;*.ogg;*.opus;*.wav;*.flac;*.aac;*.m4a;*.wma;*.aiff;*.wv;*.ac3;*.dts;*.mp4;*.mkv;*.webm|Ses Dosyaları (*.mp3;*.ogg;*.opus;*.wav;*.flac;*.aac;*.m4a;*.wma;*.aiff;*.wv)|*.mp3;*.ogg;*.opus;*.wav;*.flac;*.aac;*.m4a;*.wma;*.aiff;*.wv|Kayıplı Ses (*.mp3;*.ogg;*.aac;*.m4a)|*.mp3;*.ogg;*.aac;*.m4a|Kayıpsız Ses (*.wav;*.flac;*.wv;*.aiff)|*.wav;*.flac;*.wv;*.aiff|Tüm Dosyalar (*.*)|*.*";

    public static AudioFileInfo? GetAudioInfo(string filePath)
    {
        if (!File.Exists(filePath)) return null;
        VideoProcessor.EnsureFFmpegLoaded();

        AVFormatContext* fmt = null;
        if (ffmpeg.avformat_open_input(&fmt, filePath, null, null) < 0 || fmt == null)
            return null;

        try
        {
            if (ffmpeg.avformat_find_stream_info(fmt, null) < 0)
                return null;

            int streamIdx = FindBestAudioStream(fmt);
            if (streamIdx < 0) return null;

            AVStream* st = fmt->streams[streamIdx];
            AVCodecParameters* par = st->codecpar;
            AVCodec* dec = ffmpeg.avcodec_find_decoder(par->codec_id);
            string codecName = dec != null
                ? (Marshal.PtrToStringAnsi((IntPtr)dec->name) ?? par->codec_id.ToString())
                : par->codec_id.ToString();

            TimeSpan dur = TimeSpan.Zero;
            if (fmt->duration != ffmpeg.AV_NOPTS_VALUE && fmt->duration > 0)
                dur = TimeSpan.FromSeconds(fmt->duration / (double)ffmpeg.AV_TIME_BASE);
            else if (st->duration != ffmpeg.AV_NOPTS_VALUE && st->duration > 0)
                dur = TimeSpan.FromSeconds(st->duration * ffmpeg.av_q2d(st->time_base));

            int ch = Math.Max(1, par->ch_layout.nb_channels);
            int sr = Math.Max(8000, par->sample_rate);
            int bits = par->bits_per_raw_sample > 0 ? par->bits_per_raw_sample : (par->bits_per_coded_sample > 0 ? par->bits_per_coded_sample : 16);

            return new AudioFileInfo(ch, sr, dur, codecName, bits);
        }
        finally
        {
            ffmpeg.avformat_close_input(&fmt);
        }
    }

    public static DecodedAudio DecodeAudioFile(string filePath, int targetSampleRate = 0, double soxrPrecision = 28.0)
    {
        VideoProcessor.EnsureFFmpegLoaded();

        AVFormatContext* fmt = null;
        if (ffmpeg.avformat_open_input(&fmt, filePath, null, null) < 0 || fmt == null)
            throw new InvalidOperationException($"Ses dosyası açılamadı: {Path.GetFileName(filePath)}");

        AVCodecContext* decCtx = null;
        SwrContext* swr = null;
        AVFrame* frame = null;
        AVPacket* pkt = null;

        try
        {
            if (ffmpeg.avformat_find_stream_info(fmt, null) < 0)
                throw new InvalidOperationException("Ses akış bilgisi okunamadı.");

            int streamIdx = FindBestAudioStream(fmt);
            if (streamIdx < 0)
                throw new InvalidOperationException("Dosyada ses akışı bulunamadı.");

            AVStream* st = fmt->streams[streamIdx];
            AVCodec* dec = ffmpeg.avcodec_find_decoder(st->codecpar->codec_id);
            if (dec == null)
                throw new InvalidOperationException("Uygun ses çözücüsü (decoder) bulunamadı.");

            decCtx = ffmpeg.avcodec_alloc_context3(dec);
            CheckAv(ffmpeg.avcodec_parameters_to_context(decCtx, st->codecpar), "avcodec_parameters_to_context");
            decCtx->pkt_timebase = st->time_base;
            CheckAv(ffmpeg.avcodec_open2(decCtx, dec, null), "avcodec_open2(audio_dec)");

            int origSr = Math.Max(8000, decCtx->sample_rate);
            int dstSr = targetSampleRate > 0 ? targetSampleRate : origSr;
            int chCount = Math.Clamp(decCtx->ch_layout.nb_channels > 0 ? decCtx->ch_layout.nb_channels : 2, 1, 2);

            AVChannelLayout inLayout = decCtx->ch_layout;
            if (inLayout.nb_channels <= 0)
                ffmpeg.av_channel_layout_default(&inLayout, chCount);

            AVChannelLayout outLayout = default;
            ffmpeg.av_channel_layout_default(&outLayout, chCount);

            swr = CreateConfiguredSwr(
                &outLayout, AVSampleFormat.AV_SAMPLE_FMT_FLTP, dstSr,
                &inLayout, decCtx->sample_fmt, origSr,
                useSoxr: dstSr != origSr,
                soxrPrecision: soxrPrecision);

            frame = ffmpeg.av_frame_alloc();
            pkt = ffmpeg.av_packet_alloc();

            var channelLists = new List<float>[chCount];
            for (int c = 0; c < chCount; c++)
                channelLists[c] = new List<float>(origSr * 4);

            static void DrainSwr(SwrContext* swrCtx, int numCh, List<float>[] chLists, AVFrame* srcFrame)
            {
                int inSamples = srcFrame != null ? srcFrame->nb_samples : 0;
                int maxOut = Math.Max(256, ffmpeg.swr_get_out_samples(swrCtx, inSamples));
                byte** outPtrs = stackalloc byte*[numCh];
                float[][] tempBuf = new float[numCh][];
                var pins = new GCHandle[numCh];

                try
                {
                    for (int c = 0; c < numCh; c++)
                    {
                        tempBuf[c] = ArrayPool<float>.Shared.Rent(maxOut);
                        pins[c] = GCHandle.Alloc(tempBuf[c], GCHandleType.Pinned);
                        outPtrs[c] = (byte*)pins[c].AddrOfPinnedObject();
                    }

                    byte** inPtrs = srcFrame != null ? srcFrame->extended_data : null;
                    int converted = ffmpeg.swr_convert(swrCtx, outPtrs, maxOut, inPtrs, inSamples);
                    if (converted > 0)
                    {
                        for (int c = 0; c < numCh; c++)
                        {
                            for (int s = 0; s < converted; s++)
                                chLists[c].Add(tempBuf[c][s]);
                        }
                    }
                }
                finally
                {
                    for (int c = 0; c < numCh; c++)
                    {
                        if (pins[c].IsAllocated) pins[c].Free();
                        if (tempBuf[c] != null) ArrayPool<float>.Shared.Return(tempBuf[c]);
                    }
                }
            }

            while (ffmpeg.av_read_frame(fmt, pkt) >= 0)
            {
                if (pkt->stream_index != streamIdx)
                {
                    ffmpeg.av_packet_unref(pkt);
                    continue;
                }

                if (ffmpeg.avcodec_send_packet(decCtx, pkt) >= 0)
                {
                    while (ffmpeg.avcodec_receive_frame(decCtx, frame) >= 0)
                    {
                        DrainSwr(swr, chCount, channelLists, frame);
                        ffmpeg.av_frame_unref(frame);
                    }
                }
                ffmpeg.av_packet_unref(pkt);
            }

            ffmpeg.avcodec_send_packet(decCtx, null);
            while (ffmpeg.avcodec_receive_frame(decCtx, frame) >= 0)
            {
                DrainSwr(swr, chCount, channelLists, frame);
                ffmpeg.av_frame_unref(frame);
            }
            // Flush swr queue
            DrainSwr(swr, chCount, channelLists, null);

            float[][] channels = new float[chCount][];
            for (int c = 0; c < chCount; c++)
                channels[c] = channelLists[c].ToArray();

            int sampleLen = channels.Length > 0 ? channels[0].Length : 0;
            TimeSpan dur = TimeSpan.FromSeconds(sampleLen / (double)Math.Max(1, dstSr));
            string codecName = dec->name != null
                ? (Marshal.PtrToStringAnsi((IntPtr)dec->name) ?? "audio")
                : "audio";

            var tags = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            AVDictionaryEntry* entry = null;
            while ((entry = ffmpeg.av_dict_get(fmt->metadata, "", entry, ffmpeg.AV_DICT_IGNORE_SUFFIX)) != null)
            {
                string? k = Marshal.PtrToStringUTF8((IntPtr)entry->key);
                string? v = Marshal.PtrToStringUTF8((IntPtr)entry->value);
                if (!string.IsNullOrWhiteSpace(k) && v != null)
                    tags[k] = v;
            }

            return new DecodedAudio(channels, dstSr, origSr, dur, codecName, tags);
        }
        finally
        {
            if (pkt != null) ffmpeg.av_packet_free(&pkt);
            if (frame != null) ffmpeg.av_frame_free(&frame);
            if (swr != null) ffmpeg.swr_free(&swr);
            if (decCtx != null) ffmpeg.avcodec_free_context(&decCtx);
            if (fmt != null) ffmpeg.avformat_close_input(&fmt);
        }
    }

    /// <summary>
    /// High-precision sample rate interpolation with FFmpeg libswresample (resampler=soxr, precision=28) (e.g. 48 kHz -> 96 kHz / 192 kHz).
    /// Fully parallelized across channels and overlapped time-chunks using CpuTopologyScheduler.EngineParallelOptions.
    /// </summary>
    public static float[][] ResampleWithSoxr(
        float[][] channels,
        int srcRate,
        int dstRate,
        double precision = 28.0,
        Action<double>? onProgress = null)
    {
        if (srcRate == dstRate || channels.Length == 0 || channels[0].Length == 0)
            return channels;

        VideoProcessor.EnsureFFmpegLoaded();
        int chCount = channels.Length;
        int inLen = channels.Min(c => c.Length);
        double ratio = (double)dstRate / srcRate;
        int exactTotalOut = (int)Math.Round(inLen * ratio);
        int workers = CpuTopologyScheduler.OptimalSimdWorkers;

        // For short buffers (< 2 sec), run directly without chunking overhead (still parallel per channel if >1 ch)
        if (inLen < Math.Max(96_000, srcRate * 2) || workers <= 1)
        {
            var shortOut = new float[chCount][];
            int done = 0;
            Parallel.For(0, chCount, CpuTopologyScheduler.EngineParallelOptions, c =>
            {
                CpuTopologyScheduler.AllowAllCoresForCurrentThread();
                shortOut[c] = ResampleMonoChunkWithSoxr(channels[c], 0, inLen, srcRate, dstRate, precision);
                int d = Interlocked.Increment(ref done);
                onProgress?.Invoke((double)d / chCount);
            });
            return shortOut;
        }

        // Split each channel into overlapped chunks for full P+E core saturation (seamless sinc boundaries)
        int padIn = Math.Max(4096, srcRate / 20); // ~50 ms guard band
        int targetChunksPerCh = Math.Max(2, (workers + chCount - 1) / chCount);
        int chunkInLen = Math.Max(48_000, (inLen + targetChunksPerCh - 1) / targetChunksPerCh);
        int numChunks = (inLen + chunkInLen - 1) / chunkInLen;
        int totalJobs = chCount * numChunks;

        float[][] output = new float[chCount][];
        for (int c = 0; c < chCount; c++)
            output[c] = new float[exactTotalOut];

        int completedJobs = 0;
        Parallel.For(0, totalJobs, CpuTopologyScheduler.EngineParallelOptions, jobIdx =>
        {
            CpuTopologyScheduler.AllowAllCoresForCurrentThread();
            int c = jobIdx / numChunks;
            int chunkIdx = jobIdx % numChunks;

            int coreStart = chunkIdx * chunkInLen;
            int coreLen = Math.Min(chunkInLen, inLen - coreStart);
            int padLeft = Math.Min(padIn, coreStart);
            int padRight = Math.Min(padIn, inLen - (coreStart + coreLen));
            int extStart = coreStart - padLeft;
            int extLen = padLeft + coreLen + padRight;

            float[] resampledExt = ResampleMonoChunkWithSoxr(channels[c], extStart, extLen, srcRate, dstRate, precision);

            int dstStart = (int)Math.Round(coreStart * ratio);
            int dstEnd = (chunkIdx == numChunks - 1)
                ? exactTotalOut
                : Math.Min(exactTotalOut, (int)Math.Round((coreStart + coreLen) * ratio));
            int copyLen = Math.Max(0, dstEnd - dstStart);
            int extOffset = (int)Math.Round(padLeft * ratio);

            if (extOffset + copyLen > resampledExt.Length)
                copyLen = Math.Max(0, resampledExt.Length - extOffset);

            if (copyLen > 0)
                Array.Copy(resampledExt, extOffset, output[c], dstStart, copyLen);

            int done = Interlocked.Increment(ref completedJobs);
            onProgress?.Invoke((double)done / totalJobs);
        });

        return output;
    }

    private static float[] ResampleMonoChunkWithSoxr(
        float[] input,
        int offset,
        int length,
        int srcRate,
        int dstRate,
        double precision)
    {
        AVChannelLayout monoLayout = default;
        ffmpeg.av_channel_layout_default(&monoLayout, 1);

        SwrContext* swr = CreateConfiguredSwr(
            &monoLayout, AVSampleFormat.AV_SAMPLE_FMT_FLTP, dstRate,
            &monoLayout, AVSampleFormat.AV_SAMPLE_FMT_FLTP, srcRate,
            useSoxr: true,
            soxrPrecision: precision);

        try
        {
            int estOut = (int)Math.Ceiling((double)length * dstRate / srcRate) + 4096;
            float[] outBuf = new float[estOut];
            fixed (float* pIn = &input[offset])
            fixed (float* pOut = outBuf)
            {
                byte* inPtr = (byte*)pIn;
                byte* outPtr = (byte*)pOut;

                int written = ffmpeg.swr_convert(swr, &outPtr, estOut, &inPtr, length);
                CheckAv(written, "swr_convert(soxr)");

                int totalWritten = written;
                int remainingCap = estOut - totalWritten;
                if (remainingCap > 0)
                {
                    byte* flushPtr = outPtr + totalWritten * sizeof(float);
                    int flushed = ffmpeg.swr_convert(swr, &flushPtr, remainingCap, null, 0);
                    if (flushed > 0)
                        totalWritten += flushed;
                }

                if (outBuf.Length != totalWritten)
                    Array.Resize(ref outBuf, totalWritten);
                return outBuf;
            }
        }
        finally
        {
            ffmpeg.swr_free(&swr);
        }
    }

    public static string ResolveOutputExtension(string format) => (format ?? "flac").ToLowerInvariant() switch
    {
        "wav" => ".wav",
        "wavpack" or "wv" => ".wv",
        "alac" or "aac" => ".m4a",
        "mp3" => ".mp3",
        "opus" => ".opus",
        _ => ".flac"
    };

    public static int ResolveEffectiveSampleRate(string format, int targetSampleRate)
    {
        int sr = targetSampleRate > 0 ? targetSampleRate : 48000;
        return (format ?? "flac").ToLowerInvariant() switch
        {
            "opus" => 48000,
            "mp3" => Math.Min(48000, sr),
            "aac" => Math.Min(96000, sr),
            _ => sr
        };
    }

    public static void EncodeAudioFile(
        string outputPath,
        float[][] channels,
        int srcSampleRate,
        AudioProcessingSettings settings,
        IReadOnlyDictionary<string, string>? metadataTags = null)
    {
        if (channels.Length == 0 || channels[0].Length == 0)
            throw new InvalidOperationException("Kodlanacak ses verisi boş.");

        VideoProcessor.EnsureFFmpegLoaded();

        string fmt = (settings.OutputFormat ?? "flac").ToLowerInvariant();
        int targetSr = ResolveEffectiveSampleRate(fmt, settings.TargetSampleRate > 0 ? settings.TargetSampleRate : srcSampleRate);

        float[][] finalChannels = targetSr != srcSampleRate
            ? ResampleWithSoxr(channels, srcSampleRate, targetSr, settings.SoxrPrecision)
            : channels;

        if (settings.NormalizePeak)
            AudioDsp.RemoveDcAndNormalizePeak(finalChannels);

        string codecName = fmt switch
        {
            "wav" => (settings.BitDepth >= 28 ? "pcm_f32le" : "pcm_s24le"),
            "wavpack" or "wv" => "wavpack",
            "alac" => "alac",
            "mp3" => "libmp3lame",
            "aac" => "aac",
            "opus" => "libopus",
            _ => "flac"
        };

        AVCodec* codec = ffmpeg.avcodec_find_encoder_by_name(codecName);
        if (codec == null && codecName == "libopus")
            codec = ffmpeg.avcodec_find_encoder_by_name("opus");
        if (codec == null)
            throw new InvalidOperationException($"FFmpeg ses kodlayıcısı bulunamadı: {codecName}");

        AVSampleFormat targetFmt = SelectBestAudioSampleFormat(codec, fmt, settings.BitDepth);

        AVFormatContext* outFmt = null;
        CheckAv(ffmpeg.avformat_alloc_output_context2(&outFmt, null, null, outputPath), "avformat_alloc_output_context2");
        AVCodecContext* encCtx = null;
        SwrContext* swr = null;
        AVFrame* frame = null;
        AVPacket* pkt = null;

        try
        {
            int chCount = finalChannels.Length;
            encCtx = ffmpeg.avcodec_alloc_context3(codec);
            encCtx->codec_id = codec->id;
            encCtx->sample_rate = targetSr;
            encCtx->sample_fmt = targetFmt;
            encCtx->time_base = new AVRational { num = 1, den = targetSr };
            ffmpeg.av_channel_layout_default(&encCtx->ch_layout, chCount);

            if (fmt is "flac" or "alac" or "wav" or "wavpack" or "wv")
                encCtx->bits_per_raw_sample = settings.BitDepth >= 28 ? 32 : 24;
            if (fmt is "opus" or "mp3" or "aac")
                encCtx->bit_rate = 320_000;

            if ((outFmt->oformat->flags & ffmpeg.AVFMT_GLOBALHEADER) != 0)
                encCtx->flags |= ffmpeg.AV_CODEC_FLAG_GLOBAL_HEADER;

            CheckAv(ffmpeg.avcodec_open2(encCtx, codec, null), $"avcodec_open2({codecName})");

            AVStream* outStream = ffmpeg.avformat_new_stream(outFmt, codec);
            outStream->id = 0;
            outStream->time_base = encCtx->time_base;
            CheckAv(ffmpeg.avcodec_parameters_from_context(outStream->codecpar, encCtx), "avcodec_parameters_from_context");

            if ((outFmt->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0)
                CheckAv(ffmpeg.avio_open(&outFmt->pb, outputPath, ffmpeg.AVIO_FLAG_WRITE), "avio_open");

            if (metadataTags != null && metadataTags.Count > 0)
            {
                foreach (var kv in metadataTags)
                    ffmpeg.av_dict_set(&outFmt->metadata, kv.Key, kv.Value, 0);
            }

            CheckAv(ffmpeg.avformat_write_header(outFmt, null), "avformat_write_header");

            swr = CreateConfiguredSwr(
                &encCtx->ch_layout, targetFmt, targetSr,
                &encCtx->ch_layout, AVSampleFormat.AV_SAMPLE_FMT_FLTP, targetSr,
                useSoxr: false,
                soxrPrecision: settings.SoxrPrecision);

            int frameSamples = encCtx->frame_size > 0 ? encCtx->frame_size : 4096;
            frame = ffmpeg.av_frame_alloc();
            pkt = ffmpeg.av_packet_alloc();

            int totalSamples = finalChannels.Min(c => c.Length);
            long pts = 0;
            var pins = new GCHandle[chCount];
            try
            {
                for (int c = 0; c < chCount; c++)
                    pins[c] = GCHandle.Alloc(finalChannels[c], GCHandleType.Pinned);

                byte** srcPtrs = stackalloc byte*[chCount];
                for (int offset = 0; offset < totalSamples; offset += frameSamples)
                {
                    int n = Math.Min(frameSamples, totalSamples - offset);
                    frame->format = (int)targetFmt;
                    frame->sample_rate = targetSr;
                    frame->nb_samples = n;
                    ffmpeg.av_channel_layout_copy(&frame->ch_layout, &encCtx->ch_layout);
                    CheckAv(ffmpeg.av_frame_get_buffer(frame, 0), "av_frame_get_buffer(audio)");

                    for (int c = 0; c < chCount; c++)
                        srcPtrs[c] = (byte*)pins[c].AddrOfPinnedObject() + offset * sizeof(float);

                    CheckAv(ffmpeg.swr_convert(swr, frame->extended_data, n, srcPtrs, n), "swr_convert(encode)");
                    frame->pts = pts;
                    pts += n;

                    SendAudioFrameAndWritePackets(encCtx, outFmt, outStream, frame, pkt);
                    ffmpeg.av_frame_unref(frame);
                }
            }
            finally
            {
                for (int c = 0; c < chCount; c++)
                    if (pins[c].IsAllocated) pins[c].Free();
            }

            // Flush encoder
            SendAudioFrameAndWritePackets(encCtx, outFmt, outStream, null, pkt);
            CheckAv(ffmpeg.av_write_trailer(outFmt), "av_write_trailer");
            AppLogger.Info("Ses kaydedildi: {0} ({1} Hz, {2}-bit, {3}, SoX Precision={4:F0}-bit)",
                Path.GetFileName(outputPath), targetSr, settings.BitDepth, codecName, settings.SoxrPrecision);
        }
        finally
        {
            if (pkt != null) ffmpeg.av_packet_free(&pkt);
            if (frame != null) ffmpeg.av_frame_free(&frame);
            if (swr != null) ffmpeg.swr_free(&swr);
            if (encCtx != null) ffmpeg.avcodec_free_context(&encCtx);
            if (outFmt != null)
            {
                if ((outFmt->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0 && outFmt->pb != null)
                    ffmpeg.avio_closep(&outFmt->pb);
                ffmpeg.avformat_free_context(outFmt);
            }
        }
    }

    private static void SendAudioFrameAndWritePackets(
        AVCodecContext* encCtx,
        AVFormatContext* outFmt,
        AVStream* outStream,
        AVFrame* frame,
        AVPacket* pkt)
    {
        CheckAv(ffmpeg.avcodec_send_frame(encCtx, frame), "avcodec_send_frame");
        while (true)
        {
            int ret = ffmpeg.avcodec_receive_packet(encCtx, pkt);
            if (ret == ffmpeg.AVERROR(ffmpeg.EAGAIN) || ret == ffmpeg.AVERROR_EOF)
                break;
            CheckAv(ret, "avcodec_receive_packet");

            ffmpeg.av_packet_rescale_ts(pkt, encCtx->time_base, outStream->time_base);
            pkt->stream_index = outStream->index;
            CheckAv(ffmpeg.av_interleaved_write_frame(outFmt, pkt), "av_interleaved_write_frame");
            ffmpeg.av_packet_unref(pkt);
        }
    }

    private static SwrContext* CreateConfiguredSwr(
        AVChannelLayout* outLayout,
        AVSampleFormat outFmt,
        int outSr,
        AVChannelLayout* inLayout,
        AVSampleFormat inFmt,
        int inSr,
        bool useSoxr,
        double soxrPrecision)
    {
        SwrContext* swr = null;
        CheckAv(ffmpeg.swr_alloc_set_opts2(&swr, outLayout, outFmt, outSr, inLayout, inFmt, inSr, 0, null), "swr_alloc_set_opts2");
        if (useSoxr)
        {
            int rOpt = ffmpeg.av_opt_set(swr, "resampler", "soxr", 0);
            if (rOpt >= 0)
            {
                ffmpeg.av_opt_set_double(swr, "precision", Math.Clamp(soxrPrecision, 16.0, 33.0), 0);
                ffmpeg.av_opt_set_int(swr, "cheby", 1, 0);
            }
        }
        CheckAv(ffmpeg.swr_init(swr), "swr_init");
        return swr;
    }

    private static AVSampleFormat SelectBestAudioSampleFormat(AVCodec* codec, string fmt, int bitDepth)
    {
        var supported = new List<AVSampleFormat>();
#pragma warning disable CS0618 // AVCodec.sample_fmts remains supported across FFmpeg 7.x/8.x runtimes
        AVSampleFormat* sampleFmts = codec->sample_fmts;
#pragma warning restore CS0618
        if (sampleFmts != null)
        {
            for (int i = 0; sampleFmts[i] != AVSampleFormat.AV_SAMPLE_FMT_NONE; i++)
                supported.Add(sampleFmts[i]);
        }

        if (fmt == "wav")
        {
            if (bitDepth >= 28 && supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_FLT))
                return AVSampleFormat.AV_SAMPLE_FMT_FLT;
            if (supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_S32))
                return AVSampleFormat.AV_SAMPLE_FMT_S32;
        }

        if (fmt is "wavpack" or "wv")
        {
            if (bitDepth >= 28 && supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_FLTP))
                return AVSampleFormat.AV_SAMPLE_FMT_FLTP;
            if (supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_S32P))
                return AVSampleFormat.AV_SAMPLE_FMT_S32P;
        }

        if (fmt is "opus" or "aac")
        {
            if (supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_FLTP)) return AVSampleFormat.AV_SAMPLE_FMT_FLTP;
            if (supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_FLT)) return AVSampleFormat.AV_SAMPLE_FMT_FLT;
            if (supported.Contains(AVSampleFormat.AV_SAMPLE_FMT_S16)) return AVSampleFormat.AV_SAMPLE_FMT_S16;
        }

        foreach (var cand in new[]
        {
            AVSampleFormat.AV_SAMPLE_FMT_S32P,
            AVSampleFormat.AV_SAMPLE_FMT_S32,
            AVSampleFormat.AV_SAMPLE_FMT_FLTP,
            AVSampleFormat.AV_SAMPLE_FMT_FLT,
            AVSampleFormat.AV_SAMPLE_FMT_S16P,
            AVSampleFormat.AV_SAMPLE_FMT_S16
        })
        {
            if (supported.Contains(cand))
                return cand;
        }

        return supported.Count > 0 ? supported[0] : AVSampleFormat.AV_SAMPLE_FMT_FLT;
    }

    private static int FindBestAudioStream(AVFormatContext* fmt)
    {
        for (int i = 0; i < fmt->nb_streams; i++)
        {
            if (fmt->streams[i]->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_AUDIO)
                return i;
        }
        return -1;
    }

    private static void CheckAv(int ret, string stage)
    {
        if (ret < 0)
        {
            byte* buf = stackalloc byte[256];
            ffmpeg.av_strerror(ret, buf, 256);
            string msg = Marshal.PtrToStringAnsi((IntPtr)buf) ?? $"AVError {ret}";
            throw new InvalidOperationException($"{stage} hatası: {msg}");
        }
    }

    // ==================== ONNX AUDIO SUPER-RESOLUTION ENGINE ====================

    public static Task<AudioProcessResult> ProcessAudioFileAsync(
        string inputPath,
        string outputPath,
        string modelPath,
        DeviceEnumerator.DeviceInfo device,
        string backend,
        AudioProcessingSettings settings,
        IProgress<(double percent, string status)>? progress = null,
        CancellationToken cancellationToken = default)
    {
        return CpuTopologyScheduler.RunOnEngineAsync(() =>
        {
            CpuTopologyScheduler.AllowAllCoresForCurrentThread();
            cancellationToken.ThrowIfCancellationRequested();

            progress?.Report((5.0, "Ses çözülüyor ve analiz ediliyor..."));
            var rawDecoded = DecodeAudioFile(inputPath, targetSampleRate: 0, settings.SoxrPrecision);
            float[] beforeMono = AudioDsp.MixToMono(rawDecoded.Channels);
            int beforeSr = rawDecoded.SampleRate;

            cancellationToken.ThrowIfCancellationRequested();
            progress?.Report((14.0, "48 kHz AI çalışma alanı hazırlanıyor..."));

            const int aiSampleRate = 48000;
            float[][] working48k = rawDecoded.SampleRate == aiSampleRate
                ? rawDecoded.Channels
                : ResampleWithSoxr(rawDecoded.Channels, rawDecoded.SampleRate, aiSampleRate, settings.SoxrPrecision);

            string modelFile = Path.GetFileName(modelPath).ToLowerInvariant();
            string modelDir = Path.GetDirectoryName(modelPath) ?? AppContext.BaseDirectory;

            InferenceSession? primarySession = null;
            InferenceSession? companionSession = null;
            InferenceSession? vaeFeatSession = null;
            InferenceSession? vaeDecSession = null;
            InferenceSession? vocoderSession = null;
            string activeBackend;

            float[][] RunChannels(string chosenBackend, out string usedBackend)
            {
                primarySession?.Dispose();
                companionSession?.Dispose();
                vaeFeatSession?.Dispose();
                vaeDecSession?.Dispose();
                vocoderSession?.Dispose();
                vaeFeatSession = null;
                vaeDecSession = null;
                vocoderSession = null;

                primarySession = LoadAudioSession(modelPath, device, chosenBackend, out usedBackend);
                companionSession = TryLoadCompanionAudioSession(modelFile, modelDir, device, chosenBackend);
                if (modelFile == "ddpm.onnx")
                {
                    vaeFeatSession = LoadAudioSession(Path.Combine(modelDir, "vae_feature_extract.onnx"), device, chosenBackend, out _);
                    vaeDecSession = LoadAudioSession(Path.Combine(modelDir, "vae_decoder.onnx"), device, chosenBackend, out _);
                    vocoderSession = LoadAudioSession(Path.Combine(modelDir, "vocoder.onnx"), device, chosenBackend, out _);
                }

                AppLogger.Info("Ses AI boru hattı başlatıldı: {0}{1} [{2}] ({3} kanal, {4} -> 48000 Hz -> {5} Hz)",
                    Path.GetFileName(modelPath),
                    (companionSession != null || vaeDecSession != null) ? " + Eksekütör/Vokoder" : string.Empty,
                    usedBackend, working48k.Length, rawDecoded.SampleRate, settings.TargetSampleRate);

                string backendTag = usedBackend;
                int chCount = working48k.Length;
                float[][] out48k = new float[chCount][];

                for (int c = 0; c < chCount; c++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    float chBasePct = 20.0f + (c * 58.0f / chCount);
                    float chSpanPct = 58.0f / chCount;
                    string chLabel = chCount > 1 ? (c == 0 ? "Sol Kanal" : "Sağ Kanal") : "Mono";

                    var chProgress = new Progress<double>(localFrac =>
                    {
                        progress?.Report((chBasePct + localFrac * chSpanPct, $"🎵 {chLabel} ({(int)(localFrac * 100)}%) • [{backendTag}]"));
                    });

                    out48k[c] = modelFile == "ddpm.onnx"
                        ? RunAudioSrDiffusion48k(
                            working48k[c],
                            modelDir,
                            primarySession,
                            vaeFeatSession!,
                            vaeDecSession!,
                            vocoderSession!,
                            chProgress,
                            cancellationToken)
                        : ProcessSingleChannel48k(
                            working48k[c],
                            aiSampleRate,
                            modelFile,
                            primarySession,
                            companionSession,
                            settings,
                            chProgress,
                            cancellationToken);

                    // Preserve original baseband & patch synthesized upper harmonics (BWE) or guard full-band restoration against screeching
                    StabilizeChannelOutput(working48k[c], out48k[c], aiSampleRate, modelFile, settings.HighFreqBlend);
                }

                return out48k;
            }

            float[][] enhanced48k;
            try
            {
                try
                {
                    enhanced48k = RunChannels(backend, out activeBackend);
                }
                catch (OnnxRuntimeException ex) when (!string.Equals(backend, "CPU", StringComparison.OrdinalIgnoreCase))
                {
                    AppLogger.Warn("Ses modelinde donanım yürütmesi atlandı ({0}), CPU ile sürdürülüyor: {1}", Path.GetFileName(modelPath), ex.Message);
                    enhanced48k = RunChannels("CPU", out activeBackend);
                }
            }
            finally
            {
                primarySession?.Dispose();
                companionSession?.Dispose();
                vaeFeatSession?.Dispose();
                vaeDecSession?.Dispose();
                vocoderSession?.Dispose();
            }

            cancellationToken.ThrowIfCancellationRequested();
            string resampleMsg = settings.TargetSampleRate != aiSampleRate
                ? $"libsoxr {settings.SoxrPrecision:F0}-bit ({settings.TargetSampleRate / 1000.0:0.#} kHz) ile enterpole ediliyor..."
                : $"Ses kaydediliyor ({settings.OutputFormat.ToUpperInvariant()} {settings.BitDepth}-bit)...";
            progress?.Report((84.0, resampleMsg));

            float[][] mastered = settings.TargetSampleRate != aiSampleRate
                ? ResampleWithSoxr(
                    enhanced48k,
                    aiSampleRate,
                    settings.TargetSampleRate,
                    settings.SoxrPrecision,
                    frac => progress?.Report((84.0 + frac * 9.0, resampleMsg)))
                : enhanced48k;

            if (settings.NormalizePeak)
                AudioDsp.RemoveDcAndNormalizePeak(mastered);

            progress?.Report((94.0, "Ses kodlanıyor..."));
            var outTags = AdvancedOptionsForm.PreserveMetadata ? rawDecoded.MetadataTags : null;
            EncodeAudioFile(outputPath, mastered, settings.TargetSampleRate, settings, outTags);

            float[] afterMono = AudioDsp.MixToMono(mastered);
            int actualOutSr = ResolveEffectiveSampleRate(settings.OutputFormat, settings.TargetSampleRate);

            progress?.Report((100.0, $"Tamamlandı: {Path.GetFileName(outputPath)}"));
            return new AudioProcessResult(outputPath, beforeMono, beforeSr, afterMono, actualOutSr, rawDecoded.Duration);
        }, cancellationToken);
    }

    private static InferenceSession LoadAudioSession(string modelPath, DeviceEnumerator.DeviceInfo device, string backend, out string activeBackend)
    {
        var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            EnableMemoryPattern = true
        };

        bool isOpenVino = string.Equals(backend, "OpenVINO", StringComparison.OrdinalIgnoreCase);
        bool wantPlainCpu = string.Equals(backend, "CPU", StringComparison.OrdinalIgnoreCase)
                         || (device.DeviceType == DeviceEnumerator.DeviceType.CPU && !isOpenVino);

        if (!wantPlainCpu)
        {
            try
            {
                if (string.Equals(backend, "TensorRT", StringComparison.OrdinalIgnoreCase))
                {
                    string trtCacheDir = Path.Combine(
                        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                        "LocalAIUpscaler",
                        "trt_cache");
                    Directory.CreateDirectory(trtCacheDir);
                    using var trtOpts = new OrtTensorRTProviderOptions();
                    trtOpts.UpdateOptions(new Dictionary<string, string>
                    {
                        ["device_id"] = "0",
                        ["trt_engine_cache_enable"] = "1",
                        ["trt_engine_cache_path"] = trtCacheDir,
                        ["trt_timing_cache_enable"] = "1",
                        ["trt_timing_cache_path"] = trtCacheDir
                    });
                    opts.AppendExecutionProvider_Tensorrt(trtOpts);
                    opts.AppendExecutionProvider_CUDA(0);
                    var trtSess = new InferenceSession(modelPath, opts);
                    activeBackend = "TensorRT (NVIDIA GPU #0)";
                    return trtSess;
                }
                else if (string.Equals(backend, "CUDA", StringComparison.OrdinalIgnoreCase))
                {
                    opts.AppendExecutionProvider_CUDA(0);
                    var cudaSess = new InferenceSession(modelPath, opts);
                    activeBackend = "CUDA (NVIDIA GPU #0)";
                    return cudaSess;
                }
                else if (string.Equals(backend, "ROCm", StringComparison.OrdinalIgnoreCase))
                {
                    opts.AppendExecutionProvider_ROCm(0);
                    var rocmSess = new InferenceSession(modelPath, opts);
                    activeBackend = "ROCm (AMD GPU #0)";
                    return rocmSess;
                }
                else if (string.Equals(backend, "QNN", StringComparison.OrdinalIgnoreCase))
                {
                    bool preferGpu = device.DeviceType is DeviceEnumerator.DeviceType.iGPU or DeviceEnumerator.DeviceType.dGPU;
                    string backendDll = preferGpu ? "QnnGpu.dll" : "QnnHtp.dll";
                    var qnnOpts = new Dictionary<string, string> { ["backend_path"] = backendDll };
                    if (!preferGpu) qnnOpts["htp_performance_mode"] = "burst";
                    opts.AppendExecutionProvider("QNN", qnnOpts);
                    var qnnSess = new InferenceSession(modelPath, opts);
                    activeBackend = preferGpu ? "QNN (Adreno GPU)" : "QNN (Hexagon NPU)";
                    return qnnSess;
                }
                else if (isOpenVino || device.DeviceType == DeviceEnumerator.DeviceType.NPU)
                {
                    if (OpenVinoEpManager.TryAppendOpenVinoProvider(opts, device, out var ovLabel, out var ovErr))
                    {
                        var ovSess = new InferenceSession(modelPath, opts);
                        activeBackend = ovLabel;
                        return ovSess;
                    }
                    AppLogger.Warn("Ses modelinde OpenVINO Plugin EP eklenemedi ({0}): {1}", Path.GetFileName(modelPath), ovErr ?? "Bilinmeyen hata");
                }
                else if (device.VendorId == 0x10DE)
                {
                    opts.AppendExecutionProvider_CUDA(0);
                    var cudaSess = new InferenceSession(modelPath, opts);
                    activeBackend = "CUDA (NVIDIA GPU #0)";
                    return cudaSess;
                }
                else if (device.VendorId == 0x8086)
                {
                    if (OpenVinoEpManager.TryAppendOpenVinoProvider(opts, device, out var ovLabel, out _))
                    {
                        var ovSess = new InferenceSession(modelPath, opts);
                        activeBackend = ovLabel;
                        return ovSess;
                    }
                }
                else if (device.VendorId == 0x1002)
                {
                    opts.AppendExecutionProvider_ROCm(0);
                    var rocmSess = new InferenceSession(modelPath, opts);
                    activeBackend = "ROCm (AMD GPU #0)";
                    return rocmSess;
                }
            }
            catch (Exception ex)
            {
                AppLogger.Warn("Ses modelinde donanım sağlayıcısı atlandı ({0}), CPU kullanılıyor: {1}", Path.GetFileName(modelPath), ex.Message);
            }
        }

        var cpuOpts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Math.Max(1, CpuTopologyScheduler.Topology.PhysicalCoreCount)
        };
        activeBackend = "CPU";
        return new InferenceSession(modelPath, cpuOpts);
    }

    private static InferenceSession? TryLoadCompanionAudioSession(string primaryFileLower, string dir, DeviceEnumerator.DeviceInfo device, string backend)
    {
        string? compName = primaryFileLower switch
        {
            "analysis.onnx" => "vocoder.onnx",
            "feature_extractor.int8_1.onnx" => "decoder_1.onnx",
            "feature_extractor.int8_2.onnx" => "decoder_2.onnx",
            "backbone.onnx" => "spec_head.onnx",
            "flowfield.onnx" => "bigvgan.onnx",
            _ => null
        };
        if (compName == null) return null;

        string compPath = Path.Combine(dir, compName);
        if (!File.Exists(compPath))
            throw new FileNotFoundException($"Boru hattı alt modülü bulunamadı: {compName}", compPath);

        return LoadAudioSession(compPath, device, backend, out _);
    }

    private static float[] ProcessSingleChannel48k(
        float[] input48k,
        int sr,
        string modelFile,
        InferenceSession primary,
        InferenceSession? companion,
        AudioProcessingSettings settings,
        IProgress<double> progress,
        CancellationToken ct)
    {
        if (input48k.Length == 0) return input48k;

        if (modelFile.StartsWith("ap_bwe_"))
            return RunApBwe48k(input48k, primary, progress, ct);

        if (modelFile.StartsWith("mossformer2_sr"))
            return RunMossFormer2Sr48k(input48k, sr, primary, progress, ct);

        if (modelFile == "analysis.onnx" && companion != null)
            return RunVoiceFixer48k(input48k, sr, primary, companion, progress, ct);

        if (modelFile.StartsWith("hush-v"))
            return RunHushSpectral(input48k, primary, progress, ct);

        if (modelFile.StartsWith("dpdfnet"))
            return RunDpdfNet(input48k, modelFile, primary, progress, ct);

        if (modelFile.StartsWith("denoiser_core"))
            return RunDenoiserCore(input48k, primary, progress, ct);

        if (modelFile == "backbone.onnx" && companion != null)
            return RunBackboneSpecHead(input48k, sr, primary, companion, progress, ct);

        if (modelFile.StartsWith("feature_extractor.int8") && companion != null)
            return RunFeatureExtractorDecoder(input48k, sr, primary, companion, progress, ct);

        if (modelFile == "flowfield.onnx" && companion != null)
            return RunFlowFieldBigVgan(input48k, sr, primary, companion, progress, ct);

        if (modelFile == "universr_audio.onnx")
            return RunUniverSr48k(input48k, primary, progress, ct);

        return RunFlashSr16kTo48k(input48k, primary, progress, ct);
    }

    private static float[] RunApBwe48k(float[] input48k, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // ap_bwe_8k_48k / ap_bwe_12k_48k: mag_nb [1, 513, 12601], pha_nb [1, 513, 12601] -> nFft=1024, winSize=320, hop=80
        const int nFft = 1024;
        const int winSize = 320;
        const int hop = 80;
        const int fixedT = 12601;
        const int bins = 513;

        float[] apBweWindow = AudioDsp.CreateZeroPaddedPeriodicHannWindow(nFft, winSize);
        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true, customWindow: apBweWindow);
        int totalFrames = stft.NumFrames;
        float[] outReal = new float[totalFrames * bins];
        float[] outImag = new float[totalFrames * bins];

        int chunkStep = Math.Max(1, fixedT - 256);
        int totalChunks = Math.Max(1, (int)Math.Ceiling(totalFrames / (double)chunkStep));

        var magIn = new DenseTensor<float>(new[] { 1, bins, fixedT });
        var phaIn = new DenseTensor<float>(new[] { 1, bins, fixedT });
        float[] frameWeightSum = new float[totalFrames];

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startF = ci * chunkStep;
            if (startF >= totalFrames) break;
            int validT = Math.Min(fixedT, totalFrames - startF);

            magIn.Buffer.Span.Clear();
            phaIn.Buffer.Span.Clear();

            for (int t = 0; t < validT; t++)
            {
                int row = (startF + t) * bins;
                for (int b = 0; b < bins; b++)
                {
                    float re = stft.Real[row + b];
                    float im = stft.Imag[row + b];
                    float mag = MathF.Sqrt(re * re + im * im);
                    float pha = MathF.Atan2(im, re);
                    // Official AP-BWE operates on linear STFT magnitude; 0-padding is true silence.
                    magIn[0, b, t] = mag;
                    phaIn[0, b, t] = pha;
                }
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("mag_nb", magIn),
                NamedOnnxValue.CreateFromTensor("pha_nb", phaIn)
            };

            using var res = session.Run(inputs);
            var magOut = res.First(r => r.Name == "mag_wb").AsTensor<float>();
            var phaOut = res.First(r => r.Name == "pha_wb").AsTensor<float>();

            // Detect whether this ONNX export outputs linear magnitude (standard AP-BWE) or log-magnitude
            int negCount = 0, sampleCount = 0;
            int stepT = Math.Max(1, validT / 32);
            for (int t = 0; t < validT; t += stepT)
            {
                for (int b = 0; b < bins; b += 8)
                {
                    float v = magOut[0, b, t];
                    if (float.IsFinite(v))
                    {
                        sampleCount++;
                        if (v < -0.5f) negCount++;
                    }
                }
            }
            bool isLogMagOutput = sampleCount > 0 && negCount > sampleCount / 3;

            for (int t = 0; t < validT; t++)
            {
                float w = (totalChunks == 1) ? 1f : 0.5f * (1f - MathF.Cos(MathF.PI * MathF.Min(1f, MathF.Min(t + 1, validT - t) / 128f)));
                if (w < 0.01f) w = 0.01f;
                int gf = startF + t;
                int row = gf * bins;
                frameWeightSum[gf] += w;

                for (int b = 0; b < bins; b++)
                {
                    float rawM = magOut[0, b, t];
                    float m = !float.IsFinite(rawM)
                        ? 0f
                        : (isLogMagOutput
                            ? MathF.Exp(Math.Clamp(rawM, -16f, 6f))
                            : Math.Clamp(rawM, 0f, 512f));
                    float p = phaOut[0, b, t];
                    if (!float.IsFinite(p)) p = 0f;
                    outReal[row + b] += m * MathF.Cos(p) * w;
                    outImag[row + b] += m * MathF.Sin(p) * w;
                }
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        for (int f = 0; f < totalFrames; f++)
        {
            float inv = frameWeightSum[f] > 1e-6f ? (1f / frameWeightSum[f]) : 1f;
            int row = f * bins;
            for (int b = 0; b < bins; b++)
            {
                outReal[row + b] *= inv;
                outImag[row + b] *= inv;
            }
        }

        return AudioDsp.ComputeIstft(outReal, outImag, totalFrames, nFft, hop, input48k.Length, centerPad: true, customWindow: apBweWindow);
    }

    private static float[] RunMossFormer2Sr48k(float[] input48k, int sr, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // mel [1, 80, 1500] -> wav [1, 384000] (hop = 256)
        const int nFft = 1024;
        const int hop = 256;
        const int nMels = 80;
        const int fixedFrames = 1500;
        const int chunkSamples = fixedFrames * hop; // 384000

        float[,] melFb = AudioDsp.BuildMelFilterbank(sr, nFft, nMels, 0f, sr * 0.5f, slaneyNorm: true);
        int bins = nFft / 2 + 1;
        int hopSamples = chunkSamples - 4096;
        int totalChunks = Math.Max(1, (int)Math.Ceiling(input48k.Length / (double)hopSamples));

        float[] outAcc = new float[input48k.Length];
        float[] weightAcc = new float[input48k.Length];
        float[] winChunk = AudioDsp.CreateSymmetricHannWindow(chunkSamples);
        var melTensor = new DenseTensor<float>(new[] { 1, nMels, fixedFrames });

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startS = ci * hopSamples;
            if (startS >= input48k.Length) break;

            float[] slice = new float[chunkSamples];
            int copyLen = Math.Min(chunkSamples, input48k.Length - startS);
            Array.Copy(input48k, startS, slice, 0, copyLen);

            var stft = AudioDsp.ComputeStft(slice, nFft, hop, centerPad: true);
            melTensor.Buffer.Span.Fill(MathF.Log(1e-5f));

            int framesToFill = Math.Min(fixedFrames, stft.NumFrames);
            for (int t = 0; t < framesToFill; t++)
            {
                int row = t * bins;
                for (int m = 0; m < nMels; m++)
                {
                    double e = 0.0;
                    for (int b = 0; b < bins; b++)
                    {
                        float re = stft.Real[row + b];
                        float im = stft.Imag[row + b];
                        e += melFb[m, b] * MathF.Sqrt(re * re + im * im);
                    }
                    melTensor[0, m, t] = MathF.Log((float)Math.Max(1e-5, e));
                }
            }

            using var res = session.Run(new[] { NamedOnnxValue.CreateFromTensor("mel", melTensor) });
            var wavOut = res.First().AsTensor<float>();

            for (int i = 0; i < copyLen; i++)
            {
                float w = totalChunks == 1 ? 1f : winChunk[i] + 0.02f;
                float s = wavOut[0, i];
                if (!float.IsFinite(s)) s = slice[i];
                outAcc[startS + i] += s * w;
                weightAcc[startS + i] += w;
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        for (int i = 0; i < outAcc.Length; i++)
            outAcc[i] = weightAcc[i] > 1e-6f ? outAcc[i] / weightAcc[i] : input48k[i];

        return outAcc;
    }

    private static float[] RunVoiceFixer48k(
        float[] input48k,
        int sr,
        InferenceSession analysis,
        InferenceSession vocoder,
        IProgress<double> progress,
        CancellationToken ct)
    {
        // analysis: sp [1, 1, T, 1025] -> mel [1, 1, T, 128]
        // vocoder: mel [1, 1, T, 128] -> wav [1, 1, N]
        // VoiceFixer operates natively at 44.1 kHz (nFft=2048, hop=441 = 10ms)
        const int nativeSr = 44100;
        const int nFft = 2048;
        const int hop = 441;
        const int bins = 1025;
        float[] input44k = AudioDsp.ResampleMono(input48k, sr, nativeSr);
        int chunkSamples = nativeSr * 6; // 6s chunks
        int stepSamples = chunkSamples - 4096;
        int totalChunks = Math.Max(1, (int)Math.Ceiling(input44k.Length / (double)stepSamples));

        float[] outAcc = new float[input44k.Length];
        float[] weightAcc = new float[input44k.Length];

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startS = ci * stepSamples;
            int copyLen = Math.Min(chunkSamples, input44k.Length - startS);
            float[] slice = new float[copyLen];
            Array.Copy(input44k, startS, slice, 0, copyLen);

            var stft = AudioDsp.ComputeStft(slice, nFft, hop, centerPad: true);
            int paddedT = ((stft.NumFrames + 7) / 8) * 8;
            var spTensor = new DenseTensor<float>(new[] { 1, 1, paddedT, bins });

            for (int t = 0; t < stft.NumFrames; t++)
            {
                int row = t * bins;
                for (int b = 0; b < bins; b++)
                {
                    float re = stft.Real[row + b];
                    float im = stft.Imag[row + b];
                    spTensor[0, 0, t, b] = MathF.Sqrt(re * re + im * im);
                }
            }

            string anIn = analysis.InputMetadata.Keys.First();
            using var resAn = analysis.Run(new[] { NamedOnnxValue.CreateFromTensor(anIn, spTensor) });
            var melOut = resAn.First().AsTensor<float>();

            string vocIn = vocoder.InputMetadata.Keys.First();
            using var resVoc = vocoder.Run(new[] { NamedOnnxValue.CreateFromTensor(vocIn, melOut) });
            var wavDense = ToDense(resVoc.First().AsTensor<float>());
            var wavOut = wavDense.Buffer.Span;

            int validOut = Math.Min(copyLen, wavOut.Length);
            for (int i = 0; i < validOut; i++)
            {
                float w = totalChunks == 1 ? 1f : MathF.Sin(MathF.PI * (i + 1f) / (validOut + 1f)) + 0.05f;
                float val = wavOut[i];
                if (!float.IsFinite(val)) val = slice[i];
                outAcc[startS + i] += val * w;
                weightAcc[startS + i] += w;
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        for (int i = 0; i < outAcc.Length; i++)
            outAcc[i] = weightAcc[i] > 1e-6f ? outAcc[i] / weightAcc[i] : input44k[i];

        return AudioDsp.ResampleMono(outAcc, nativeSr, sr, targetLength: input48k.Length);
    }

    private static float[] RunHushSpectral(float[] input48k, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // spec [1, 2049, T, 2] -> out [1, 2049, T, 2]
        const int nFft = 4096;
        const int hop = 1024;
        const int bins = 2049;

        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true);
        int chunkT = 256;
        int totalChunks = Math.Max(1, (int)Math.Ceiling(stft.NumFrames / (double)chunkT));
        float[] outR = new float[stft.NumFrames * bins];
        float[] outI = new float[stft.NumFrames * bins];

        string inName = session.InputMetadata.Keys.First();
        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startF = ci * chunkT;
            int validT = Math.Min(chunkT, stft.NumFrames - startF);
            int padT = ((validT + 15) / 16) * 16;

            var specTensor = new DenseTensor<float>(new[] { 1, bins, padT, 2 });
            for (int t = 0; t < validT; t++)
            {
                int row = (startF + t) * bins;
                for (int b = 0; b < bins; b++)
                {
                    specTensor[0, b, t, 0] = stft.Real[row + b];
                    specTensor[0, b, t, 1] = stft.Imag[row + b];
                }
            }

            using var res = session.Run(new[] { NamedOnnxValue.CreateFromTensor(inName, specTensor) });
            var outTen = res.First().AsTensor<float>();
            for (int t = 0; t < validT; t++)
            {
                int row = (startF + t) * bins;
                for (int b = 0; b < bins; b++)
                {
                    float r = outTen[0, b, t, 0];
                    float im = outTen[0, b, t, 1];
                    outR[row + b] = float.IsFinite(r) ? r : stft.Real[row + b];
                    outI[row + b] = float.IsFinite(im) ? im : stft.Imag[row + b];
                }
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        return AudioDsp.ComputeIstft(outR, outI, stft.NumFrames, nFft, hop, input48k.Length, centerPad: true);
    }

    private static float[] RunDpdfNet(float[] input48k, string modelFile, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        bool is48kHr = modelFile.Contains("48khz");
        int nativeSr = is48kHr ? 48000 : 16000;
        int nFft = is48kHr ? 960 : 320;
        int hop = nFft / 2;
        int bins = nFft / 2 + 1;

        float[] workIn = is48kHr ? input48k : AudioDsp.ResampleMono(input48k, 48000, nativeSr);
        var stft = AudioDsp.ComputeStft(workIn, nFft, hop, centerPad: true);
        float[] outR = new float[stft.NumFrames * bins];
        float[] outI = new float[stft.NumFrames * bins];

        int stateLen = session.InputMetadata.TryGetValue("state_in", out var sMeta) && sMeta.Dimensions.Length > 0 && sMeta.Dimensions[0] > 0
            ? sMeta.Dimensions[0]
            : 56436;

        float[] state = new float[stateLen];
        var specIn = new DenseTensor<float>(new[] { 1, 1, bins, 2 });

        for (int t = 0; t < stft.NumFrames; t++)
        {
            if ((t & 31) == 0) ct.ThrowIfCancellationRequested();

            int row = t * bins;
            for (int b = 0; b < bins; b++)
            {
                specIn[0, 0, b, 0] = stft.Real[row + b];
                specIn[0, 0, b, 1] = stft.Imag[row + b];
            }

            var stateTensor = new DenseTensor<float>(state.AsMemory(), new[] { stateLen });
            using var res = session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor("spec", specIn),
                NamedOnnxValue.CreateFromTensor("state_in", stateTensor)
            });

            var specOut = res.First(r => r.Name == "spec_e").AsTensor<float>();
            var stateDense = ToDense(res.First(r => r.Name == "state_out").AsTensor<float>());
            stateDense.Buffer.Span.CopyTo(state);

            for (int b = 0; b < bins; b++)
            {
                float r = specOut[0, 0, b, 0];
                float im = specOut[0, 0, b, 1];
                outR[row + b] = float.IsFinite(r) ? r : stft.Real[row + b];
                outI[row + b] = float.IsFinite(im) ? im : stft.Imag[row + b];
            }

            if ((t & 63) == 0 || t == stft.NumFrames - 1)
                progress.Report((t + 1.0) / stft.NumFrames);
        }

        float[] outNative = AudioDsp.ComputeIstft(outR, outI, stft.NumFrames, nFft, hop, workIn.Length, centerPad: true);
        return is48kHr ? outNative : AudioDsp.ResampleMono(outNative, nativeSr, 48000, targetLength: input48k.Length);
    }

    private static float[] RunDenoiserCore(float[] input48k, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // spec_ri [1, 2, 63, 257]
        const int nFft = 512;
        const int hop = 256;
        const int bins = 257;
        const int fixedT = 63;

        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true);
        float[] outR = new float[stft.NumFrames * bins];
        float[] outI = new float[stft.NumFrames * bins];
        int totalChunks = Math.Max(1, (int)Math.Ceiling(stft.NumFrames / (double)fixedT));
        var specIn = new DenseTensor<float>(new[] { 1, 2, fixedT, bins });

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startF = ci * fixedT;
            int validT = Math.Min(fixedT, stft.NumFrames - startF);
            specIn.Buffer.Span.Clear();

            for (int t = 0; t < validT; t++)
            {
                int row = (startF + t) * bins;
                for (int b = 0; b < bins; b++)
                {
                    specIn[0, 0, t, b] = stft.Real[row + b];
                    specIn[0, 1, t, b] = stft.Imag[row + b];
                }
            }

            using var res = session.Run(new[] { NamedOnnxValue.CreateFromTensor("spec_ri", specIn) });
            var enh = res.First().AsTensor<float>();
            for (int t = 0; t < validT; t++)
            {
                int row = (startF + t) * bins;
                for (int b = 0; b < bins; b++)
                {
                    float r = enh[0, 0, t, b];
                    float im = enh[0, 1, t, b];
                    outR[row + b] = float.IsFinite(r) ? r : stft.Real[row + b];
                    outI[row + b] = float.IsFinite(im) ? im : stft.Imag[row + b];
                }
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        return AudioDsp.ComputeIstft(outR, outI, stft.NumFrames, nFft, hop, input48k.Length, centerPad: true);
    }

    private static float[] RunBackboneSpecHead(
        float[] input48k,
        int sr,
        InferenceSession backbone,
        InferenceSession specHead,
        IProgress<double> progress,
        CancellationToken ct)
    {
        // backbone: mel [-1, 80, -1] -> hidden [-1, -1, 512] -> spec_head: real, imag
        const int nFft = 1024;
        const int hop = 256;
        const int nMels = 80;
        var melFb = AudioDsp.BuildMelFilterbank(sr, nFft, nMels, 0f, sr * 0.5f, true);
        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true);
        int bins = nFft / 2 + 1;
        int totalFrames = stft.NumFrames;

        var melTen = new DenseTensor<float>(new[] { 1, nMels, totalFrames });
        for (int t = 0; t < totalFrames; t++)
        {
            int row = t * bins;
            for (int m = 0; m < nMels; m++)
            {
                double e = 0.0;
                for (int b = 0; b < bins; b++)
                    e += melFb[m, b] * MathF.Sqrt(stft.Real[row + b] * stft.Real[row + b] + stft.Imag[row + b] * stft.Imag[row + b]);
                melTen[0, m, t] = MathF.Log((float)Math.Max(1e-5, e));
            }
        }

        progress.Report(0.35);
        ct.ThrowIfCancellationRequested();

        using var bRes = backbone.Run(new[] { NamedOnnxValue.CreateFromTensor("mel", melTen) });
        var hidden = bRes.First().AsTensor<float>();

        progress.Report(0.70);
        ct.ThrowIfCancellationRequested();

        using var sRes = specHead.Run(new[] { NamedOnnxValue.CreateFromTensor("hidden", hidden) });
        var realTen = sRes.First(r => r.Name == "real").AsTensor<float>();
        var imagTen = sRes.First(r => r.Name == "imag").AsTensor<float>();

        int outBins = realTen.Dimensions[1] == bins || realTen.Dimensions.Length < 3 ? bins : Math.Min(bins, realTen.Dimensions[1]);
        int outT = realTen.Dimensions[2];
        float[] outR = new float[outT * outBins];
        float[] outI = new float[outT * outBins];
        bool binsFirst = realTen.Dimensions[1] == outBins;

        for (int t = 0; t < outT; t++)
        {
            int row = t * outBins;
            for (int b = 0; b < outBins; b++)
            {
                float r = binsFirst ? realTen[0, b, t] : realTen[0, t, b];
                float im = binsFirst ? imagTen[0, b, t] : imagTen[0, t, b];
                outR[row + b] = float.IsFinite(r) ? r : 0f;
                outI[row + b] = float.IsFinite(im) ? im : 0f;
            }
        }

        progress.Report(1.0);
        return AudioDsp.ComputeIstft(outR, outI, outT, (outBins - 1) * 2, hop, input48k.Length, centerPad: true);
    }

    private static float[] RunFeatureExtractorDecoder(
        float[] input48k,
        int sr,
        InferenceSession featExt,
        InferenceSession decoder,
        IProgress<double> progress,
        CancellationToken ct)
    {
        // featExt: input_features [-1, T, 160] -> last_hidden_state [-1, T, 1024] -> decoder: features [-1, 1024, T] -> waveform [-1, 1, N]
        const int nFft = 2048;
        const int hop = 480;
        const int nMels = 160;
        var melFb = AudioDsp.BuildMelFilterbank(sr, nFft, nMels, 0f, sr * 0.5f, true);
        int bins = nFft / 2 + 1;

        int chunkSamples = 48000 * 6;
        int totalChunks = Math.Max(1, (int)Math.Ceiling(input48k.Length / (double)chunkSamples));
        float[] output = new float[input48k.Length];

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int startS = ci * chunkSamples;
            int len = Math.Min(chunkSamples, input48k.Length - startS);
            float[] slice = new float[len];
            Array.Copy(input48k, startS, slice, 0, len);

            var stft = AudioDsp.ComputeStft(slice, nFft, hop, centerPad: true);
            int T = stft.NumFrames;
            var melIn = new DenseTensor<float>(new[] { 1, T, nMels });
            for (int t = 0; t < T; t++)
            {
                int row = t * bins;
                for (int m = 0; m < nMels; m++)
                {
                    double e = 0.0;
                    for (int b = 0; b < bins; b++)
                        e += melFb[m, b] * MathF.Sqrt(stft.Real[row + b] * stft.Real[row + b] + stft.Imag[row + b] * stft.Imag[row + b]);
                    melIn[0, t, m] = MathF.Log((float)Math.Max(1e-5, e));
                }
            }

            string fInName = featExt.InputMetadata.Keys.First();
            using var fRes = featExt.Run(new[] { NamedOnnxValue.CreateFromTensor(fInName, melIn) });
            var hidden = fRes.First().AsTensor<float>(); // [1, T', 1024]

            int hidT = hidden.Dimensions[1];
            int hidC = hidden.Dimensions[2];
            var decIn = new DenseTensor<float>(new[] { 1, hidC, hidT });
            for (int t = 0; t < hidT; t++)
                for (int c = 0; c < hidC; c++)
                    decIn[0, c, t] = hidden[0, t, c];

            string dInName = decoder.InputMetadata.Keys.First();
            using var dRes = decoder.Run(new[] { NamedOnnxValue.CreateFromTensor(dInName, decIn) });
            var wavDense = ToDense(dRes.First().AsTensor<float>());
            var wavSpan = wavDense.Buffer.Span;

            int valid = Math.Min(len, wavSpan.Length);
            for (int i = 0; i < valid; i++)
                output[startS + i] = float.IsFinite(wavSpan[i]) ? wavSpan[i] : slice[i];

            progress.Report((ci + 1.0) / totalChunks);
        }

        return output;
    }

    private static float[] RunFlowFieldBigVgan(
        float[] input48k,
        int sr,
        InferenceSession flowfield,
        InferenceSession bigvgan,
        IProgress<double> progress,
        CancellationToken ct)
    {
        // flowfield: x [-1, -1, 256], times [1], cond [-1, -1, 256] -> velocity [-1, -1, 256]
        // bigvgan: mel [-1, 256, -1] -> wav [-1, 1, -1]
        const int nFft = 2048;
        const int hop = 480;
        const int nMels = 256;
        var melFb = AudioDsp.BuildMelFilterbank(sr, nFft, nMels, 0f, sr * 0.5f, true);
        int bins = nFft / 2 + 1;

        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true);
        int T = stft.NumFrames;
        var cond = new DenseTensor<float>(new[] { 1, T, nMels });
        var x = new DenseTensor<float>(new[] { 1, T, nMels });

        var rnd = new Random(42);
        for (int t = 0; t < T; t++)
        {
            int row = t * bins;
            for (int m = 0; m < nMels; m++)
            {
                double e = 0.0;
                for (int b = 0; b < bins; b++)
                    e += melFb[m, b] * MathF.Sqrt(stft.Real[row + b] * stft.Real[row + b] + stft.Imag[row + b] * stft.Imag[row + b]);
                cond[0, t, m] = MathF.Log((float)Math.Max(1e-5, e));
                // Flow matching prior x_0 ~ N(0, I)
                double u1 = Math.Max(1e-7, rnd.NextDouble());
                double u2 = rnd.NextDouble();
                x[0, t, m] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
            }
        }

        const int eulerSteps = 12;
        float dt = 1f / eulerSteps;
        var timeTen = new DenseTensor<float>(new[] { 1 });
        for (int step = 0; step < eulerSteps; step++)
        {
            ct.ThrowIfCancellationRequested();
            timeTen[0] = step * dt;
            using var res = flowfield.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor("x", x),
                NamedOnnxValue.CreateFromTensor("times", timeTen),
                NamedOnnxValue.CreateFromTensor("cond", cond)
            });
            var velDense = ToDense(res.First().AsTensor<float>());
            var vel = velDense.Buffer.Span;
            var xSpan = x.Buffer.Span;
            for (int k = 0; k < xSpan.Length && k < vel.Length; k++)
            {
                float v = vel[k];
                if (float.IsFinite(v))
                    xSpan[k] = Math.Clamp(xSpan[k] + v * dt, -20f, 10f);
            }

            progress.Report(0.75 * (step + 1) / eulerSteps);
        }

        // BigVGAN [1, 256, T] with safe log-mel bounds to prevent vocoder oscillation
        var melBg = new DenseTensor<float>(new[] { 1, nMels, T });
        for (int t = 0; t < T; t++)
            for (int m = 0; m < nMels; m++)
            {
                float mv = x[0, t, m];
                melBg[0, m, t] = float.IsFinite(mv) ? Math.Clamp(mv, -12f, 2f) : cond[0, t, m];
            }

        using var vocRes = bigvgan.Run(new[] { NamedOnnxValue.CreateFromTensor("mel", melBg) });
        var vocDense = ToDense(vocRes.First().AsTensor<float>());
        var wavSpan = vocDense.Buffer.Span;

        float[] result = new float[input48k.Length];
        int copyN = Math.Min(result.Length, wavSpan.Length);
        for (int i = 0; i < copyN; i++)
            result[i] = float.IsFinite(wavSpan[i]) ? wavSpan[i] : input48k[i];

        progress.Report(1.0);
        return result;
    }

    private static float[] RunFlashSr16kTo48k(float[] input48k, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // FlashSR (model.onnx): audio_values [1, N_16k] -> reconstruction [1, 3*N_16k] (16 kHz -> 48 kHz)
        string inName = session.InputMetadata.Keys.First();
        float[] input16k = AudioDsp.ResampleMono(input48k, 48000, 16000);
        const int chunkLen16k = 16000 * 4;
        const int overlap16k = 1024;
        int step16k = chunkLen16k - overlap16k;
        int totalChunks = Math.Max(1, (int)Math.Ceiling(input16k.Length / (double)step16k));

        float[] outAcc = new float[input48k.Length];
        float[] weightAcc = new float[input48k.Length];

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int start16k = ci * step16k;
            int len16k = Math.Min(chunkLen16k, input16k.Length - start16k);
            var ten = new DenseTensor<float>(new[] { 1, len16k });
            input16k.AsSpan(start16k, len16k).CopyTo(ten.Buffer.Span);

            using var res = session.Run(new[] { NamedOnnxValue.CreateFromTensor(inName, ten) });
            var outDense = ToDense(res.First().AsTensor<float>());
            var outSpan = outDense.Buffer.Span;

            int start48k = start16k * 3;
            int overlap48k = overlap16k * 3;
            int valid = Math.Min(outSpan.Length, Math.Max(0, input48k.Length - start48k));

            for (int i = 0; i < valid; i++)
            {
                float w = totalChunks == 1 ? 1f : (i < overlap48k ? (i + 1f) / overlap48k : 1f);
                float val = float.IsFinite(outSpan[i]) ? outSpan[i] : input48k[start48k + i];
                outAcc[start48k + i] += val * w;
                weightAcc[start48k + i] += w;
            }

            progress.Report((ci + 1.0) / totalChunks);
        }

        for (int i = 0; i < outAcc.Length; i++)
            outAcc[i] = weightAcc[i] > 1e-6f ? outAcc[i] / weightAcc[i] : input48k[i];

        return outAcc;
    }

    private static float[] RunUniverSr48k(float[] input48k, InferenceSession session, IProgress<double> progress, CancellationToken ct)
    {
        // UniverSR (universr_audio.onnx): complex STFT Flow Matching (n_fft=1024, hop=512, hann, center=true)
        // Inputs: x [1, 2, 432, T], t [1], y [1, 2, 256, T] -> v [1, 2, 432, T] (T must be multiple of 16)
        const int nFft = 1024;
        const int hop = 512;
        const int bins = 513;
        const int lrBins = 256;
        const int hrStartBin = 80; // 512 - 432
        const int hrBins = 432;
        const float alpha = 0.2f;
        const float compEps = 1e-4f;
        const int odeSteps = 4;

        var stft = AudioDsp.ComputeStft(input48k, nFft, hop, centerPad: true);
        int origFrames = stft.NumFrames;
        if (origFrames <= 0) return (float[])input48k.Clone();

        int paddedFrames = ((origFrames + 15) / 16) * 16;
        // Build amplitude-compressed LR spectrum y [1, 2, 256, paddedFrames]
        float[] yBuf = new float[2 * lrBins * paddedFrames];
        int lrPlane = lrBins * paddedFrames;
        for (int f = 0; f < paddedFrames; f++)
        {
            int srcF = f < origFrames ? f : origFrames - 1;
            int row = srcF * bins;
            for (int b = 0; b < lrBins; b++)
            {
                float re = stft.Real[row + b] + compEps;
                float im = stft.Imag[row + b];
                float mag = MathF.Sqrt(re * re + im * im);
                float cMag = MathF.Pow(MathF.Max(mag, 1e-12f), alpha);
                float scale = mag > 1e-12f ? (cMag / mag) : 0f;
                int dst = b * paddedFrames + f;
                yBuf[dst] = re * scale;
                yBuf[lrPlane + dst] = im * scale;
            }
        }

        int hrPlane = hrBins * paddedFrames;
        int hrTotal = 2 * hrPlane;
        float[] xState = new float[hrTotal];
        // Deterministic Box-Muller Gaussian noise x0 ~ N(0, 1)
        var rng = new Random(42);
        for (int i = 0; i + 1 < hrTotal; i += 2)
        {
            double u1 = Math.Max(1e-7, rng.NextDouble());
            double u2 = rng.NextDouble();
            double r = Math.Sqrt(-2.0 * Math.Log(u1));
            double theta = 2.0 * Math.PI * u2;
            xState[i] = (float)(r * Math.Cos(theta));
            xState[i + 1] = (float)(r * Math.Sin(theta));
        }

        var yTen = new DenseTensor<float>(yBuf, new[] { 1, 2, lrBins, paddedFrames });
        float dt = 1.0f / odeSteps;
        float[] k1 = new float[hrTotal];
        float[] xMid = new float[hrTotal];

        for (int step = 0; step < odeSteps; step++)
        {
            ct.ThrowIfCancellationRequested();
            float t0 = step * dt;
            var xTen0 = new DenseTensor<float>(xState, new[] { 1, 2, hrBins, paddedFrames });
            var tTen0 = new DenseTensor<float>(new[] { t0 }, new[] { 1 });
            using (var res0 = session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor("x", xTen0),
                NamedOnnxValue.CreateFromTensor("t", tTen0),
                NamedOnnxValue.CreateFromTensor("y", yTen)
            }))
            {
                ToDense(res0.First().AsTensor<float>()).Buffer.Span.CopyTo(k1);
            }

            // Midpoint ODE step
            for (int i = 0; i < hrTotal; i++)
                xMid[i] = xState[i] + 0.5f * dt * k1[i];

            var xTenM = new DenseTensor<float>(xMid, new[] { 1, 2, hrBins, paddedFrames });
            var tTenM = new DenseTensor<float>(new[] { t0 + 0.5f * dt }, new[] { 1 });
            using (var resM = session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor("x", xTenM),
                NamedOnnxValue.CreateFromTensor("t", tTenM),
                NamedOnnxValue.CreateFromTensor("y", yTen)
            }))
            {
                var k2 = ToDense(resM.First().AsTensor<float>()).Buffer.Span;
                for (int i = 0; i < hrTotal; i++)
                    xState[i] += dt * k2[i];
            }

            progress.Report((step + 1.0) / odeSteps);
        }

        // Reassemble full STFT [origFrames * bins]: keep LR [0..255], use generated HR [256..511], zero Nyquist [512]
        float[] outR = new float[origFrames * bins];
        float[] outI = new float[origFrames * bins];
        const float invAlpha = 1.0f / alpha; // 5.0
        for (int f = 0; f < origFrames; f++)
        {
            int row = f * bins;
            for (int b = 0; b < lrBins; b++)
            {
                outR[row + b] = stft.Real[row + b];
                outI[row + b] = stft.Imag[row + b];
            }
            for (int b = lrBins; b < 512; b++)
            {
                int hrB = b - hrStartBin;
                int src = hrB * paddedFrames + f;
                float cr = xState[src];
                float ci = xState[hrPlane + src];
                float cMag = MathF.Sqrt(cr * cr + ci * ci);
                if (cMag > 1e-7f)
                {
                    float mag = MathF.Pow(cMag, invAlpha);
                    float s = mag / cMag;
                    outR[row + b] = cr * s;
                    outI[row + b] = ci * s;
                }
            }
        }

        return AudioDsp.ComputeIstft(outR, outI, origFrames, nFft, hop, input48k.Length, centerPad: true);
    }

    private static float[] RunAudioSrDiffusion48k(
        float[] input48k,
        string modelDir,
        InferenceSession ddpm,
        InferenceSession vaeFeat,
        InferenceSession vaeDec,
        InferenceSession vocoder,
        IProgress<double> progress,
        CancellationToken ct)
    {
        // AudioSR (port-audiosr-onnx): 5.12s (245760 samples) windows -> mel [1,1,512,256] -> latent [1,16,64,32]
        const int winSamples = 245760;
        const int overlapSamples = 24576; // 0.512s Hann crossfade
        const int stepSamples = winSamples - overlapSamples;
        const int melFrames = 512;
        const int nMels = 256;
        const int latentT = 64;
        const int latentF = 32;
        const int latentCh = 16;
        const int latentSize = latentCh * latentT * latentF; // 32768
        const float scaleFactor = 0.33424014f;
        const float cfgScale = 3.5f;
        const float uncondVal = -11.4981f;
        const int ddimSteps = 25;

        float[] alphasCumprod = LoadNpyFloatArray(Path.Combine(modelDir, "alphas_cumprod.npy"));
        float[] melBasis = LoadNpyFloatArray(Path.Combine(modelDir, "mel_basis.npy")); // [256, 1025]
        float[] hann2048 = AudioDsp.CreatePeriodicHannWindow(2048);

        int totalChunks = Math.Max(1, (int)Math.Ceiling(Math.Max(1, input48k.Length - overlapSamples) / (double)stepSamples));
        float[] outAcc = new float[input48k.Length];
        float[] weightAcc = new float[input48k.Length];

        var rng = new Random(42);
        void FillGaussian(float[] dst)
        {
            for (int i = 0; i + 1 < dst.Length; i += 2)
            {
                double u1 = Math.Max(1e-7, rng.NextDouble());
                double u2 = rng.NextDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                double th = 2.0 * Math.PI * u2;
                dst[i] = (float)(r * Math.Cos(th));
                dst[i + 1] = (float)(r * Math.Sin(th));
            }
            if (dst.Length % 2 == 1) dst[^1] = 0f;
        }

        // Uniform+1 DDIM schedule over [0..999]
        int[] timesteps = new int[ddimSteps];
        for (int s = 0; s < ddimSteps; s++)
            timesteps[s] = Math.Clamp((int)Math.Floor(s * (1000.0 / ddimSteps)) + 1, 1, alphasCumprod.Length - 1);

        float[] chunkBuf = new float[winSamples];
        float[] featNoise = new float[latentSize];
        float[] z = new float[latentSize];
        float[] condLatent = new float[latentSize];
        float[] ddpmIn = new float[2 * 2 * latentSize]; // batch=2 [cond, uncond], 32 channels

        for (int ci = 0; ci < totalChunks; ci++)
        {
            ct.ThrowIfCancellationRequested();
            int start = ci * stepSamples;
            int copyLen = Math.Min(winSamples, Math.Max(0, input48k.Length - start));
            Array.Clear(chunkBuf, 0, winSamples);
            if (copyLen > 0)
                Array.Copy(input48k, start, chunkBuf, 0, copyLen);

            float peak = 0f;
            for (int i = 0; i < copyLen; i++)
                if (MathF.Abs(chunkBuf[i]) > peak) peak = MathF.Abs(chunkBuf[i]);
            float normScale = peak > 1e-5f ? (0.9f / peak) : 1.0f;
            if (peak > 1e-5f)
                for (int i = 0; i < winSamples; i++) chunkBuf[i] *= normScale;

            float[] mel = ComputeAudioSrLogMel(chunkBuf, melBasis, hann2048);
            FillGaussian(featNoise);

            var melTen = new DenseTensor<float>(mel, new[] { 1, 1, melFrames, nMels });
            var fNoiseTen = new DenseTensor<float>(featNoise, new[] { 1, latentCh, latentT, latentF });
            using (var fRes = vaeFeat.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor("mel", melTen),
                NamedOnnxValue.CreateFromTensor("noise", fNoiseTen)
            }))
            {
                ToDense(fRes.First().AsTensor<float>()).Buffer.Span.CopyTo(condLatent);
            }
            for (int i = 0; i < latentSize; i++)
                condLatent[i] *= scaleFactor;

            FillGaussian(z);

            for (int si = ddimSteps - 1; si >= 0; si--)
            {
                ct.ThrowIfCancellationRequested();
                int tCur = timesteps[si];
                int tPrev = si > 0 ? timesteps[si - 1] : 0;

                // Batch=2: [0] = [z, condLatent], [1] = [z, uncondVal]
                Array.Copy(z, 0, ddpmIn, 0, latentSize);
                Array.Copy(condLatent, 0, ddpmIn, latentSize, latentSize);
                Array.Copy(z, 0, ddpmIn, 2 * latentSize, latentSize);
                Array.Fill(ddpmIn, uncondVal, 3 * latentSize, latentSize);

                var xTen = new DenseTensor<float>(ddpmIn, new[] { 2, 32, latentT, latentF });
                var tTen = new DenseTensor<long>(new long[] { tCur, tCur }, new[] { 2 });
                using var dRes = ddpm.Run(new[]
                {
                    NamedOnnxValue.CreateFromTensor("x", xTen),
                    NamedOnnxValue.CreateFromTensor("timesteps", tTen)
                });
                var vSpan = ToDense(dRes.First().AsTensor<float>()).Buffer.Span;

                float alphaT = alphasCumprod[tCur];
                float alphaPrev = si > 0 ? alphasCumprod[tPrev] : 1.0f;
                float sqrtAlphaT = MathF.Sqrt(alphaT);
                float sqrtOneMinusAlphaT = MathF.Sqrt(MathF.Max(0f, 1f - alphaT));
                float sqrtAlphaPrev = MathF.Sqrt(alphaPrev);
                float sqrtOneMinusAlphaPrev = MathF.Sqrt(MathF.Max(0f, 1f - alphaPrev));

                for (int i = 0; i < latentSize; i++)
                {
                    float vCond = vSpan[i];
                    float vUncond = vSpan[latentSize + i];
                    float v = vUncond + cfgScale * (vCond - vUncond);
                    float x0 = sqrtAlphaT * z[i] - sqrtOneMinusAlphaT * v;
                    float eps = sqrtAlphaT * v + sqrtOneMinusAlphaT * z[i];
                    z[i] = sqrtAlphaPrev * x0 + sqrtOneMinusAlphaPrev * eps;
                }

                double chunkFrac = (double)(ddimSteps - si) / ddimSteps;
                progress.Report((ci + chunkFrac) / totalChunks);
            }

            // Decode latent -> mel [1,1,512,256] -> transpose [1,256,512] -> vocoder wav [1,1,245760]
            float[] decMel = new float[melFrames * nMels];
            using (var decRes = vaeDec.Run(new[] { NamedOnnxValue.CreateFromTensor("z", new DenseTensor<float>(z, new[] { 1, latentCh, latentT, latentF })) }))
            {
                ToDense(decRes.First().AsTensor<float>()).Buffer.Span.CopyTo(decMel);
            }

            float[] vocMel = new float[nMels * melFrames];
            for (int f = 0; f < melFrames; f++)
                for (int m = 0; m < nMels; m++)
                    vocMel[m * melFrames + f] = decMel[f * nMels + m];

            float[] wavOut = new float[winSamples];
            using (var vocRes = vocoder.Run(new[] { NamedOnnxValue.CreateFromTensor("mel", new DenseTensor<float>(vocMel, new[] { 1, nMels, melFrames })) }))
            {
                var wSpan = ToDense(vocRes.First().AsTensor<float>()).Buffer.Span;
                wSpan[..Math.Min(winSamples, wSpan.Length)].CopyTo(wavOut);
            }

            float invNorm = peak > 1e-5f ? (1.0f / normScale) : 1.0f;
            int valid = Math.Min(winSamples, Math.Max(0, input48k.Length - start));
            for (int i = 0; i < valid; i++)
            {
                float w = 1f;
                if (ci > 0 && i < overlapSamples) w = i / (float)overlapSamples;
                else if (ci + 1 < totalChunks && i >= winSamples - overlapSamples) w = (winSamples - 1 - i) / (float)overlapSamples;
                float val = float.IsFinite(wavOut[i]) ? wavOut[i] * invNorm : input48k[start + i];
                outAcc[start + i] += val * w;
                weightAcc[start + i] += w;
            }
        }

        for (int i = 0; i < outAcc.Length; i++)
            outAcc[i] = weightAcc[i] > 1e-6f ? outAcc[i] / weightAcc[i] : input48k[i];

        return outAcc;
    }

    private static float[] ComputeAudioSrLogMel(float[] chunk245760, float[] melBasis, float[] hann2048)
    {
        const int pad = 784;
        const int nFft = 2048;
        const int hop = 480;
        const int bins = 1025;
        const int nMels = 256;
        const int frames = 512;
        int n = chunk245760.Length;
        float[] padded = new float[n + 2 * pad];
        for (int i = 0; i < pad; i++)
            padded[i] = chunk245760[Math.Min(n - 1, pad - i)];
        Array.Copy(chunk245760, 0, padded, pad, n);
        for (int i = 0; i < pad; i++)
            padded[pad + n + i] = chunk245760[Math.Max(0, n - 2 - i)];

        var stft = AudioDsp.ComputeStft(padded, nFft, hop, centerPad: false, customWindow: hann2048);
        int useFrames = Math.Min(frames, stft.NumFrames);
        float[] logMel = new float[frames * nMels];

        Parallel.For(0, useFrames, CpuTopologyScheduler.EngineParallelOptions, f =>
        {
            int sRow = f * bins;
            int mRow = f * nMels;
            float[] mag = new float[bins];
            for (int b = 0; b < bins; b++)
            {
                float re = stft.Real[sRow + b];
                float im = stft.Imag[sRow + b];
                mag[b] = MathF.Sqrt(re * re + im * im);
            }
            for (int m = 0; m < nMels; m++)
            {
                int bOff = m * bins;
                double sum = 0.0;
                for (int b = 0; b < bins; b++)
                    sum += melBasis[bOff + b] * mag[b];
                logMel[mRow + m] = MathF.Log(MathF.Max((float)sum, 1e-5f));
            }
        });

        return logMel;
    }

    private static float[] LoadNpyFloatArray(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs);
        byte[] magic = br.ReadBytes(6);
        if (magic.Length < 6 || magic[0] != 0x93 || magic[1] != (byte)'N')
            throw new InvalidDataException($"Geçersiz NPY dosyası: {path}");
        byte major = br.ReadByte();
        _ = br.ReadByte(); // minor
        int headerLen = major >= 2 ? br.ReadInt32() : br.ReadUInt16();
        string header = System.Text.Encoding.ASCII.GetString(br.ReadBytes(headerLen));
        bool isF8 = header.Contains("'<f8'") || header.Contains("\"<f8\"");
        long remainingBytes = fs.Length - fs.Position;
        int elemSize = isF8 ? 8 : 4;
        int count = (int)(remainingBytes / elemSize);
        float[] result = new float[count];
        if (isF8)
        {
            for (int i = 0; i < count; i++) result[i] = (float)br.ReadDouble();
        }
        else
        {
            for (int i = 0; i < count; i++) result[i] = br.ReadSingle();
        }
        return result;
    }

    private static DenseTensor<float> ToDense(Tensor<float> tensor) =>
        tensor as DenseTensor<float> ?? tensor.ToDenseTensor();

    private static bool IsBandwidthExtensionModel(string modelFileLower) =>
        modelFileLower.StartsWith("ap_bwe_")
        || modelFileLower.StartsWith("mossformer2_sr")
        || modelFileLower == "flowfield.onnx"
        || modelFileLower == "backbone.onnx"
        || modelFileLower == "model.onnx"
        || modelFileLower == "universr_audio.onnx"
        || modelFileLower == "ddpm.onnx"
        || modelFileLower.StartsWith("feature_extractor.int8");

    private static float? GetNominalModelCutoffHz(string modelFileLower)
    {
        if (modelFileLower.Contains("ap_bwe_8k")) return 8000f;
        if (modelFileLower.Contains("ap_bwe_12k")) return 12000f;
        return null; // Auto-detect from input spectrum
    }

    private static void StabilizeChannelOutput(float[] dry48k, float[] wet48k, int sampleRate, string modelFileLower, float blend)
    {
        int n = Math.Min(dry48k.Length, wet48k.Length);
        if (n == 0) return;

        int badSamples = 0;
        for (int i = 0; i < n; i++)
        {
            float v = wet48k[i];
            if (!float.IsFinite(v) || MathF.Abs(v) > 4.0f)
                badSamples++;
        }

        float dryRms = AudioDsp.ComputeRms(dry48k);
        float wetRms = AudioDsp.ComputeRms(wet48k);

        // Guard against exploding/corrupted model output (screeching / NaN overflow)
        bool isCorrupted = badSamples > n * 0.25 || wetRms <= 1e-7f || (dryRms > 1e-5f && wetRms > dryRms * 25.0f);
        if (isCorrupted)
        {
            Array.Copy(dry48k, wet48k, n);
            return;
        }

        // Clean isolated NaN/Inf spikes before spectral crossover or full-band blending
        for (int i = 0; i < n; i++)
        {
            if (!float.IsFinite(wet48k[i]))
                wet48k[i] = dry48k[i];
            else
                wet48k[i] = Math.Clamp(wet48k[i], -4.0f, 4.0f);
        }

        // Bandwidth-Extension / Audio-SR models: preserve 100% of untouched original baseband and patch
        // only the synthesized upper harmonics above the detected cutoff with per-frame anti-screech ceiling.
        if (IsBandwidthExtensionModel(modelFileLower))
        {
            float[] patched = AudioDsp.PatchHighFrequenciesSpectral(
                dry48k,
                wet48k,
                sampleRate,
                highFreqBlend: blend,
                maxModelCutoffHz: GetNominalModelCutoffHz(modelFileLower));
            Array.Copy(patched, wet48k, Math.Min(n, patched.Length));
            return;
        }

        // Full-band restoration/denoising models: apply per-window RMS envelope guard against screeching bursts
        float globalGain = (dryRms > 1e-6f && wetRms > 1e-6f) ? Math.Clamp(dryRms / wetRms, 0.5f, 1.5f) : 1.0f;
        float dryWeight = Math.Clamp(1.0f - blend, 0f, 1f);
        float wetWeight = 1.0f - dryWeight;

        const int winLen = 512;
        for (int start = 0; start < n; start += winLen)
        {
            int len = Math.Min(winLen, n - start);
            double dSq = 0.0, wSq = 0.0;
            for (int i = 0; i < len; i++)
            {
                float d = dry48k[start + i];
                float w = wet48k[start + i] * globalGain;
                dSq += d * d;
                wSq += w * w;
            }
            float dWinRms = MathF.Sqrt((float)(dSq / len));
            float wWinRms = MathF.Sqrt((float)(wSq / len));

            // If this local window explodes > 3.5x above dry RMS, clamp its gain to prevent screaming spikes
            float localAtten = (dWinRms > 1e-5f && wWinRms > dWinRms * 3.5f)
                ? (dWinRms * 1.5f) / Math.Max(1e-6f, wWinRms)
                : 1.0f;
            float effGain = globalGain * localAtten;

            for (int i = 0; i < len; i++)
            {
                float wVal = wet48k[start + i] * effGain;
                wet48k[start + i] = Math.Clamp(dryWeight * dry48k[start + i] + wetWeight * wVal, -1.0f, 1.0f);
            }
        }
    }
}
