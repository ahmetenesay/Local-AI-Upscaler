using System.Runtime.InteropServices;
using FFmpeg.AutoGen;

namespace LocalAIUpscaler;

/// <summary>
/// True 10-bit (P010LE / YUV420P10LE) video writer based on FFmpeg.AutoGen (avcodec-61 / avformat-61 / swscale-8).
/// Exceeds FFMediaToolkit's 8-bit limit to produce HEVC NVENC (P010LE), AV1 NVENC/SVT-AV1, and libx265 (YUV420P10LE) 10-bit output.
/// </summary>
public sealed unsafe class Ffmpeg10BitVideoWriter : IDisposable
{
    private AVFormatContext* _outFmtCtx;
    private AVStream* _outVideoStream;
    private AVCodecContext* _videoCodecCtx;
    private SwsContext* _swsCtx;
    private SwsContext* _swsCtx64;
    private AVFrame* _yuvFrame;
    private AVPacket* _pkt;

    private AVFormatContext* _inAudioFmtCtx;
    private AVStream* _outAudioStream;
    private int _inAudioStreamIndex = -1;
    private bool _audioEof = true;
    private double _audioWrittenSec;
    private AVPacket* _audioPkt;

    private readonly int _width;
    private readonly int _height;
    private readonly int _fps;
    private readonly AVPixelFormat _targetPixFmt;
    private long _framePts;
    private bool _headerWritten;
    private bool _finished;
    private bool _disposed;

    public string ActiveCodecName { get; }
    public AVPixelFormat ActivePixelFormat => _targetPixFmt;

    public Ffmpeg10BitVideoWriter(
        string outputPath,
        int width,
        int height,
        int fps,
        VideoProcessor.EncoderSettings settings,
        string? sourceAudioVideoPath = null)
    {
        _width = width;
        _height = height;
        _fps = Math.Max(1, fps);

        VideoProcessor.EnsureFFmpegLoaded();

        string requestedCodec = VideoProcessor.ResolveEncoderName(settings.CodecName);
        if (string.Equals(Path.GetExtension(outputPath), ".webm", StringComparison.OrdinalIgnoreCase) &&
            !requestedCodec.Contains("av1", StringComparison.OrdinalIgnoreCase) &&
            !requestedCodec.Contains("vpx", StringComparison.OrdinalIgnoreCase))
        {
            requestedCodec = "libsvtav1";
        }

        // Upgrade to HEVC equivalent if selected, since H.264 10-bit is not supported on hardware encoders
        if (string.Equals(requestedCodec, "h264_nvenc", StringComparison.OrdinalIgnoreCase))
            requestedCodec = "hevc_nvenc";
        else if (string.Equals(requestedCodec, "h264_qsv", StringComparison.OrdinalIgnoreCase))
            requestedCodec = "hevc_qsv";
        else if (string.Equals(requestedCodec, "h264_amf", StringComparison.OrdinalIgnoreCase))
            requestedCodec = "hevc_amf";
        else if (string.Equals(requestedCodec, "libx264", StringComparison.OrdinalIgnoreCase))
            requestedCodec = "libx265";

        AVFormatContext* fmtCtx = null;
        int ret = ffmpeg.avformat_alloc_output_context2(&fmtCtx, null, null, outputPath);
        if (ret < 0 || fmtCtx == null)
            throw new InvalidOperationException($"10-bit çıkış konteyneri oluşturulamadı: {FormatAvError(ret)}");
        _outFmtCtx = fmtCtx;

        try
        {
            _videoCodecCtx = OpenBest10BitCodec(
                requestedCodec, width, height, _fps, settings,
                out AVCodec* codec, out AVPixelFormat pixFmt, out string activeName);
            _targetPixFmt = pixFmt;
            ActiveCodecName = activeName;

            _outVideoStream = ffmpeg.avformat_new_stream(_outFmtCtx, codec);
            if (_outVideoStream == null)
                throw new InvalidOperationException("10-bit video akışı oluşturulamadı.");

            _outVideoStream->id = (int)_outFmtCtx->nb_streams - 1;
            _outVideoStream->time_base = _videoCodecCtx->time_base;
            _outVideoStream->avg_frame_rate = _videoCodecCtx->framerate;
            CheckAv(ffmpeg.avcodec_parameters_from_context(_outVideoStream->codecpar, _videoCodecCtx), "avcodec_parameters_from_context");

            // Optional: lossless stream-copy audio from source video
            if (!string.IsNullOrEmpty(sourceAudioVideoPath) && File.Exists(sourceAudioVideoPath))
                TryAttachSourceAudio(sourceAudioVideoPath, Path.GetExtension(outputPath).ToLowerInvariant());

            if ((_outFmtCtx->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0)
                CheckAv(ffmpeg.avio_open(&_outFmtCtx->pb, outputPath, ffmpeg.AVIO_FLAG_WRITE), "avio_open");

            CheckAv(ffmpeg.avformat_write_header(_outFmtCtx, null), "avformat_write_header");
            _headerWritten = true;

            _yuvFrame = ffmpeg.av_frame_alloc();
            if (_yuvFrame == null)
                throw new OutOfMemoryException("AVFrame ayrılamadı.");

            _yuvFrame->format = (int)_targetPixFmt;
            _yuvFrame->width = _width;
            _yuvFrame->height = _height;
            CheckAv(ffmpeg.av_frame_get_buffer(_yuvFrame, 32), "av_frame_get_buffer");

            _swsCtx = ffmpeg.sws_getContext(
                _width, _height, AVPixelFormat.AV_PIX_FMT_RGBA,
                _width, _height, _targetPixFmt,
                ffmpeg.SWS_BILINEAR | ffmpeg.SWS_ACCURATE_RND,
                null, null, null);
            if (_swsCtx == null)
                throw new InvalidOperationException($"SwsContext oluşturulamadı (RGBA -> {_targetPixFmt}).");

            _pkt = ffmpeg.av_packet_alloc();
            if (_pkt == null)
                throw new OutOfMemoryException("AVPacket ayrılamadı.");

            AppLogger.Info("10-bit Video Encoder hazır: {0} ({1}, {2}x{3} @ {4}fps)",
                ActiveCodecName, _targetPixFmt, _width, _height, _fps);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void WriteFrameRgba32(byte[] rgbaBuffer)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) return;

        CheckAv(ffmpeg.av_frame_make_writable(_yuvFrame), "av_frame_make_writable");

        fixed (byte* srcPtr = rgbaBuffer)
        {
            byte*[] srcData = { srcPtr, null, null, null };
            int[] srcLinesize = { _width * 4, 0, 0, 0 };

            ffmpeg.sws_scale(
                _swsCtx,
                srcData,
                srcLinesize,
                0,
                _height,
                _yuvFrame->data,
                _yuvFrame->linesize);
        }

        _yuvFrame->pts = _framePts++;
        EncodeAndWriteFrame(_yuvFrame);
        PumpAudioUpTo(_framePts / (double)_fps);
    }

    /// <summary>
    /// Converts and writes a true 16-bit/channel RGBA64LE (ushort[]) buffer directly
    /// to 10-bit P010LE / YUV420P10LE output without downsampling to 8-bit.
    /// </summary>
    public void WriteFrameRgba64(ushort[] rgba64Buffer)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) return;

        if (_swsCtx64 == null)
        {
            _swsCtx64 = ffmpeg.sws_getContext(
                _width, _height, AVPixelFormat.AV_PIX_FMT_RGBA64LE,
                _width, _height, _targetPixFmt,
                ffmpeg.SWS_BILINEAR | ffmpeg.SWS_ACCURATE_RND,
                null, null, null);
            if (_swsCtx64 == null)
                throw new InvalidOperationException($"16-bit SwsContext oluşturulamadı (RGBA64LE -> {_targetPixFmt}).");
        }

        CheckAv(ffmpeg.av_frame_make_writable(_yuvFrame), "av_frame_make_writable");

        fixed (ushort* srcPtr = rgba64Buffer)
        {
            byte*[] srcData = { (byte*)srcPtr, null, null, null };
            int[] srcLinesize = { _width * 8, 0, 0, 0 };

            ffmpeg.sws_scale(
                _swsCtx64,
                srcData,
                srcLinesize,
                0,
                _height,
                _yuvFrame->data,
                _yuvFrame->linesize);
        }

        _yuvFrame->pts = _framePts++;
        EncodeAndWriteFrame(_yuvFrame);
        PumpAudioUpTo(_framePts / (double)_fps);
    }

    public void PumpRemainingAudio()
    {
        if (_disposed || _finished) return;
        PumpAudioUpTo(double.MaxValue);
    }

    public void Finish()
    {
        if (_disposed || _finished) return;
        _finished = true;

        if (_videoCodecCtx != null && _headerWritten)
        {
            EncodeAndWriteFrame(null);
            ffmpeg.av_write_trailer(_outFmtCtx);
        }
    }

    private void EncodeAndWriteFrame(AVFrame* frame)
    {
        int ret = ffmpeg.avcodec_send_frame(_videoCodecCtx, frame);
        if (ret < 0)
            throw new InvalidOperationException($"10-bit frame encode gönderimi başarısız: {FormatAvError(ret)}");

        while (true)
        {
            ret = ffmpeg.avcodec_receive_packet(_videoCodecCtx, _pkt);
            if (ret == ffmpeg.AVERROR(ffmpeg.EAGAIN) || ret == ffmpeg.AVERROR_EOF)
                break;
            if (ret < 0)
                throw new InvalidOperationException($"10-bit paket alımı başarısız: {FormatAvError(ret)}");

            ffmpeg.av_packet_rescale_ts(_pkt, _videoCodecCtx->time_base, _outVideoStream->time_base);
            _pkt->stream_index = _outVideoStream->index;

            int writeRet = ffmpeg.av_interleaved_write_frame(_outFmtCtx, _pkt);
            ffmpeg.av_packet_unref(_pkt);
            if (writeRet < 0)
                throw new InvalidOperationException($"10-bit frame yazımı başarısız: {FormatAvError(writeRet)}");
        }
    }

    private void TryAttachSourceAudio(string sourcePath, string outExtension)
    {
        AVFormatContext* inCtx = null;
        try
        {
            if (ffmpeg.avformat_open_input(&inCtx, sourcePath, null, null) < 0 || inCtx == null)
                return;

            if (ffmpeg.avformat_find_stream_info(inCtx, null) < 0)
            {
                ffmpeg.avformat_close_input(&inCtx);
                return;
            }

            int audioIdx = -1;
            for (int i = 0; i < inCtx->nb_streams; i++)
            {
                if (inCtx->streams[i]->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_AUDIO)
                {
                    audioIdx = i;
                    break;
                }
            }

            if (audioIdx < 0)
            {
                ffmpeg.avformat_close_input(&inCtx);
                return;
            }

            AVStream* inStream = inCtx->streams[audioIdx];
            if (outExtension == ".webm" &&
                inStream->codecpar->codec_id != AVCodecID.AV_CODEC_ID_OPUS &&
                inStream->codecpar->codec_id != AVCodecID.AV_CODEC_ID_VORBIS)
            {
                ffmpeg.avformat_close_input(&inCtx);
                return;
            }
            AVStream* outStream = ffmpeg.avformat_new_stream(_outFmtCtx, null);
            if (outStream == null)
            {
                ffmpeg.avformat_close_input(&inCtx);
                return;
            }

            if (ffmpeg.avcodec_parameters_copy(outStream->codecpar, inStream->codecpar) < 0)
            {
                ffmpeg.avformat_close_input(&inCtx);
                return;
            }

            outStream->codecpar->codec_tag = 0;
            outStream->time_base = inStream->time_base;

            _inAudioFmtCtx = inCtx;
            _inAudioStreamIndex = audioIdx;
            _outAudioStream = outStream;
            _audioPkt = ffmpeg.av_packet_alloc();
            _audioEof = false;
            AppLogger.Info("10-bit çıktıya kaynak ses akışı kayıpsız (stream-copy) bağlandı.");
        }
        catch (Exception ex)
        {
            AppLogger.Debug("10-bit ses akışı bağlanamadı (sessiz devam): {0}", ex.Message);
            if (inCtx != null)
                ffmpeg.avformat_close_input(&inCtx);
            _inAudioFmtCtx = null;
            _outAudioStream = null;
            _audioEof = true;
        }
    }

    private void PumpAudioUpTo(double targetSec)
    {
        if (_audioEof || _inAudioFmtCtx == null || _outAudioStream == null || _audioPkt == null)
            return;

        AVStream* inStream = _inAudioFmtCtx->streams[_inAudioStreamIndex];
        double tb = ffmpeg.av_q2d(inStream->time_base);

        while (!_audioEof && _audioWrittenSec <= targetSec)
        {
            int ret = ffmpeg.av_read_frame(_inAudioFmtCtx, _audioPkt);
            if (ret < 0)
            {
                _audioEof = true;
                break;
            }

            if (_audioPkt->stream_index != _inAudioStreamIndex)
            {
                ffmpeg.av_packet_unref(_audioPkt);
                continue;
            }

            if (_audioPkt->pts != ffmpeg.AV_NOPTS_VALUE)
                _audioWrittenSec = _audioPkt->pts * tb;
            else if (_audioPkt->dts != ffmpeg.AV_NOPTS_VALUE)
                _audioWrittenSec = _audioPkt->dts * tb;

            ffmpeg.av_packet_rescale_ts(_audioPkt, inStream->time_base, _outAudioStream->time_base);
            _audioPkt->stream_index = _outAudioStream->index;
            _audioPkt->pos = -1;

            int wRet = ffmpeg.av_interleaved_write_frame(_outFmtCtx, _audioPkt);
            ffmpeg.av_packet_unref(_audioPkt);
            if (wRet < 0)
            {
                _audioEof = true;
                break;
            }
        }
    }

    private AVCodecContext* OpenBest10BitCodec(
        string requestedCodec,
        int width,
        int height,
        int fps,
        VideoProcessor.EncoderSettings settings,
        out AVCodec* selectedCodec,
        out AVPixelFormat selectedPixFmt,
        out string selectedName)
    {
        var candidates = new List<string> { requestedCodec };
        if (!string.Equals(requestedCodec, "libx265", StringComparison.OrdinalIgnoreCase))
            candidates.Add("libx265");
        if (!string.Equals(requestedCodec, "libsvtav1", StringComparison.OrdinalIgnoreCase))
            candidates.Add("libsvtav1");

        Exception? lastError = null;
        foreach (string name in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            AVCodec* codec = ffmpeg.avcodec_find_encoder_by_name(name);
            if (codec == null) continue;

            if (!TryPick10BitPixFmt(codec, name, out AVPixelFormat pixFmt))
                continue;

            bool isNvenc = name.Contains("_nvenc", StringComparison.OrdinalIgnoreCase);
            bool isQsv = name.Contains("_qsv", StringComparison.OrdinalIgnoreCase);
            bool isAmf = name.Contains("_amf", StringComparison.OrdinalIgnoreCase);
            bool isHw = isNvenc || isQsv || isAmf;

            // 1) Try with selected parameters; 2) If HW fails, retry with safe HW defaults
            for (int attempt = 0; attempt < (isHw ? 2 : 1); attempt++)
            {
                AVCodecContext* ctx = ffmpeg.avcodec_alloc_context3(codec);
                if (ctx == null) continue;

                ctx->codec_id = codec->id;
                ctx->width = width;
                ctx->height = height;
                ctx->time_base = new AVRational { num = 1, den = fps };
                ctx->framerate = new AVRational { num = fps, den = 1 };
                ctx->gop_size = Math.Max(1, settings.GopSize);
                ctx->pix_fmt = pixFmt;

                if (!isAmf && attempt == 0 && settings.MaxBFrames.HasValue)
                    ctx->max_b_frames = Math.Max(0, settings.MaxBFrames.Value);

                if (settings.Bitrate > 0)
                    ctx->bit_rate = settings.Bitrate;
                else if (isHw)
                    ctx->bit_rate = 16_000_000;

                if ((_outFmtCtx->oformat->flags & ffmpeg.AVFMT_GLOBALHEADER) != 0)
                    ctx->flags |= ffmpeg.AV_CODEC_FLAG_GLOBAL_HEADER;

                AVDictionary* opts = null;
                try
                {
                    if (isNvenc)
                    {
                        ffmpeg.av_dict_set(&opts, "preset", attempt == 0 ? MapNvencPreset(settings.Preset) : "p4", 0);
                        ffmpeg.av_dict_set(&opts, "rc", "vbr", 0);
                        ffmpeg.av_dict_set(&opts, "cq", Math.Clamp(settings.Crf, 1, 51).ToString(), 0);
                        if (name.Contains("hevc", StringComparison.OrdinalIgnoreCase))
                            ffmpeg.av_dict_set(&opts, "profile", "main10", 0);
                    }
                    else if (isQsv)
                    {
                        ffmpeg.av_dict_set(&opts, "global_quality", Math.Clamp(settings.Crf, 1, 51).ToString(), 0);
                        ffmpeg.av_dict_set(&opts, "preset", "medium", 0);
                    }
                    else if (!isHw)
                    {
                        ffmpeg.av_dict_set(&opts, "crf", Math.Clamp(settings.Crf, 0, 51).ToString(), 0);
                        ffmpeg.av_dict_set(&opts, "preset", MapSwPreset(settings.Preset), 0);
                        if (name.Contains("x265", StringComparison.OrdinalIgnoreCase))
                            ffmpeg.av_dict_set(&opts, "profile", "main10", 0);
                    }

                    int openRet = ffmpeg.avcodec_open2(ctx, codec, &opts);
                    if (openRet >= 0)
                    {
                        selectedCodec = codec;
                        selectedPixFmt = pixFmt;
                        selectedName = name;
                        return ctx;
                    }

                    lastError = new InvalidOperationException($"{name} ({pixFmt}) açılamadı: {FormatAvError(openRet)}");
                    AppLogger.Warn("10-bit encoder denemesi başarısız: {0}", lastError.Message);
                    ffmpeg.avcodec_free_context(&ctx);
                }
                finally
                {
                    if (opts != null)
                        ffmpeg.av_dict_free(&opts);
                }
            }
        }

        throw lastError ?? new InvalidOperationException("Uygun 10-bit video encoder bulunamadı.");
    }

    private static bool TryPick10BitPixFmt(AVCodec* codec, string codecName, out AVPixelFormat chosen)
    {
        chosen = AVPixelFormat.AV_PIX_FMT_NONE;
#pragma warning disable CS0618 // AVCodec.pix_fmts remains supported across FFmpeg 7.x/8.x runtimes
        AVPixelFormat* pixFmts = codec->pix_fmts;
#pragma warning restore CS0618
        if (pixFmts == null) return false;

        bool isHw = codecName.Contains("_nvenc", StringComparison.OrdinalIgnoreCase)
            || codecName.Contains("_qsv", StringComparison.OrdinalIgnoreCase)
            || codecName.Contains("_amf", StringComparison.OrdinalIgnoreCase);

        bool hasP010 = false;
        bool hasYuv420p10 = false;
        for (int i = 0; pixFmts[i] != AVPixelFormat.AV_PIX_FMT_NONE; i++)
        {
            var f = pixFmts[i];
            if (f == AVPixelFormat.AV_PIX_FMT_P010LE) hasP010 = true;
            else if (f == AVPixelFormat.AV_PIX_FMT_YUV420P10LE) hasYuv420p10 = true;
        }

        if (isHw)
        {
            if (hasP010) { chosen = AVPixelFormat.AV_PIX_FMT_P010LE; return true; }
            if (hasYuv420p10) { chosen = AVPixelFormat.AV_PIX_FMT_YUV420P10LE; return true; }
        }
        else
        {
            if (hasYuv420p10) { chosen = AVPixelFormat.AV_PIX_FMT_YUV420P10LE; return true; }
            if (hasP010) { chosen = AVPixelFormat.AV_PIX_FMT_P010LE; return true; }
        }

        return false;
    }

    private static string MapNvencPreset(FFMediaToolkit.Encoding.EncoderPreset preset) => preset switch
    {
        FFMediaToolkit.Encoding.EncoderPreset.UltraFast or FFMediaToolkit.Encoding.EncoderPreset.SuperFast => "p1",
        FFMediaToolkit.Encoding.EncoderPreset.VeryFast or FFMediaToolkit.Encoding.EncoderPreset.Faster => "p2",
        FFMediaToolkit.Encoding.EncoderPreset.Fast => "p3",
        FFMediaToolkit.Encoding.EncoderPreset.Medium => "p4",
        FFMediaToolkit.Encoding.EncoderPreset.Slow => "p5",
        FFMediaToolkit.Encoding.EncoderPreset.Slower => "p6",
        FFMediaToolkit.Encoding.EncoderPreset.VerySlow => "p7",
        _ => "p4"
    };

    private static string MapSwPreset(FFMediaToolkit.Encoding.EncoderPreset preset) => preset switch
    {
        FFMediaToolkit.Encoding.EncoderPreset.UltraFast => "ultrafast",
        FFMediaToolkit.Encoding.EncoderPreset.SuperFast => "superfast",
        FFMediaToolkit.Encoding.EncoderPreset.VeryFast => "veryfast",
        FFMediaToolkit.Encoding.EncoderPreset.Faster => "faster",
        FFMediaToolkit.Encoding.EncoderPreset.Fast => "fast",
        FFMediaToolkit.Encoding.EncoderPreset.Medium => "medium",
        FFMediaToolkit.Encoding.EncoderPreset.Slow => "slow",
        FFMediaToolkit.Encoding.EncoderPreset.Slower => "slower",
        FFMediaToolkit.Encoding.EncoderPreset.VerySlow => "veryslow",
        _ => "medium"
    };

    private static void CheckAv(int ret, string operation)
    {
        if (ret < 0)
            throw new InvalidOperationException($"{operation} başarısız: {FormatAvError(ret)}");
    }

    private static string FormatAvError(int error)
    {
        byte* buf = stackalloc byte[256];
        ffmpeg.av_strerror(error, buf, 256);
        return Marshal.PtrToStringUTF8((IntPtr)buf) ?? $"AVError {error}";
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        if (_audioPkt != null)
        {
            fixed (AVPacket** p = &_audioPkt)
                ffmpeg.av_packet_free(p);
        }
        if (_inAudioFmtCtx != null)
        {
            fixed (AVFormatContext** c = &_inAudioFmtCtx)
                ffmpeg.avformat_close_input(c);
        }
        if (_pkt != null)
        {
            fixed (AVPacket** p = &_pkt)
                ffmpeg.av_packet_free(p);
        }
        if (_yuvFrame != null)
        {
            fixed (AVFrame** f = &_yuvFrame)
                ffmpeg.av_frame_free(f);
        }
        if (_swsCtx64 != null)
        {
            ffmpeg.sws_freeContext(_swsCtx64);
            _swsCtx64 = null;
        }
        if (_swsCtx != null)
        {
            ffmpeg.sws_freeContext(_swsCtx);
            _swsCtx = null;
        }
        if (_videoCodecCtx != null)
        {
            fixed (AVCodecContext** c = &_videoCodecCtx)
                ffmpeg.avcodec_free_context(c);
        }
        if (_outFmtCtx != null)
        {
            if ((_outFmtCtx->oformat->flags & ffmpeg.AVFMT_NOFILE) == 0 && _outFmtCtx->pb != null)
                ffmpeg.avio_closep(&_outFmtCtx->pb);
            ffmpeg.avformat_free_context(_outFmtCtx);
            _outFmtCtx = null;
        }
    }
}
