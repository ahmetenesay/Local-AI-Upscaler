using System.Drawing;
using System.Drawing.Imaging;
using FFmpeg.AutoGen;

namespace LocalAIUpscaler;

/// <summary>
/// FFmpeg.AutoGen + D3D11VA hardware-accelerated (GPU Video Decode) 8-bit/10-bit video preview decoder.
/// Decodes HEVC 10-bit (P010LE), H.264, AV1, and VP9 videos directly on the GPU Video Decode engine.
/// </summary>
public sealed unsafe class FfmpegD3d11VideoDecoder : IDisposable
{
    private readonly object _lock = new();
    private AVFormatContext* _fmtCtx;
    private AVCodecContext* _codecCtx;
    private AVBufferRef* _hwDeviceCtx;
    private AVFrame* _frame;
    private AVFrame* _swFrame;
    private AVPacket* _pkt;
    private SwsContext* _swsCtx;
    private AVPixelFormat _swsSrcFmt = AVPixelFormat.AV_PIX_FMT_NONE;
    private int _videoStreamIndex = -1;
    private bool _disposed;

    public int Width { get; }
    public int Height { get; }
    public int PreviewWidth { get; }
    public int PreviewHeight { get; }
    public double FrameRate { get; }
    public TimeSpan Duration { get; }
    public bool IsHardwareAccelerated { get; }

    public FfmpegD3d11VideoDecoder(string filePath, int maxPreviewWidth = 1920, int maxPreviewHeight = 1080)
    {
        VideoProcessor.EnsureFFmpegLoaded();

        AVFormatContext* fmt = null;
        if (ffmpeg.avformat_open_input(&fmt, filePath, null, null) < 0 || fmt == null)
            throw new InvalidOperationException("Video dosyası D3D11VA çözücüsü ile açılamadı.");
        _fmtCtx = fmt;

        try
        {
            if (ffmpeg.avformat_find_stream_info(_fmtCtx, null) < 0)
                throw new InvalidOperationException("Video akış bilgisi okunamadı.");

            for (int i = 0; i < _fmtCtx->nb_streams; i++)
            {
                if (_fmtCtx->streams[i]->codecpar->codec_type == AVMediaType.AVMEDIA_TYPE_VIDEO)
                {
                    _videoStreamIndex = i;
                    break;
                }
            }

            if (_videoStreamIndex < 0)
                throw new InvalidOperationException("Dosyada video akışı bulunamadı.");

            AVStream* stream = _fmtCtx->streams[_videoStreamIndex];
            AVCodec* decoder = ffmpeg.avcodec_find_decoder(stream->codecpar->codec_id);
            if (decoder == null)
                throw new InvalidOperationException("Uygun video decoder bulunamadı.");

            _codecCtx = ffmpeg.avcodec_alloc_context3(decoder);
            if (_codecCtx == null)
                throw new OutOfMemoryException("AVCodecContext ayrılamadı.");

            if (ffmpeg.avcodec_parameters_to_context(_codecCtx, stream->codecpar) < 0)
                throw new InvalidOperationException("Codec parametreleri kopyalanamadı.");

            // Attach D3D11VA GPU Video Decode device (fall back seamlessly to CPU decoder if unsupported)
            AVBufferRef* hwRef = null;
            bool hwOk = ffmpeg.av_hwdevice_ctx_create(&hwRef, AVHWDeviceType.AV_HWDEVICE_TYPE_D3D11VA, null, null, 0) >= 0 && hwRef != null;
            if (hwOk)
            {
                _hwDeviceCtx = hwRef;
                _codecCtx->hw_device_ctx = ffmpeg.av_buffer_ref(_hwDeviceCtx);
            }

            _codecCtx->thread_count = Math.Clamp(Environment.ProcessorCount / 2, 1, 8);

            if (ffmpeg.avcodec_open2(_codecCtx, decoder, null) < 0)
            {
                // Try software fallback if opening with D3D11VA failed
                if (_hwDeviceCtx != null)
                {
                    fixed (AVCodecContext** c = &_codecCtx) ffmpeg.avcodec_free_context(c);
                    fixed (AVBufferRef** h = &_hwDeviceCtx) ffmpeg.av_buffer_unref(h);
                    hwOk = false;

                    _codecCtx = ffmpeg.avcodec_alloc_context3(decoder);
                    ffmpeg.avcodec_parameters_to_context(_codecCtx, stream->codecpar);
                    _codecCtx->thread_count = Math.Clamp(Environment.ProcessorCount / 2, 1, 8);
                    if (ffmpeg.avcodec_open2(_codecCtx, decoder, null) < 0)
                        throw new InvalidOperationException("Video decoder açılamadı.");
                }
                else
                {
                    throw new InvalidOperationException("Video decoder açılamadı.");
                }
            }

            IsHardwareAccelerated = hwOk;
            Width = _codecCtx->width;
            Height = _codecCtx->height;

            double scale = Math.Min(1.0, Math.Min((double)maxPreviewWidth / Math.Max(1, Width), (double)maxPreviewHeight / Math.Max(1, Height)));
            PreviewWidth = Math.Max(2, ((int)Math.Round(Width * scale)) & ~1);
            PreviewHeight = Math.Max(2, ((int)Math.Round(Height * scale)) & ~1);

            double avgFps = ffmpeg.av_q2d(stream->avg_frame_rate);
            if (double.IsNaN(avgFps) || double.IsInfinity(avgFps) || avgFps <= 0.1)
                avgFps = ffmpeg.av_q2d(stream->r_frame_rate);
            FrameRate = (avgFps > 0.1 && avgFps < 1000) ? avgFps : 30.0;

            if (_fmtCtx->duration != ffmpeg.AV_NOPTS_VALUE && _fmtCtx->duration > 0)
                Duration = TimeSpan.FromSeconds(_fmtCtx->duration / (double)ffmpeg.AV_TIME_BASE);
            else if (stream->duration != ffmpeg.AV_NOPTS_VALUE && stream->duration > 0)
                Duration = TimeSpan.FromSeconds(stream->duration * ffmpeg.av_q2d(stream->time_base));
            else
                Duration = TimeSpan.Zero;

            _frame = ffmpeg.av_frame_alloc();
            _swFrame = ffmpeg.av_frame_alloc();
            _pkt = ffmpeg.av_packet_alloc();

            AppLogger.Info("Video önizleme çözücüsü hazır: {0} ({1}x{2} -> {3}x{4} @ {5:F2}fps)",
                IsHardwareAccelerated ? "D3D11VA GPU Video Decode" : "FFmpeg CPU Decode",
                Width, Height, PreviewWidth, PreviewHeight, FrameRate);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public bool TryReadNextFrame(out Bitmap? bitmap)
    {
        bitmap = null;
        lock (_lock)
        {
            if (_disposed || _fmtCtx == null || _codecCtx == null) return false;

            while (true)
            {
                int recv = ffmpeg.avcodec_receive_frame(_codecCtx, _frame);
                if (recv == 0)
                {
                    bitmap = ConvertFrameToBitmap(_frame);
                    ffmpeg.av_frame_unref(_frame);
                    return bitmap != null;
                }

                if (recv != ffmpeg.AVERROR(ffmpeg.EAGAIN))
                    return false;

                bool sentPacket = false;
                while (ffmpeg.av_read_frame(_fmtCtx, _pkt) >= 0)
                {
                    if (_pkt->stream_index == _videoStreamIndex)
                    {
                        int sendRet = ffmpeg.avcodec_send_packet(_codecCtx, _pkt);
                        ffmpeg.av_packet_unref(_pkt);
                        if (sendRet >= 0)
                        {
                            sentPacket = true;
                            break;
                        }
                    }
                    else
                    {
                        ffmpeg.av_packet_unref(_pkt);
                    }
                }

                if (!sentPacket)
                {
                    ffmpeg.avcodec_send_packet(_codecCtx, null);
                    if (ffmpeg.avcodec_receive_frame(_codecCtx, _frame) == 0)
                    {
                        bitmap = ConvertFrameToBitmap(_frame);
                        ffmpeg.av_frame_unref(_frame);
                        return bitmap != null;
                    }
                    return false;
                }
            }
        }
    }

    public bool TrySeekTo(TimeSpan position, out Bitmap? bitmap)
    {
        bitmap = null;
        lock (_lock)
        {
            if (_disposed || _fmtCtx == null || _codecCtx == null) return false;

            AVStream* st = _fmtCtx->streams[_videoStreamIndex];
            double tb = ffmpeg.av_q2d(st->time_base);
            long targetTs = tb > 0 ? (long)(Math.Max(0, position.TotalSeconds) / tb) : 0;

            ffmpeg.av_seek_frame(_fmtCtx, _videoStreamIndex, targetTs, ffmpeg.AVSEEK_FLAG_BACKWARD);
            ffmpeg.avcodec_flush_buffers(_codecCtx);
        }

        return TryReadNextFrame(out bitmap);
    }

    private Bitmap? ConvertFrameToBitmap(AVFrame* srcFrame)
    {
        AVFrame* readable = srcFrame;
        if (srcFrame->format == (int)AVPixelFormat.AV_PIX_FMT_D3D11)
        {
            ffmpeg.av_frame_unref(_swFrame);
            if (ffmpeg.av_hwframe_transfer_data(_swFrame, srcFrame, 0) < 0)
                return null;
            readable = _swFrame;
        }

        var srcFmt = (AVPixelFormat)readable->format;
        if (srcFmt == AVPixelFormat.AV_PIX_FMT_NONE || readable->width <= 0 || readable->height <= 0)
            return null;

        if (_swsCtx == null || _swsSrcFmt != srcFmt)
        {
            if (_swsCtx != null) ffmpeg.sws_freeContext(_swsCtx);
            _swsCtx = ffmpeg.sws_getContext(
                readable->width, readable->height, srcFmt,
                PreviewWidth, PreviewHeight, AVPixelFormat.AV_PIX_FMT_BGRA,
                ffmpeg.SWS_BILINEAR, null, null, null);
            _swsSrcFmt = srcFmt;
            if (_swsCtx == null) return null;
        }

        var bmp = new Bitmap(PreviewWidth, PreviewHeight, PixelFormat.Format32bppArgb);
        var bmpData = bmp.LockBits(new Rectangle(0, 0, PreviewWidth, PreviewHeight), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        try
        {
            byte*[] dstData = { (byte*)bmpData.Scan0, null, null, null };
            int[] dstLinesize = { bmpData.Stride, 0, 0, 0 };
            ffmpeg.sws_scale(_swsCtx, readable->data, readable->linesize, 0, readable->height, dstData, dstLinesize);
        }
        finally
        {
            bmp.UnlockBits(bmpData);
        }
        return bmp;
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;

            if (_swsCtx != null) { ffmpeg.sws_freeContext(_swsCtx); _swsCtx = null; }
            if (_pkt != null) { fixed (AVPacket** p = &_pkt) ffmpeg.av_packet_free(p); }
            if (_swFrame != null) { fixed (AVFrame** f = &_swFrame) ffmpeg.av_frame_free(f); }
            if (_frame != null) { fixed (AVFrame** f = &_frame) ffmpeg.av_frame_free(f); }
            if (_codecCtx != null) { fixed (AVCodecContext** c = &_codecCtx) ffmpeg.avcodec_free_context(c); }
            if (_hwDeviceCtx != null) { fixed (AVBufferRef** h = &_hwDeviceCtx) ffmpeg.av_buffer_unref(h); }
            if (_fmtCtx != null) { fixed (AVFormatContext** f = &_fmtCtx) ffmpeg.avformat_close_input(f); }
        }
    }
}
