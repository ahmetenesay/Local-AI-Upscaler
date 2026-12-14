using System.Drawing;
using System.Drawing.Imaging;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.Formats;
using SixLabors.ImageSharp.PixelFormats;

namespace LocalAIUpscaler;

/// <summary>
/// ImageSharp-based image loading and saving service.
/// Supports WebP, PNG, JPG, BMP, GIF, and TIFF formats.
/// </summary>
public static class ImageProcessor
{
    private static readonly Dictionary<string, ImageFormatInfo> SupportedFormats = new()
    {
        { ".webp", new ImageFormatInfo("WebP Görüntüsü (*.webp)", "*.webp", "webp") },
        { ".png", new ImageFormatInfo("PNG Görüntüsü (*.png)", "*.png", "png") },
        { ".jpg", new ImageFormatInfo("JPEG Görüntüsü (*.jpg;*.jpeg)", "*.jpg;*.jpeg", "jpg") },
        { ".jpeg", new ImageFormatInfo("JPEG Görüntüsü (*.jpg;*.jpeg)", "*.jpg;*.jpeg", "jpg") },
        { ".bmp", new ImageFormatInfo("BMP Görüntüsü (*.bmp)", "*.bmp", "bmp") },
        { ".gif", new ImageFormatInfo("GIF Görüntüsü (*.gif)", "*.gif", "gif") },
        { ".tiff", new ImageFormatInfo("TIFF Görüntüsü (*.tiff;*.tif)", "*.tiff;*.tif", "tiff") },
        { ".tif", new ImageFormatInfo("TIFF Görüntüsü (*.tiff;*.tif)", "*.tiff;*.tif", "tiff") },
        { ".tga", new ImageFormatInfo("TGA Doku Dosyası (*.tga)", "*.tga", "tga") },
    };

    private record ImageFormatInfo(string Filter, string ExtensionFilter, string SaveFormat);

    public static string GetOpenFileDialogFilter()
    {
        var filters = new List<string> { "Tüm Desteklenen Formatlar|*.webp;*.png;*.jpg;*.jpeg;*.bmp;*.gif;*.tiff;*.tif;*.tga" };
        foreach (var info in SupportedFormats.Values.DistinctBy(i => i.Filter))
        {
            filters.Add($"{info.Filter}|{info.ExtensionFilter}");
        }
        return string.Join("|", filters);
    }

    public static string GetSaveFileDialogFilter()
    {
        var filters = new List<string>
        {
            "PNG Görüntüsü (*.png)|*.png",
            "JPEG Görüntüsü (*.jpg)|*.jpg",
            "WebP Görüntüsü (*.webp)|*.webp",
            "BMP Görüntüsü (*.bmp)|*.bmp"
        };
        return string.Join("|", filters);
    }

    public static Bitmap LoadToBitmap(string filePath)
    {
        using var image = SixLabors.ImageSharp.Image.Load<Rgba32>(filePath);
        return ToBitmap(image);
    }

    public static SixLabors.ImageSharp.Image<Rgba32> FromBitmap(Bitmap bitmap)
    {
        int w = bitmap.Width;
        int h = bitmap.Height;
        var image = new SixLabors.ImageSharp.Image<Rgba32>(w, h);

        using var argb = bitmap.PixelFormat == PixelFormat.Format32bppArgb
            ? null
            : bitmap.Clone(new System.Drawing.Rectangle(0, 0, w, h), PixelFormat.Format32bppArgb);

        Bitmap src = argb ?? bitmap;
        BitmapData data = src.LockBits(new System.Drawing.Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        try
        {
            unsafe
            {
                byte* ptr = (byte*)data.Scan0;
                int stride = data.Stride;
                int rowBytes = w * 4;
                image.ProcessPixelRows(accessor =>
                {
                    for (int y = 0; y < h; y++)
                    {
                        byte* srcRow = ptr + y * stride;
                        Span<Rgba32> dstRow = accessor.GetRowSpan(y);
                        fixed (Rgba32* dstPtr = dstRow)
                        {
                            SimdPixelKernels.SwapRedBlue32(srcRow, (byte*)dstPtr, w);
                        }
                    }
                });
            }
        }
        finally
        {
            src.UnlockBits(data);
        }

        return image;
    }

    public static Bitmap ToBitmap(SixLabors.ImageSharp.Image image)
    {
        if (image is SixLabors.ImageSharp.Image<Rgba32> existing)
            return ToBitmap(existing);
        using var cloned = image.CloneAs<Rgba32>();
        return ToBitmap(cloned);
    }

    public static Bitmap ToBitmap(SixLabors.ImageSharp.Image<Rgba32> image)
    {
        int w = image.Width;
        int h = image.Height;
        var bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        BitmapData data = bmp.LockBits(new System.Drawing.Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        try
        {
            unsafe
            {
                byte* ptr = (byte*)data.Scan0;
                int stride = data.Stride;
                image.ProcessPixelRows(accessor =>
                {
                    for (int y = 0; y < h; y++)
                    {
                        Span<Rgba32> srcRow = accessor.GetRowSpan(y);
                        byte* dstRow = ptr + y * stride;
                        fixed (Rgba32* srcPtr = srcRow)
                        {
                            SimdPixelKernels.SwapRedBlue32((byte*)srcPtr, dstRow, w);
                        }
                    }
                });
            }
        }
        finally
        {
            bmp.UnlockBits(data);
        }

        return bmp;
    }

    /// <summary>
    /// Selects the extension according to advanced image compression settings (Lossless PNG/WebP, Lossy WebP/JPG, Quality 1-100)
    /// and saves the image to disk; returns the resulting full file path.
    /// </summary>
    /// <summary>Lossless PNG compression mode (configured in Advanced Options).</summary>
    public static PngCompressionMode PngMode { get; set; } = PngCompressionMode.Balanced;

    /// <summary>Output image format preference: "auto", "png", "webp", "jpg", "tiff", "tga".</summary>
    public static string PreferredOutputFormat { get; set; } = "auto";

    public static string ResolveOutputExtension(bool hasAlpha, bool losslessCompression, bool lossyCompression)
    {
        string pref = (PreferredOutputFormat ?? "auto").Trim().ToLowerInvariant();
        if (pref is "tiff" or "tga" or "webp" or "jpg" or "png")
            return "." + pref;
        if (lossyCompression && !losslessCompression)
            return hasAlpha ? ".webp" : ".jpg";
        if (lossyCompression && losslessCompression)
            return ".webp";
        return ".png";
    }

    private static void TryCopyImageMetadata(string? sourceImagePath, SixLabors.ImageSharp.Image dstImage)
    {
        if (string.IsNullOrEmpty(sourceImagePath) || !AdvancedOptionsForm.PreserveMetadata || !File.Exists(sourceImagePath))
            return;
        try
        {
            var info = SixLabors.ImageSharp.Image.Identify(sourceImagePath);
            if (info?.Metadata.ExifProfile != null)
                dstImage.Metadata.ExifProfile = info.Metadata.ExifProfile.DeepClone();
            if (info?.Metadata.IccProfile != null)
                dstImage.Metadata.IccProfile = info.Metadata.IccProfile.DeepClone();
        }
        catch { }
    }

    public static string SaveWithOptions(
        Bitmap bitmap,
        string outputPathWithoutExtension,
        bool losslessCompression,
        bool lossyCompression,
        int quality = 90,
        string? sourceImagePath = null)
    {
        int q = Math.Clamp(quality, 1, 100);
        bool hasAlpha = System.Drawing.Image.IsAlphaPixelFormat(bitmap.PixelFormat);
        string pref = (PreferredOutputFormat ?? "auto").Trim().ToLowerInvariant();

        if (pref == "tiff")
        {
            string tiffPath = outputPathWithoutExtension + ".tiff";
            using var img = FromBitmap(bitmap);
            TryCopyImageMetadata(sourceImagePath, img);
            img.Save(tiffPath, new SixLabors.ImageSharp.Formats.Tiff.TiffEncoder());
            return tiffPath;
        }
        if (pref == "tga")
        {
            string tgaPath = outputPathWithoutExtension + ".tga";
            using var img = FromBitmap(bitmap);
            img.Save(tgaPath, new SixLabors.ImageSharp.Formats.Tga.TgaEncoder());
            return tgaPath;
        }
        if (pref == "webp")
        {
            string webpPath = outputPathWithoutExtension + ".webp";
            using var img = FromBitmap(bitmap);
            TryCopyImageMetadata(sourceImagePath, img);
            img.Save(webpPath, new SixLabors.ImageSharp.Formats.Webp.WebpEncoder
            {
                FileFormat = losslessCompression && !lossyCompression
                    ? SixLabors.ImageSharp.Formats.Webp.WebpFileFormatType.Lossless
                    : SixLabors.ImageSharp.Formats.Webp.WebpFileFormatType.Lossy,
                Quality = q
            });
            return webpPath;
        }
        if (pref == "jpg")
        {
            string jpgPath = outputPathWithoutExtension + ".jpg";
            using var img = FromBitmap(bitmap);
            TryCopyImageMetadata(sourceImagePath, img);
            img.Save(jpgPath, new SixLabors.ImageSharp.Formats.Jpeg.JpegEncoder { Quality = q });
            return jpgPath;
        }
        if (pref == "png")
        {
            string explicitPng = outputPathWithoutExtension + ".png";
            if (PngMode != PngCompressionMode.Fast && !hasAlpha)
            {
                ParallelPngWriter.Save(bitmap, explicitPng, PngMode);
                return explicitPng;
            }
            using var img = FromBitmap(bitmap);
            TryCopyImageMetadata(sourceImagePath, img);
            img.Save(explicitPng, new SixLabors.ImageSharp.Formats.Png.PngEncoder
            {
                CompressionLevel = SixLabors.ImageSharp.Formats.Png.PngCompressionLevel.Level3,
                FilterMethod = SixLabors.ImageSharp.Formats.Png.PngFilterMethod.Sub,
                ColorType = hasAlpha ? SixLabors.ImageSharp.Formats.Png.PngColorType.RgbWithAlpha : SixLabors.ImageSharp.Formats.Png.PngColorType.Rgb,
                BitDepth = SixLabors.ImageSharp.Formats.Png.PngBitDepth.Bit8
            });
            return explicitPng;
        }

        if (lossyCompression && !losslessCompression)
        {
            if (hasAlpha)
            {
                string webpPath = outputPathWithoutExtension + ".webp";
                using var img = FromBitmap(bitmap);
                TryCopyImageMetadata(sourceImagePath, img);
                img.Save(webpPath, new SixLabors.ImageSharp.Formats.Webp.WebpEncoder
                {
                    FileFormat = SixLabors.ImageSharp.Formats.Webp.WebpFileFormatType.Lossy,
                    Quality = q
                });
                return webpPath;
            }
            else
            {
                string jpgPath = outputPathWithoutExtension + ".jpg";
                using var img = FromBitmap(bitmap);
                TryCopyImageMetadata(sourceImagePath, img);
                img.Save(jpgPath, new SixLabors.ImageSharp.Formats.Jpeg.JpegEncoder { Quality = q });
                return jpgPath;
            }
        }

        if (lossyCompression && losslessCompression)
        {
            string webpPath = outputPathWithoutExtension + ".webp";
            using var img = FromBitmap(bitmap);
            TryCopyImageMetadata(sourceImagePath, img);
            img.Save(webpPath, new SixLabors.ImageSharp.Formats.Webp.WebpEncoder
            {
                FileFormat = SixLabors.ImageSharp.Formats.Webp.WebpFileFormatType.Lossless,
                Quality = q
            });
            return webpPath;
        }

        string pngPath = outputPathWithoutExtension + ".png";
        if (PngMode != PngCompressionMode.Fast && !hasAlpha)
        {
            ParallelPngWriter.Save(bitmap, pngPath, PngMode);
            return pngPath;
        }
        using (var img = FromBitmap(bitmap))
        {
            TryCopyImageMetadata(sourceImagePath, img);
            // Lossless PNG: BestCompression (zlib 9) takes minutes on a single thread for large (5K–16K) images.
            // Fast filter + medium zlib level: bit-identical output (lossless), ~10-20x faster.
            img.Save(pngPath, new SixLabors.ImageSharp.Formats.Png.PngEncoder
            {
                CompressionLevel = SixLabors.ImageSharp.Formats.Png.PngCompressionLevel.Level3,
                FilterMethod = SixLabors.ImageSharp.Formats.Png.PngFilterMethod.Sub,
                ColorType = hasAlpha ? SixLabors.ImageSharp.Formats.Png.PngColorType.RgbWithAlpha : SixLabors.ImageSharp.Formats.Png.PngColorType.Rgb,
                BitDepth = SixLabors.ImageSharp.Formats.Png.PngBitDepth.Bit8
            });
        }
        return pngPath;
    }

    public static void SaveBitmap(Bitmap bitmap, string filePath, int jpegQuality = 90, int webpQuality = 90)
    {
        var extension = Path.GetExtension(filePath).ToLowerInvariant();
        using var image = FromBitmap(bitmap);

        switch (extension)
        {
            case ".webp":
                image.Save(filePath, new SixLabors.ImageSharp.Formats.Webp.WebpEncoder
                {
                    Quality = webpQuality
                });
                break;
            case ".jpg":
            case ".jpeg":
                image.Save(filePath, new SixLabors.ImageSharp.Formats.Jpeg.JpegEncoder
                {
                    Quality = jpegQuality
                });
                break;
            default:
                image.Save(filePath);
                break;
        }
    }

    public static string GetFormatName(string filePath)
    {
        var extension = Path.GetExtension(filePath).ToLowerInvariant();
        return SupportedFormats.GetValueOrDefault(extension, new ImageFormatInfo("Diğer Format", "*", "png")).Filter;
    }
}
