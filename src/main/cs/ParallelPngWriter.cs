using System.Drawing;
using System.Drawing.Imaging;
using System.IO.Compression;

namespace LocalAIUpscaler;

/// <summary>PNG lossless compression mode.</summary>
public enum PngCompressionMode
{
    /// <summary>ImageSharp, zlib 3 (single-core, fastest).</summary>
    Fast = 0,
    /// <summary>Multi-core strip deflate, zlib optimal.</summary>
    Balanced = 1,
    /// <summary>Multi-core strip deflate, maximum compression (SmallestSize).</summary>
    Maximum = 2
}

/// <summary>
/// pigz-style multi-core PNG writer: image is split into horizontal strips, each strip is compressed on a separate core
/// with Sub filter + deflate (sync-flush) and concatenated as a single valid zlib stream.
/// Output is a standard 8-bit RGB PNG (bit-identical lossless).
/// </summary>
public static class ParallelPngWriter
{
    private static readonly byte[] PngSignature = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
    private static readonly uint[] CrcTable = BuildCrcTable();

    public static unsafe void Save(Bitmap bitmap, string path, PngCompressionMode mode)
    {
        int w = bitmap.Width;
        int h = bitmap.Height;
        var level = mode == PngCompressionMode.Maximum ? CompressionLevel.SmallestSize : CompressionLevel.Optimal;

        var data = bitmap.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        try
        {
            byte* scan0 = (byte*)data.Scan0;
            int stride = data.Stride;
            int rowBytes = w * 3;

            int workers = Math.Max(1, CpuTopologyScheduler.EngineParallelOptions.MaxDegreeOfParallelism);
            int stripRows = Math.Clamp(h / (workers * 2), 16, 512);
            int stripCount = (h + stripRows - 1) / stripRows;

            var compressed = new byte[stripCount][];
            var adlerA = new uint[stripCount];
            var adlerB = new uint[stripCount];
            var lengths = new int[stripCount];
            IntPtr basePtr = (IntPtr)scan0;

            Parallel.For(0, stripCount, CpuTopologyScheduler.EngineParallelOptions, s =>
            {
                byte* src = (byte*)basePtr;
                int y0 = s * stripRows;
                int rows = Math.Min(stripRows, h - y0);
                int filteredLen = rows * (rowBytes + 1);
                var filtered = new byte[filteredLen];

                for (int r = 0; r < rows; r++)
                {
                    byte* row = src + (long)(y0 + r) * stride;
                    int o = r * (rowBytes + 1);
                    filtered[o] = 1; // Sub filter
                    // Convert to RGB order (Bitmap is BGR) and apply Sub
                    for (int x = 0; x < rowBytes; x += 3)
                    {
                        byte cr = row[x + 2], cg = row[x + 1], cb = row[x];
                        if (x == 0)
                        {
                            filtered[o + 1] = cr; filtered[o + 2] = cg; filtered[o + 3] = cb;
                        }
                        else
                        {
                            filtered[o + 1 + x] = (byte)(cr - row[x - 1]);
                            filtered[o + 2 + x] = (byte)(cg - row[x - 2]);
                            filtered[o + 3 + x] = (byte)(cb - row[x - 3]);
                        }
                    }
                }

                ComputeAdler(filtered, out adlerA[s], out adlerB[s]);
                lengths[s] = filteredLen;

                using var ms = new MemoryStream(filteredLen / 2 + 64);
                var ds = new DeflateStream(ms, level, leaveOpen: true);
                ds.Write(filtered, 0, filtered.Length);
                ds.Flush(); // sync-flush: byte-aligned, stream stays open
                compressed[s] = ms.ToArray();
                // ds is intentionally not Disposed (so no final block is emitted)
                GC.SuppressFinalize(ds);
            });

            // Combined adler32
            uint a = 1, b = 0;
            long totalLen = 0;
            for (int s = 0; s < stripCount; s++)
            {
                (a, b) = AdlerCombine(a, b, adlerA[s], adlerB[s], lengths[s]);
                totalLen += lengths[s];
            }

            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
            fs.Write(PngSignature);

            Span<byte> ihdr = stackalloc byte[13];
            WriteBe(ihdr, 0, (uint)w);
            WriteBe(ihdr, 4, (uint)h);
            ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
            WriteChunk(fs, "IHDR", ihdr.ToArray());

            // IDAT: zlib header + strips + final empty block + adler32
            long idatLen = 2;
            for (int s = 0; s < stripCount; s++) idatLen += compressed[s].Length;
            idatLen += 5 + 4;

            var crc = new Crc32();
            crc.Update("IDAT"u8);
            WriteU32(fs, (uint)idatLen);
            fs.Write("IDAT"u8);

            void Emit(ReadOnlySpan<byte> chunk) { fs.Write(chunk); crc.Update(chunk); }

            Emit(new byte[] { 0x78, level == CompressionLevel.SmallestSize ? (byte)0xDA : (byte)0x9C });
            for (int s = 0; s < stripCount; s++) Emit(compressed[s]);
            Emit(new byte[] { 0x01, 0x00, 0x00, 0xFF, 0xFF }); // final empty stored block
            uint adler = (b << 16) | a;
            Emit(new byte[] { (byte)(adler >> 24), (byte)(adler >> 16), (byte)(adler >> 8), (byte)adler });
            WriteU32(fs, crc.Value);

            WriteChunk(fs, "IEND", Array.Empty<byte>());
        }
        finally
        {
            bitmap.UnlockBits(data);
        }
    }

    private static void WriteChunk(Stream s, string type, byte[] payload)
    {
        WriteU32(s, (uint)payload.Length);
        var t = System.Text.Encoding.ASCII.GetBytes(type);
        s.Write(t);
        s.Write(payload);
        var crc = new Crc32();
        crc.Update(t);
        crc.Update(payload);
        WriteU32(s, crc.Value);
    }

    private static void WriteU32(Stream s, uint v)
    {
        Span<byte> b = stackalloc byte[4];
        WriteBe(b, 0, v);
        s.Write(b);
    }

    private static void WriteBe(Span<byte> b, int o, uint v)
    {
        b[o] = (byte)(v >> 24); b[o + 1] = (byte)(v >> 16); b[o + 2] = (byte)(v >> 8); b[o + 3] = (byte)v;
    }

    private static void ComputeAdler(byte[] data, out uint a, out uint b)
    {
        const uint Mod = 65521;
        uint s1 = 1, s2 = 0;
        int i = 0;
        while (i < data.Length)
        {
            int n = Math.Min(5552, data.Length - i);
            for (int k = 0; k < n; k++) { s1 += data[i + k]; s2 += s1; }
            s1 %= Mod; s2 %= Mod;
            i += n;
        }
        a = s1; b = s2;
    }

    private static (uint a, uint b) AdlerCombine(uint a1, uint b1, uint a2, uint b2, long len2)
    {
        const uint Mod = 65521;
        uint rem = (uint)(len2 % Mod);
        ulong sum2 = ((ulong)rem * a1) % Mod;
        ulong s1 = (a1 + a2 + Mod - 1) % Mod;
        ulong s2 = (b1 + b2 + sum2 + Mod - rem) % Mod;
        return ((uint)s1, (uint)s2);
    }

    private static uint[] BuildCrcTable()
    {
        var t = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[n] = c;
        }
        return t;
    }

    private sealed class Crc32
    {
        private uint _c = 0xFFFFFFFFu;
        public uint Value => _c ^ 0xFFFFFFFFu;
        public void Update(ReadOnlySpan<byte> data)
        {
            uint c = _c;
            foreach (byte b in data) c = CrcTable[(c ^ b) & 0xFF] ^ (c >> 8);
            _c = c;
        }
    }
}
