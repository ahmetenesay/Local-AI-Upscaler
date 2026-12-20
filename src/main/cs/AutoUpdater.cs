using System.Diagnostics;
using System.Net.Http;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

namespace LocalAIUpscaler;

public sealed record UpdateCheckResult(
    bool IsUpdateAvailable,
    Version CurrentVersion,
    Version? LatestVersion,
    string? TagName,
    string? MsiDownloadUrl,
    long MsiSizeBytes,
    string? ReleaseNotesUrl,
    string? ExpectedSha256 = null);

/// <summary>
/// Checks GitHub Releases (ahmetenesay/Local-AI-Upscaler) for a newer version
/// and performs an in-place MSI major upgrade while preserving %LOCALAPPDATA% user settings.
/// Fails silently when offline so the app remains 100% offline-friendly.
/// </summary>
public static class AutoUpdater
{
    public const string RepoOwner = "ahmetenesay";
    public const string RepoName = "Local-AI-Upscaler";
    public const string LatestReleaseApiUrl = $"https://api.github.com/repos/{RepoOwner}/{RepoName}/releases/latest";

    public static Version GetCurrentVersion()
    {
        var v = Assembly.GetExecutingAssembly().GetName().Version;
        return v ?? new Version(1, 2, 0, 0);
    }

    public static async Task<UpdateCheckResult> CheckForUpdatesAsync(CancellationToken ct = default)
    {
        var current = GetCurrentVersion();
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
            http.DefaultRequestHeaders.UserAgent.ParseAdd($"{RepoName}/{current.ToString(3)}");
            http.DefaultRequestHeaders.Accept.ParseAdd("application/vnd.github+json");

            string json = await http.GetStringAsync(LatestReleaseApiUrl, ct);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            string? tag = root.TryGetProperty("tag_name", out var tagEl) ? tagEl.GetString() : null;
            string? htmlUrl = root.TryGetProperty("html_url", out var urlEl) ? urlEl.GetString() : null;
            Version? latest = ParseTagVersion(tag);
            if (latest == null)
                return new UpdateCheckResult(false, current, null, tag, null, 0, htmlUrl);

            string archToken = RuntimeInformation.OSArchitecture == Architecture.Arm64 ? "arm64" : "x64";
            string? msiUrl = null;
            long msiSize = 0;
            string? expectedSha256 = null;
            int bestScore = -1;

            if (root.TryGetProperty("assets", out var assets) && assets.ValueKind == JsonValueKind.Array)
            {
                foreach (var asset in assets.EnumerateArray())
                {
                    string name = asset.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                    if (!name.EndsWith(".msi", StringComparison.OrdinalIgnoreCase))
                        continue;

                    bool matchesArch = name.Contains(archToken, StringComparison.OrdinalIgnoreCase);
                    bool wrongArch = archToken == "x64"
                        ? name.Contains("arm64", StringComparison.OrdinalIgnoreCase)
                        : (name.Contains("x64", StringComparison.OrdinalIgnoreCase) && !name.Contains("arm64", StringComparison.OrdinalIgnoreCase));
                    if (wrongArch)
                        continue;

                    int score = (matchesArch ? 10 : 0) + (name.Contains("lite", StringComparison.OrdinalIgnoreCase) ? 5 : 0);
                    if (score <= bestScore)
                        continue;

                    string? candUrl = asset.TryGetProperty("browser_download_url", out var dEl) ? dEl.GetString() : null;
                    if (!IsTrustedDownloadUrl(candUrl))
                        continue;

                    bestScore = score;
                    msiUrl = candUrl;
                    msiSize = asset.TryGetProperty("size", out var sEl) ? sEl.GetInt64() : 0;
                    expectedSha256 = ExtractSha256Digest(asset);
                }
            }

            bool isNewer = CompareMajorMinorBuild(latest, current) > 0 && !string.IsNullOrWhiteSpace(msiUrl);
            return new UpdateCheckResult(isNewer, current, latest, tag, msiUrl, msiSize, htmlUrl, expectedSha256);
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Update check skipped/offline: {0}", ex.Message);
            return new UpdateCheckResult(false, current, null, null, null, 0, null);
        }
    }

    public static async Task<string> DownloadMsiAsync(
        UpdateCheckResult update,
        IProgress<double>? progress = null,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(update.MsiDownloadUrl) || !IsTrustedDownloadUrl(update.MsiDownloadUrl))
            throw new InvalidOperationException("No trusted MSI download URL available for this release.");

        string safeTag = SanitizeTagName(update.TagName);
        string destPath = Path.Combine(Path.GetTempPath(), $"LocalAIUpscaler-{safeTag}.msi");
        string tmpPath = destPath + ".downloading";

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(15) };
        http.DefaultRequestHeaders.UserAgent.ParseAdd($"{RepoName}/{update.CurrentVersion.ToString(3)}");

        using var resp = await http.GetAsync(update.MsiDownloadUrl, HttpCompletionOption.ResponseHeadersRead, ct);
        resp.EnsureSuccessStatusCode();
        long total = resp.Content.Headers.ContentLength ?? update.MsiSizeBytes;

        using var sha256 = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using (var src = await resp.Content.ReadAsStreamAsync(ct))
        await using (var dst = File.Create(tmpPath))
        {
            byte[] buf = new byte[81920];
            long readTotal = 0;
            int read;
            while ((read = await src.ReadAsync(buf, ct)) > 0)
            {
                sha256.AppendData(buf, 0, read);
                await dst.WriteAsync(buf.AsMemory(0, read), ct);
                readTotal += read;
                if (total > 0)
                    progress?.Report(Math.Clamp(readTotal * 100.0 / total, 0, 100));
            }
        }

        string actualSha256 = Convert.ToHexString(sha256.GetHashAndReset()).ToLowerInvariant();
        if (!string.IsNullOrWhiteSpace(update.ExpectedSha256)
            && !string.Equals(actualSha256, update.ExpectedSha256, StringComparison.OrdinalIgnoreCase))
        {
            try { File.Delete(tmpPath); } catch { }
            throw new InvalidOperationException($"MSI SHA-256 doğrulaması başarısız! Beklenen={update.ExpectedSha256}, Alınan={actualSha256}");
        }

        if (File.Exists(destPath)) File.Delete(destPath);
        File.Move(tmpPath, destPath);
        return destPath;
    }

    /// <summary>
    /// Launches Windows Installer for the downloaded MSI.
    /// WiX MajorUpgrade with the fixed UpgradeCode removes the previous version while preserving
    /// %LOCALAPPDATA%\LocalAIUpscaler\ user settings, telemetry, and logs.
    /// </summary>
    public static void LaunchMsiUpgradeAndExit(string msiPath, bool exitCurrentApp = true)
    {
        Process.Start(new ProcessStartInfo("msiexec.exe", $"/i \"{msiPath}\"")
        {
            UseShellExecute = true
        });
        if (exitCurrentApp)
            Environment.Exit(0);
    }

    public static bool IsTrustedDownloadUrl(string? url)
    {
        if (string.IsNullOrWhiteSpace(url) || !Uri.TryCreate(url, UriKind.Absolute, out var uri))
            return false;
        if (!string.Equals(uri.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
            return false;
        string host = uri.Host.ToLowerInvariant();
        return host == "github.com"
            || host == "objects.githubusercontent.com"
            || host == "release-assets.githubusercontent.com";
    }

    public static string SanitizeTagName(string? tag)
    {
        if (string.IsNullOrWhiteSpace(tag))
            return "latest";
        var chars = tag.Where(c => char.IsLetterOrDigit(c) || c == '.' || c == '-' || c == '_').ToArray();
        return chars.Length > 0 ? new string(chars) : "latest";
    }

    private static string? ExtractSha256Digest(JsonElement asset)
    {
        if (!asset.TryGetProperty("digest", out var dEl) || dEl.ValueKind != JsonValueKind.String)
            return null;
        string? raw = dEl.GetString();
        if (string.IsNullOrWhiteSpace(raw)) return null;
        const string prefix = "sha256:";
        if (raw.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            raw = raw[prefix.Length..];
        return raw.Length == 64 ? raw.Trim() : null;
    }

    public static Version? ParseTagVersion(string? tag)
    {
        if (string.IsNullOrWhiteSpace(tag))
            return null;
        string clean = tag.Trim().TrimStart('v', 'V');
        int dash = clean.IndexOf('-');
        if (dash > 0) clean = clean[..dash];
        return Version.TryParse(clean, out var parsed) ? parsed : null;
    }

    private static int CompareMajorMinorBuild(Version a, Version b)
    {
        int cmp = a.Major.CompareTo(b.Major);
        if (cmp != 0) return cmp;
        cmp = a.Minor.CompareTo(b.Minor);
        if (cmp != 0) return cmp;
        return Math.Max(0, a.Build).CompareTo(Math.Max(0, b.Build));
    }
}
