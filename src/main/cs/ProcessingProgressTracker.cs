using System.Diagnostics;

namespace LocalAIUpscaler;

public enum ProcessingTaskKind
{
    ImageUpscale,
    VideoUpscale,
    VideoFrameInterpolation,
    AudioUpscale
}

/// <summary>
/// Custom counter and ETA algorithm based on adaptive EMA (Exponential Moving Average),
/// aware of model complexity (architecture + backend), for Image Upscaling, Video Upscaling, and Video Frame Interpolation.
/// </summary>
public sealed class ProcessingProgressTracker
{
    private readonly Stopwatch _sw = new();
    private ProcessingTaskKind _kind;
    private ModelItem? _model;
    private string _backend = "TensorRT";
    private int _totalUnits = 1;
    private int _subUnitsPerUnit = 1;
    private int _interpMultiplier = 2;
    private double _complexityFactor = 1.0;

    private int _lastUnits;
    private double _lastSampleSec;
    private double _emaUnitsPerSec;
    private const double EmaAlpha = 0.25;

    public int ProgressPermille { get; private set; }
    public double Percent { get; private set; }
    public string StatusText { get; private set; } = Loc.T("main.status.ready");

    public static double GetModelComplexityFactor(ModelItem? model)
    {
        if (model == null) return 1.0;

        string key = $"{model.Architecture} {model.DisplayName} {Path.GetFileNameWithoutExtension(model.FullPath)}".ToLowerInvariant();

        if (key.Contains("dat") || key.Contains("schat") || key.Contains("swinir-l"))
            return 2.45;
        if (key.Contains("heavy") || key.Contains("ensemble") || key.Contains("safa"))
            return 1.85;
        if (key.Contains("swinir-m") || key.Contains("scunet") || key.Contains("esrgan") || key.Contains("ultrasharp"))
            return 1.25;
        if (key.Contains("swinir-s") || key.Contains("rife_v4.9") || key.Contains("rife_v426"))
            return 0.85;
        if (key.Contains("span") || key.Contains("small"))
            return 0.60;

        return model.ModelType == "Frame Interpolate" ? 1.10 : 1.0;
    }

    public static double GetBackendFactor(string backend) => backend switch
    {
        "OpenVINO" => 1.25,
        "ROCm" => 0.85,
        "QNN" => 1.1,
        "CPU" => 4.50,
        _ => 1.0 // DirectML
    };

    public void Begin(
        ProcessingTaskKind kind,
        ModelItem? model,
        string backend,
        int totalUnits,
        int subUnitsPerUnit = 1,
        int interpMultiplier = 2)
    {
        _kind = kind;
        _model = model;
        _backend = backend;
        _totalUnits = Math.Max(1, totalUnits);
        _subUnitsPerUnit = Math.Max(1, subUnitsPerUnit);
        _interpMultiplier = Math.Max(2, interpMultiplier);
        _complexityFactor = GetModelComplexityFactor(model) * GetBackendFactor(backend);

        _lastUnits = 0;
        _lastSampleSec = 0;
        _emaUnitsPerSec = 0;
        ProgressPermille = 0;
        Percent = 0;
        StatusText = Loc.F("progress.starting", model?.DisplayName ?? "ONNX");
        _sw.Restart();
    }

    public void ReportUnit(int completedUnits, int subCurrent = 0, int subTotal = 0, string? phaseOverride = null)
    {
        completedUnits = Math.Clamp(completedUnits, 0, _totalUnits);
        double elapsed = Math.Max(0.001, _sw.Elapsed.TotalSeconds);

        // Add sub-unit (e.g. tile within a video frame) progress to main unit
        double fractionalUnit = completedUnits;
        if (subTotal > 0 && completedUnits < _totalUnits)
        {
            fractionalUnit += Math.Clamp((double)subCurrent / subTotal, 0.0, 0.99);
        }

        // Stage-weighted percentage: 4% init + 92% main processing + 4% finalization
        double coreRatio = Math.Clamp(fractionalUnit / _totalUnits, 0.0, 1.0);
        Percent = Math.Clamp(4.0 + coreRatio * 92.0, 0.0, 99.5);
        ProgressPermille = (int)Math.Round(Percent * 10.0);

        // Adaptive EMA speed calculation
        if (completedUnits > _lastUnits && elapsed > _lastSampleSec + 0.05)
        {
            double deltaU = completedUnits - _lastUnits;
            double deltaT = elapsed - _lastSampleSec;
            double instRate = deltaU / deltaT;
            _emaUnitsPerSec = _emaUnitsPerSec <= 0
                ? instRate
                : (EmaAlpha * instRate + (1.0 - EmaAlpha) * _emaUnitsPerSec);
            _lastUnits = completedUnits;
            _lastSampleSec = elapsed;
        }

        // If not enough samples, use smart initial estimate based on model complexity
        double effectiveRate = _emaUnitsPerSec;
        if (effectiveRate <= 0.0001)
        {
            double baseRate = _kind switch
            {
                ProcessingTaskKind.ImageUpscale => 4.0 / _complexityFactor,
                ProcessingTaskKind.VideoUpscale => 2.5 / (_complexityFactor * Math.Sqrt(_subUnitsPerUnit)),
                ProcessingTaskKind.VideoFrameInterpolation => 12.0 / _complexityFactor,
                _ => 2.0
            };
            effectiveRate = Math.Max(0.05, baseRate);
        }

        double remainingUnits = Math.Max(0.0, _totalUnits - fractionalUnit);
        double etaSec = remainingUnits / effectiveRate;
        string etaStr = FormatEta(etaSec);
        string modelShort = _model != null ? Truncate(_model.DisplayName, 26) : "ONNX";

        if (!string.IsNullOrEmpty(phaseOverride))
        {
            StatusText = $"{phaseOverride} ({Percent:F1}%) • ETA {etaStr} • [{modelShort}]";
            return;
        }

        StatusText = _kind switch
        {
            ProcessingTaskKind.ImageUpscale =>
                $"🖼️ Tile {completedUnits}/{_totalUnits} ({Percent:F1}%) • {effectiveRate:F1} tile/s • ETA {etaStr} • [{modelShort}]",

            ProcessingTaskKind.VideoUpscale =>
                subTotal > 0
                    ? $"🎬 Frame {completedUnits}/{_totalUnits} [Tile {subCurrent}/{subTotal}] ({Percent:F1}%) • {effectiveRate:F2} fps • ETA {etaStr}"
                    : $"🎬 Frame {completedUnits}/{_totalUnits} ({Percent:F1}%) • {effectiveRate:F2} fps • ETA {etaStr} • [{modelShort}]",

            ProcessingTaskKind.VideoFrameInterpolation =>
                $"⚡ Pair {completedUnits}/{_totalUnits} → {completedUnits * _interpMultiplier}/{_totalUnits * _interpMultiplier} fr ({Percent:F1}%) • {effectiveRate:F1} pair/s • ETA {etaStr}",

            ProcessingTaskKind.AudioUpscale =>
                $"🎵 Ses {completedUnits}/{_totalUnits} ({Percent:F1}%) • ETA {etaStr} • [{modelShort}]",

            _ => Loc.F("progress.processing", completedUnits, _totalUnits, Percent, etaStr)
        };
    }

    public void Complete(string summary)
    {
        _sw.Stop();
        Percent = 100.0;
        ProgressPermille = 1000;
        StatusText = $"✅ {summary} ({_sw.Elapsed.TotalSeconds:F1}s)";
    }

    private static string FormatEta(double seconds)
    {
        if (double.IsNaN(seconds) || double.IsInfinity(seconds) || seconds > 86400)
            return "--:--";
        var ts = TimeSpan.FromSeconds(Math.Max(0, seconds));
        return ts.TotalHours >= 1
            ? $"{(int)ts.TotalHours:D2}:{ts.Minutes:D2}:{ts.Seconds:D2}"
            : $"{ts.Minutes:D2}:{ts.Seconds:D2}";
    }

    private static string Truncate(string s, int maxLen) =>
        s.Length <= maxLen ? s : s[..(maxLen - 1)] + "…";
}
