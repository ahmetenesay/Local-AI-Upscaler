<div align="center">

<img src="localaiupscaler.ico" alt="Local AI Upscaler Logo" width="112" height="112" />

# Local AI Upscaler (`LAIU`)

**Hardware-Accelerated Local AI Engine for Image Super-Resolution, Video Upscaling & Frame Interpolation, and Audio Bandwidth Extension**

[![Version](https://img.shields.io/badge/Version-1.2.0-FF8400?style=for-the-badge&logo=semanticrelease&logoColor=white)](LocalAIUpscaler.csproj)
[![License: MIT](https://img.shields.io/badge/License-MIT-8000FF?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE.txt)
[![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-0078D4?style=for-the-badge&logo=windows&logoColor=white)](#build-test--msi-installer)
[![.NET](https://img.shields.io/badge/.NET-11.0-512BD4?style=for-the-badge&logo=dotnet&logoColor=white)](LocalAIUpscaler.csproj)
[![C#](https://img.shields.io/badge/C%23-14%20%2F%20Unsafe%20SIMD-239120?style=for-the-badge&logo=csharp&logoColor=white)](src/main/cs/SimdMatrix.cs)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32.0-005CED?style=for-the-badge&logo=onnx&logoColor=white)](src/main/cs/OnnxDirectMlUpscaler.cs)
[![TensorRT / CUDA](https://img.shields.io/badge/TensorRT_%7C_CUDA-NVIDIA_GPU-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](src/main/cs/DeviceEnumerator.cs)
[![OpenVINO](https://img.shields.io/badge/Intel_OpenVINO-1.9.0_EP-0071C5?style=for-the-badge&logo=intel&logoColor=white)](src/main/cs/OpenVinoInterop.cs)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-61%20%2F%2010--Bit%20P010LE-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)](src/main/cs/Ffmpeg10BitVideoWriter.cs)
[![Languages](https://img.shields.io/badge/Languages-25%20Locales-FF8400?style=for-the-badge&logo=googletranslate&logoColor=white)](src/main/languages)

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture & Core Subsystems](#architecture--core-subsystems)
3. [Cross-Platform Smart SIMD Matrix (`x64` & `ARM64`)](#cross-platform-smart-simd-matrix-x64--arm64)
4. [Hybrid CPU Topology Scheduling](#hybrid-cpu-topology-scheduling)
5. [Adaptive DXGI VRAM Control & Zero-Bitmap 10-Bit Pipeline](#adaptive-dxgi-vram-control--zero-bitmap-10-bit-pipeline)
6. [Audio Super-Resolution & `libsoxr` 28-Bit DSP](#audio-super-resolution--libsoxr-28-bit-dsp)
7. [Supported Media Formats](#supported-media-formats)
8. [CLI Reference (`LAIU`) & Environment Variables](#cli-reference-laiu--environment-variables)
9. [Observability: Telemetry Drawer & Rolling Event Logs](#observability-telemetry-drawer--rolling-event-logs)
10. [Localization (25 Languages)](#localization-25-languages)
11. [Build, Test & MSI Installer](#build-test--msi-installer)
12. [Technology Stack & Dependency Matrix](#technology-stack--dependency-matrix)
13. [License](#license)

---

## Overview

**Local AI Upscaler (`LAIU`)** is a self-contained Windows desktop application and headless CLI engine built on **.NET 11** (`net11.0-windows10.0.19041.0`) for **100% offline** AI media enhancement across three dedicated processing engines:

- **Image Super-Resolution:** Tiled DirectML / OpenVINO / CPU inference with pooled zero-GDI+ raw `RGBA32` buffers, optional separate AI alpha-channel upscaling, EXIF/ICC metadata preservation, and Zstd/parallel lossless encoding.
- **Video Upscaling & Frame Interpolation:** Direct tensor-to-`RGBA64LE` → `P010LE` / `YUV420P10LE` 10-bit pipeline (eliminating per-frame 8-bit truncation), scene-cut aware frame interpolation (RIFE), NVENC/QSV/AMF/x265/AV1 encoding, GPU preview (`D3D11VA`), and pause/resume checkpoints for long renders.
- **Audio Super-Resolution (`48 kHz` AI + `libsoxr` `96/192 kHz` `28-bit`):** High-frequency spectral re-synthesis for lossy sources (`.mp3`, `.ogg`, `.aac`) and video soundtracks with mixed-radix STFT/iSTFT DSP, automatic DirectML-to-CPU fallback for unsupported `ConvTranspose` nodes, and interactive before/after FFT spectrum visualization.

---

## Architecture & Core Subsystems

```text
+-------------------------------------------------------------------------+
|                    LocalAIUpscaler.exe (Single-File WinExe)             |
+------------------------------------+------------------------------------+
|        WinForms GUI (E-Cores)      |       Headless CLI ("LAIU")        |
|  - MainForm + TelemetryDrawer (⋮)  |  - Parent Console Rebind (PS 5/7)  |
|  - Zoom-Only Clamped Preview       |  - LAIU_* Env Var Precedence       |
|  - Halloween Batch Directory Tree  |  - Exit Codes: 0 / 1 / 2 / 130     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|               Execution & Scheduling Layer (P + E Cores)                |
|  CpuTopologyScheduler   |   SimdMatrix (x64+ARM64)   |  AppLogger (.log)|
+-------------------------+----------------------------+------------------+
        |                               |                        |
        v                               v                        v
+----------------+             +------------------+     +-----------------+
|  Image Engine  |             |   Video Engine   |     |  Audio Engine   |
| - DirectML/OV  |             | - 10-Bit P010LE  |     | - ONNX 48 kHz   |
| - Raw RGBA32   |             | - Scene-Cut RIFE |     | - Mixed STFT    |
| - Parallel PNG |             | - MP4/MKV/WEBM   |     | - libsoxr 28bit |
+----------------+             +------------------+     +-----------------+
        \                               |                        /
         +------------------------------+-----------------------+
                                        |
                                        v
+-------------------------------------------------------------------------+
|                  Hardware Abstraction & Native Runtimes                 |
|  Vortice.DXGI (10 ms VRAM Sampler) | WMI NPU | ONNX Runtime | FFmpeg 61 |
+-------------------------------------------------------------------------+
```

| Module | Responsibility | Key File |
| :--- | :--- | :--- |
| **Entry & Localization** | Routes CLI vs WinForms GUI, loads embedded JSON localization tables | [`Program.cs`](src/main/cs/Program.cs) |
| **CLI Engine** | Implements `LAIU` subcommands, parent-console stream rebinding, `PATH` shim | [`CliRunner.cs`](src/main/cs/CliRunner.cs) |
| **ONNX & DXGI Pipeline** | Manages DirectML/OpenVINO sessions, raw tile pooling, dynamic VRAM scaling | [`OnnxDirectMlUpscaler.cs`](src/main/cs/OnnxDirectMlUpscaler.cs) |
| **Model Catalog & Tensors** | Classifies visual/interpolation/audio ONNX graphs, hides companion models | [`ModelEngine.cs`](src/main/cs/ModelEngine.cs) |
| **Video Engine** | Frame decode, RIFE interpolation, checkpoint/resume, FFmpeg muxing | [`VideoProcessor.cs`](src/main/cs/VideoProcessor.cs) |
| **10-Bit Native Writer** | Direct `ushort[] RGBA64LE` → `P010LE`/`YUV420P10LE` hardware/software encoding | [`Ffmpeg10BitVideoWriter.cs`](src/main/cs/Ffmpeg10BitVideoWriter.cs) |
| **Audio Engine & DSP** | 48 kHz AI inference, `libsoxr` 28-bit resampling, mixed-radix FFT, spectrum UI | [`AudioProcessor.cs`](src/main/cs/AudioProcessor.cs), [`AudioDsp.cs`](src/main/cs/AudioDsp.cs) |
| **SIMD Intrinsics Matrix** | Runtime x64/ARM64 dispatch with non-wasteful vector width thresholds | [`SimdMatrix.cs`](src/main/cs/SimdMatrix.cs), [`SimdPixelKernels.cs`](src/main/cs/SimdPixelKernels.cs) |
| **Topology Scheduler** | Separates UI thread affinity (E-Cores) from compute pools (P+E Cores) | [`CpuTopologyScheduler.cs`](src/main/cs/CpuTopologyScheduler.cs) |
| **Observability** | Persistent telemetry drawer (`telemetry.json`) + rolling event logs (`logs/`) | [`TelemetryDrawer.cs`](src/main/cs/TelemetryDrawer.cs), [`AppLogger.cs`](src/main/cs/AppLogger.cs) |

---

## Cross-Platform Smart SIMD Matrix (`x64` & `ARM64`)

Every CPU-side pixel transform, tensor pack/unpack, audio peak normalization, RMS calculation, dot product, and tile blend goes through [`SimdMatrix`](src/main/cs/SimdMatrix.cs) and [`SimdPixelKernels`](src/main/cs/SimdPixelKernels.cs).

Instead of blindly firing wide 512-bit vector instructions on tiny buffers (which wastes registers and can trigger CPU AVX-512 turbo downclocking), `SimdMatrix.SelectOptimalWidth(int elementCount, SimdOpKind op)` enforces strict, zero-false-positive runtime `IsSupported` checks combined with size thresholds:

| Operation Class | Scalar | `W128` (`SSE2`/`SSSE3`/`NEON`) | `W256` (`AVX2`+`FMA`) | `W512` (`AVX-512F`/`BW`) |
| :--- | :--- | :--- | :--- | :--- |
| **`ByteShuffle`** (BGRA ↔ RGBA) | `< 16` px | `16 – 63` px | `64 – 511` px | `>= 512` px (if `AVX512BW`) |
| **`FloatArithmetic` / `FloatFma`** | `< 8` floats | `8 – 63` floats | `64 – 2047` floats | `>= 2048` floats (if `AVX512F`) |
| **`FloatReduce` / `AudioDsp`** | `< 8` samples | `8 – 63` samples | `64 – 2047` samples | `>= 2048` samples (if `AVX512F`) |

**Verified Runtime Instruction Sets:**
- **x64:** `SSE`, `SSE2`, `SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2`, `AVX`, `AVX2`, `FMA`, `AVX-512F`, `AVX-512BW`, `AVX10.2`
- **ARM64:** `AdvSimd` (128-bit NEON), `AdvSimd.Arm64` (Table Lookup / FMA), `Dp` (Dot Product)

---

## Hybrid CPU Topology Scheduling

Modern hybrid CPUs (e.g., Intel Core Ultra P-Core + E-Core architectures) suffer UI freezes if heavy tensor preprocessing saturates all logical threads simultaneously. [`CpuTopologyScheduler`](src/main/cs/CpuTopologyScheduler.cs) queries Windows CPU Sets at startup:

- **GUI Pool:** Pinned via `SetThreadSelectedCpuSets` to **E-Cores** when a hybrid topology is detected, keeping window chrome, sliding telemetry animations, and cancel responsiveness fluid at all times.
- **Engine Pool:** Uses all physical **P + E Cores** (`OptimalSimdWorkers`) for zero-bottleneck tensor packing, FFmpeg encoding, and `libsoxr` audio resampling.

---

## Adaptive DXGI VRAM Control & Zero-Bitmap 10-Bit Pipeline

- **Zero-Bitmap Raw Memory Pipeline:** During tiled image and video upscaling, models read from pooled `RGBA32` byte arrays and write directly into pooled `ushort[] RGBA64LE` frames ([`ModelEngine.cs`](src/main/cs/ModelEngine.cs)), preserving true 10-bit/HDR precision without GDI+ `Bitmap` / `LockBits` allocations per tile or per frame.
- **Live DXGI Telemetry (`Vortice.DXGI`):** `DeviceEnumerator.DxgiVramSampler` monitors dedicated local VRAM budget vs consumption and non-local shared RAM spillover, enforcing a `256 MB` driver headroom margin while locking tile sizes per session to prevent GPU memory fragmentation and shared-RAM paging.
- **GPU Saturation & PNG Compression Tuning (`--png-mode`):** For flat, uninterrupted GPU 3D utilization (no sawtooth drops in Task Manager during batch/image upscaling), use **Full Parallel Balanced** (`Balanced` / `--png-mode balanced`, default). **Full Parallel Maximum** (`Maximum`) or **Single-Core** encoding can become CPU-bound on fast GPUs, causing the GPU to wait idle while high-ratio Deflate compression finishes—producing a visible sawtooth utilization pattern in exchange for slightly smaller PNG files.
- **Video Checkpoints:** Long video renders checkpoint completed segments so interrupted jobs can resume seamlessly instead of restarting from frame `0`.

---

## Audio Super-Resolution & `libsoxr` 28-Bit DSP

The audio engine reconstructs missing high-frequency harmonics (`> 12–16 kHz`) lost during MP3/OGG/AAC perceptual encoding:

1. **Decode:** Extracts audio streams from audio files or video containers via FFmpeg (`FFmpeg.AutoGen`).
2. **AI Bandwidth Extension (`48 kHz`) & Zero-Phase Spectral Patching:** Runs specialized ONNX audio super-resolution graphs (supporting paired analyzer/vocoder pipelines while hiding companion helper graphs in the model catalog) and preserves 100% of the untouched original baseband below the detected cutoff frequency via [`AudioDsp.PatchHighFrequenciesSpectral`](src/main/cs/AudioDsp.cs) with an anti-screech physical ceiling. If a hardware provider rejects an operator (e.g., certain `ConvTranspose` nodes), [`AudioProcessor`](src/main/cs/AudioProcessor.cs) catches the runtime exception and seamlessly retries on CPU.
3. **Resampling & Mastering:** Upsamples `48 kHz → 96 kHz / 192 kHz` using FFmpeg's **`libsoxr` (`precision=28.0`)**, normalizes peaks via [`SimdMatrix.ScaleAndClamp`](src/main/cs/SimdMatrix.cs) (`-1 dBTP`), preserves source metadata tags, and renders interactive before/after FFT spectrum comparisons ([`AudioDsp.cs`](src/main/cs/AudioDsp.cs)).

---

## Supported Media Formats

| Engine | Supported Inputs | Output Formats & Codecs |
| :--- | :--- | :--- |
| **Image** | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif`, `.tiff`, `.tif`, `.tga` | `auto`, `.png` (Fast / Balanced / Max compression), `.webp` (lossless/lossy), `.jpg`, `.tiff`, `.tga` |
| **Video** | `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.ts`, `.m4v`, `.flv`, `.wmv` | Containers: `.mp4`, `.mkv`, `.webm`<br>Codecs: `libx265`, `libx264`, `libaom-av1`, `h264_nvenc`, `hevc_nvenc` (`yuv420p10le` / `p010le` / `yuv420p`) |
| **Audio** | `.mp3`, `.ogg`, `.opus`, `.wav`, `.flac`, `.aac`, `.m4a`, `.wma`, `.aiff`, `.wv`, `.ac3`, `.dts` + audio extraction from video files | `.flac`, `.wv` (`wavpack`), `.wav` (16/24/32f PCM), `.m4a` (`alac` / `aac`), `.mp3` (`libmp3lame`), `.opus` (`libopus`) |

---

## CLI Reference (`LAIU`) & Environment Variables

`LocalAIUpscaler.exe` supports full headless CLI execution alongside `LAIU.cmd` so **Windows PowerShell 5.1**, **PowerShell 7+**, and **CMD** receive synchronous, UTF-8 terminal output and standard exit codes (`0` OK, `1` Error, `2` Usage error, `130` Cancelled).

### Subcommands

```powershell
LAIU --help                       # Localized full CLI reference
LAIU --version                    # Version, .NET runtime, CPU topology & SIMD matrix
LAIU devices                      # List GPUs (DXGI index), NPUs (WMI) and CPU
LAIU models [--type all|image|video|audio|interp]
LAIU info <file>                  # Inspect resolution, FPS, codecs, sample rate & duration
LAIU telemetry [--reset]          # Print or clear cumulative processing statistics
LAIU logs [--open]                # Show rolling log directory (or open in Explorer)
LAIU env                          # Inspect active LAIU_* environment variables
LAIU install-path                 # Write LAIU.cmd shim and register folder in User PATH

LAIU image -i <file> [-o <dir>] [-m <model>] [-s <1-8>] [-b <TensorRT|CUDA|OpenVINO|ROCm|QNN|CPU>] [-d <dev>] [--format auto|png|webp|jpg|tiff|tga] [--lossless|--lossy] [-q <1-100>]
LAIU video -i <file> [-o <dir>] [-m <model>] [-s <1-8>] [--codec libx265|libx264|libaom-av1|h264_nvenc|hevc_nvenc] [--container mp4|mkv|webm] [--crf <0-51>] [--pix-fmt yuv420p10le|yuv420p]
LAIU audio -i <file> [-o <dir>] [-m <model>] [--sr 48000|96000|192000] [--bits 16|24|28|32] [--format flac|wavpack|wav|alac|mp3|aac|opus] [--no-soxr]
LAIU batch -i <folder> --type <image|video|audio> [-o <dir>] [-m <model>] [--skip-existing] [--auto-rename]
```

### Environment Variables (`LAIU_*`)

CLI flags override environment variables whenever both are supplied:

| Variable | Effect | Example Value |
| :--- | :--- | :--- |
| `LAIU_MODEL` | Default ONNX model name match or full path | `"UltraSharp"` |
| `LAIU_DEVICE` | Default device index or name substring | `"RTX 3060"` |
| `LAIU_BACKEND` | Default execution provider (`TensorRT`, `CUDA`, `OpenVINO`, `ROCm`, `QNN`, `CPU`) | `"TensorRT"` |
| `LAIU_OUTPUT` | Default output folder | `"D:\Upscaled"` |
| `LAIU_SCALE` | Default scale / interpolation factor (`1–8`) | `"4"` |
| `LAIU_AUDIO_SR` | Default target sample rate (`48000`, `96000`, `192000`) | `"96000"` |
| `LAIU_AUDIO_BITS` | Default audio bit depth (`16`, `24`, `28`, `32`) | `"28"` |
| `LAIU_AUDIO_FMT` | Default audio output container/codec | `"flac"` |
| `LAIU_SKIP_EXISTING` | `1` / `true` skips existing output targets | `"1"` |
| `LAIU_AUTO_RENAME` | `1` / `true` appends `_2`, `_3` on conflict | `"1"` |
| `LAIU_NO_META` | `1` / `true` strips source EXIF / ICC / audio tags | `"0"` |
| `LAIU_QUIET` | `1` / `true` suppresses console progress output | `"1"` |
| `LAIU_CLI` | `1` / `true` forces CLI mode even with zero arguments | `"1"` |

---

## Observability: Telemetry Drawer & Rolling Event Logs

- **Sliding Telemetry Drawer (`⋮`):** Fixed-width (`480 px`), curtain-clipped panel anchored to the right edge of the main viewport ([`TelemetryDrawer.cs`](src/main/cs/TelemetryDrawer.cs)). Tracks cumulative operations by type (Images, Videos, Frame Interpolations, Audio, Batch), skipped/failed/cancelled counters, AI processing time, processed frames/audio minutes, top model, backend breakdown, live DXGI VRAM (`Current / Budget / NonLocal`), RAM working set, and CPU topology. Persists to `%LOCALAPPDATA%\LocalAIUpscaler\telemetry.json`.
- **Low-Overhead Rolling Logs:** [`AppLogger.cs`](src/main/cs/AppLogger.cs) writes structured `yyyy-MM-dd HH:mm:ss.fff [T##] [LEVEL] message` entries to `%LOCALAPPDATA%\LocalAIUpscaler\logs\laiu-YYYY-MM-DD.log` with `8 MB` file rotation and `14`-day automatic cleanup.

---

## Localization (25 Languages)

All translation tables in [`src/main/languages/*.json`](src/main/languages) are embedded directly into `LocalAIUpscaler.exe` as assembly resources (`LocalAIUpscaler.languages.<lang>.json`) and cover both the GUI and CLI (`Loc.Initialize()` auto-detects the OS UI culture with English fallback):

> `ar`, `cs`, `de`, `el`, `en`, `es`, `fr`, `he`, `hi`, `hu`, `id`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `ro`, `ru`, `sv`, `th`, `tr`, `uk`, `vi`, `zh`

---

## Build, Test & MSI Installer

### Prerequisites
- [.NET 11 SDK](https://dotnet.microsoft.com/) (`11.0+`, Windows x64)
- Optional for packaging: [WiX Toolset CLI](https://wixtoolset.org/) (`dotnet tool install -g wix`)

### Commands

```powershell
# Run full xUnit regression & parity test suite (48 tests)
dotnet test tests\LocalAIUpscaler.Tests.csproj -v minimal

# Publish Single-File self-contained WinExe (embeds all .NET DLLs, assets & 25 languages)
dotnet publish LocalAIUpscaler.csproj -c Release -r win-x64 --self-contained true -o publish\win-x64

# Register LAIU command in User PATH
.\publish\win-x64\LocalAIUpscaler.exe install-path

# Build Windows MSI Installer (Start Menu, Desktop shortcut, System PATH, MIT EULA)
.\installer\build_msi.ps1
```

---

## Technology Stack & Dependency Matrix

| Package / Runtime | Version | Role | Source / Project |
| :--- | :--- | :--- | :--- |
| **`Microsoft.ML.OnnxRuntime.Gpu.Windows`** | `1.32.0` | NVIDIA TensorRT / CUDA & AMD ROCm ONNX execution (`x64`) | [Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime) |
| **`Intel.ML.OnnxRuntime.EP.OpenVINO`** | `1.9.0` | Intel CPU / Arc / NPU OpenVINO Plugin EP (`x64`) | [Intel OpenVINO](https://github.com/intel/openvino) |
| **`Microsoft.ML.OnnxRuntime.QNN`** | `1.24.4` | Qualcomm Hexagon NPU & Adreno GPU (`win-arm64`) | [ONNX Runtime QNN](https://github.com/microsoft/onnxruntime) |
| **`Vortice.DXGI`** | `3.9.0` | Live DXGI 1.4/1.6 GPU enumeration & VRAM telemetry | [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows) |
| **`FFMediaToolkit` + FFmpeg `61`** | `4.8.1` | 10-bit `P010LE` video decode/encode & `libsoxr` 28-bit DSP | [FFMediaToolkit](https://github.com/radek-k/FFMediaToolkit) / [FFmpeg](https://ffmpeg.org/) |
| **`SixLabors.ImageSharp`** | `3.1.12` | Fast image encode/decode & EXIF/ICC metadata | [ImageSharp](https://github.com/SixLabors/ImageSharp) |
| **`oneAPI.LevelZero.NET`** | `1.21.0` | Intel Level Zero hardware compute bindings | [oneAPI Level Zero](https://spec.oneapi.io/level-zero/latest/index.html) |
| **`System.Management`** | `11.0.1` | WMI Intel AI Boost NPU & system RAM detection | [.NET Windows Pack](https://github.com/dotnet/runtime) |
| **`xUnit` & `Microsoft.NET.Test.Sdk`** | `2.9.3` / `18.13.0` | Unit, DSP roundtrip, SIMD parity & UI safety tests | [`tests/`](tests) |

---

## License

This repository is distributed under the terms of the [**MIT License**](LICENSE).
