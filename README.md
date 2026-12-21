# yaak. — Local-First AI Media Filtering Studio

**Yaak** *(formerly codenamed Veil)* is a local-first, configurable Windows desktop studio for analyzing video files, reviewing timestamped content events, customizing granular filtering profiles, and watching or exporting non-destructively filtered media — with **zero cloud uploads** and **100% local inference**.

```
Media → Local AI Analysis → Timestamped Events → Hierarchical Fusion → User Policy → Live / Strict Playback or Export
```

## Key Features (`v1.0.0`)
- **Zero-Prerequisite Standalone Windows Installer (`Yaak_1.0.0_x64-setup.exe`):** Ships with a built-in **First-Run Local Setup & Remote Dependency Manager** that lists all 10 runtime & AI components one by one, auto-detects NVIDIA CUDA vs CPU, and downloads everything cleanly under `%LOCALAPPDATA%\Yaak\runtime\`. See [DEPENDENCIES.md](DEPENDENCIES.md).
- **Hierarchical Scene Intelligence & Persistent Person Tracking:** Shot-bounded BoT-SORT + sparse optical-flow CMC + HSV Re-ID + asymmetric mask smoothing + selective COCO 17-keypoint pose-conditioned propagation for lateral, rear, and cropped viewpoints.
- **Multilingual Audio & Subtitle Censorship:** Faster-Whisper Base INT8 word-timestamped profanity detection across **English, French, Modern Standard Arabic, and Algerian Darija**, independent subtitle redaction/replacement (`.srt`, `.vtt`, `.ass`, embedded MKV subs), plus optional AudioSet-527 non-verbal vocalization detection.
- **Decoupled Context-Sensitive Viewing Profiles:** Independently configure **Target** (`Sensitive regions`, `Entire body`, `Entire person`, `Entire frame`) × **Method** (`Blur`, `Opaque hide`, `Pixelate`, `Blackout`, `Skip interval`) + independent **Audio** (`Mute`, `Bleep`, `Original`) and **Subtitle** (`Redact`, `Replace`, `Original`) actions, plus optional **Conservative scene-level protection**.
- **Progressive Analysis & Viewing Protection:** Choose between **Unfiltered preview**, **Screen current frame** (exact-PTS single-frame screening), and **Protected playback** (async lookahead with seek reprioritization that starts 2+ hour 1080p HEVC movies in seconds).
- **Unified Canonical Mask Composition & Fail-Closed Strict Viewing:** Eliminates stacked overlapping masks across live WebView overlays (with `1×`–`4×` speed-compensated `requestVideoFrameCallback` sync), pre-rendered Strict Cached streams, and non-destructive FFmpeg exports.

## Quick Start (End Users)
1. Download **`Yaak_1.0.0_x64-setup.exe`** from [GitHub Releases](../../releases/latest) and run the installer.
2. Launch **Yaak**. On first run, the built-in **First-Run Local Setup** screen lets you install the 5 Core dependencies (`~258 MB`) or the Recommended Full AI suite one by one or in a single click.
3. Import any local `.mp4` / `.mkv` / `.mov` / `.webm` file and start analyzing or watching!

## Architecture & Verification
- [ARCHITECTURE.md](ARCHITECTURE.md) — System separation, pipelines, caching, and canonical mask composition
- [DEPENDENCIES.md](DEPENDENCIES.md) — Complete itemized list of all 10 remotely installable components
- [BENCHMARKS.md](BENCHMARKS.md) — Real-world accuracy, throughput, VRAM, and viewpoint-robustness measurements
- [PROGRESS.md](PROGRESS.md) — Full version history (`v0.1.0` → `v1.0.0`)
