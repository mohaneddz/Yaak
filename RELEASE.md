# Veil v0.4.0 — First Practical Release

**Release Date:** 2026-12-19  
**Tag:** `v0.4.0`

## Highlights

- **Dependable Local Filtering (`Thorough` Default + `High-Frequency` Mode):**
  - `Thorough` (`2 fps` full decode, zero skipped B-frames + `6 fps` edge refinement) is now the recommended default after 1080p HEVC benchmarks showed only ~4% extra wall time vs. `Balanced` (`62.2s` vs `59.6s` on a 54-min 10-bit HEVC episode).
  - Added optional **`High-Frequency` (`4 fps` full decode + `8 fps` refinement)** mode, achieving `100%` synthetic recall across all 5 sampling-phase offsets on `250 ms` and `400 ms` flashes (`27.3×` realtime on 1080p 10-bit HEVC).
- **Strict Viewing Mode (Pre-Rendered Cached Playback) & Playback Leak Audit:**
  - Watch mode now offers **Strict (Pre-rendered)** playback backed by `data/filtered_cache/<fingerprint>_<manifest_hash>.mp4`, baking visual masks, audio mutes/bleeps, and interval cuts into a cached browser-native MP4 so transient seek/buffer/fullscreen/overlay leaks are physically impossible.
  - Hardened Live Overlay mode with a `60 Hz` rAF sync loop, pre-seek muting, opaque safety curtains during seeking/buffering/fullscreen/policy changes, and strict concealment of unscanned intervals in Watch mode.
- **Honest Coverage Reporting:**
  - Coverage indicators now explicitly report what was scanned (mode, sample rate, percentage) and state `"sampled, not guaranteed"` rather than implying perfect detection.
- **Tauri 2 Desktop Integration & One-Command Setup:**
  - Added `src-tauri/` Tauri 2 desktop shell (`veil-desktop`) with automatic local Python FastAPI backend spawning, TCP readiness wait, and clean shutdown on window exit.
  - Added `GET /api/system/diagnostics`, `scripts/check_deps.py`, `scripts/install.ps1`, and `scripts/launch.ps1` (`-Mode web` or `-Mode desktop`).
- **Real-World 1080p / MKV Support:**
  - Instant `< 70 ms` import on 1–2 hour 10-bit HEVC MKVs and H.264 MP4s, native Windows file picker (`Browse…`), embedded SRT auto-extraction, dual-audio MKV streaming & export preservation, and scalable `opencv_mask_pipe` export.

## Installation & Quick Start (Windows)

```powershell
# 1. Install isolated Python 3.11 backend + React frontend (add -WithAsr for Faster-Whisper, -BuildDesktop for Tauri exe)
.\scripts\install.ps1

# 2. Launch in browser (manages local backend + frontend automatically)
.\scripts\launch.ps1 -Mode web

# Or launch the Tauri 2 desktop app
.\scripts\launch.ps1 -Mode desktop
```

## Honest Limitations in v0.4.0

- **Real-World Explicit Accuracy Unmeasured:** Synthetic tests validate pipeline mechanics, tracking, phase coverage, A/V sync, and zero-leak playback; they do **not** measure real-world explicit-content precision/recall. Use `veil.evaluation` on lawful user-supplied annotated media for formal evaluation.
- **Planned Categories:** Intimacy/kissing, graphic violence, and custom user categories remain explicitly labeled `Planned` (disabled in UI). `revealing_clothing` remains experimental.
- **Adaptive Refinement Limitation:** 2nd-pass refinement sharpens boundaries around detected/uncertain events but cannot discover isolated flashes missed entirely in Pass 1.
