# Veil v0.5.0 — Real-World Detection, Safe Playback & Native Desktop Release

**Release Date:** 2026-12-20  
**Tag:** `v0.5.0`

## What's New in v0.5.0

- **New Local GPU Detectors (`clip_context_vitb32`, OpenCLIP ViT-B/32 on RTX 4070 CUDA FP16):**
  - **Kissing** (`75%` precision / `100%` recall / `0.857` F1 on 21 real YouTube clips) and **Non-Explicit Intimacy** (`100%` precision) are now implemented, configurable categories in Studio, Profiles, and Settings.
  - **Multilingual Profanity (EN / FR / AR + Custom Dictionaries):** Accent-insensitive French and diacritic/alef-normalized Arabic profanity matching in subtitles and Faster-Whisper ASR (`100%` precision on English profanity clips), editable in Settings (`GET/PUT /api/settings/profanity`).
  - **False-Positive Calibration & Pass 2 Deduplication:** Fixed Pass 1 + Pass 2 event stacking and raised `NudeNetAdapter` explicit floor (`0.48`) + OpenCLIP contrastive margin (`0.032`).
- **Segmented Fail-Closed Strict Playback:**
  - Added `/api/media/{id}/strict-segment/{seg_idx}` (`0.356s` time-to-first-segment with background prefetch of `seg_idx + 1`) and HTTP `423 Locked` fail-closed enforcement (Watch mode locks fail-closed rather than ever falling back to unfiltered playback).
- **Refined Cinematic UI (Dark Ink & Lilac):**
  - **Library:** Search, scan-state filter, sort, resume watching progress bar, and batch scan unscanned media.
  - **Watch:** Fail-closed Strict Viewing Mode, optional filtered-event timeline, and live audio track switcher.
  - **Studio:** `1×/2×/4×` timeline zoom, uncertain-event filter, batch confirm/dismiss, collapsible technical details, and active `Kissing`/`Intimacy` viewing rules.
  - **Settings:** EN/FR/AR custom profanity dictionary editor, local cache storage monitor + Clear Cache, and GPU/VRAM diagnostics.
- **Compiled Native Tauri 2 Desktop Binary (`veil-desktop.exe`, 8.40 MB):**
  - Verified live launch, automatic Python backend startup, port-conflict handling (`8765–8799`), and clean backend termination on window close.

## Deliverables Archive
Full benchmark dataset, annotations, real filtered clips, detection/audio comparisons, before/after UI screenshots, and release reports are archived at `D:\Downloads\VEIL\`.
