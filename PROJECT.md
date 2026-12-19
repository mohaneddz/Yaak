# Veil

**Status:** Baseline v0.1 (Local Web + Python Backend; Tauri 2 Desktop Packaging Planned)

## Vision

Veil is a local-first, configurable AI media censorship and content-filtering system. It allows users to ingest local video files, run modular detection passes to identify unwanted content, review timestamped events on an interactive timeline, define granular per-category policies, preview edits safely, and export a filtered copy without ever modifying the original media.

## Core Principles

1. **Strict Separation of Detection and Policy**
   ```
   Media -> Analysis -> Timestamped Events -> User Policy -> Playback or Export
   ```
   Detector models only emit structured, timestamped evidence (category, interval, confidence, optional tracked bounding boxes, source model, metadata). Censorship decisions are never hard-coded inside detectors.

2. **100% Local-First & Privacy-Preserving**
   - All media, thumbnails, analysis caches, and exports stay on the user's machine.
   - The FastAPI backend binds strictly to `127.0.0.1` (loopback only).
   - Original source files are never modified; all edits are driven by a non-destructive edit manifest.
   - Safe thumbnails are generated with heavy blur/redaction for flagged intervals; sensitive previews are hidden by default.
   - No cloud frame uploads, no protected streaming service integration, no unauthorized media acquisition.

3. **Incremental, Honest Capability Rollout**
   Content categories are introduced and validated individually. Unsupported categories are never claimed to work.

   | Category | Status | Mechanism |
   | --- | --- | --- |
   | Nudity (`nudity_explicit`, `nudity_partial`) | **Implemented (Baseline)** | NudeNet 3.4.2 (`320n.onnx`, MIT) visual detector adapter |
   | Profanity (`profanity`) | **Implemented (Baseline)** | Subtitle parser (`pysubs2`: SRT/VTT/ASS) + configurable word/phrase matcher; Faster-Whisper ASR adapter scaffolded as optional |
   | Synthetic / Test Marker (`test_marker`) | **Implemented (Verification)** | Deterministic color/shape detector for lawful synthetic pipeline tests |
   | Revealing Clothing | **Experimental / Partial** | NudeNet `*_COVERED` / `BELLY_EXPOSED` classes mapped with explicit experimental flag |
   | Kissing / Romantic | **Planned** | Requires dedicated action/interaction detector |
   | Sexual Content (Contextual) | **Planned** | Requires multi-frame / temporal action classifier |
   | Graphic Violence / Gore | **Planned** | Requires dedicated validated violence/blood detector |
   | Custom User Categories | **Planned** | Zero-shot / CLIP / custom ONNX adapter plug-in |
   | Narrative Relevance & Contextual Scene Classification | **Research (Future)** | Explicitly deferred; not treated as a solved problem |

## Hardware & Platform Target

- **Primary OS:** Windows 11 (x64)
- **Target GPU:** NVIDIA RTX 4070 (8 GB VRAM) with automatic CPU fallback via ONNX Runtime
- **Runtime Stack:** Python 3.11 (FastAPI, OpenCV, FFmpeg, SQLite, ONNX Runtime, PySceneDetect, pysubs2, optional Faster-Whisper) + React 19 / TypeScript / Vite (independent frontend, Tauri 2 desktop shell planned for packaging phase)

## Non-Goals

- Bypassing DRM or integrating with protected streaming platforms.
- Automatic unreviewed deletion or overwriting of original files.
- Treating narrative/contextual understanding as a solved problem in v0.1.
