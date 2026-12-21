# Veil Roadmap

## Phase 1: Baseline Foundation (Completed — v0.1)
- [x] Isolated Python 3.11 venv (`uv`) + React/Vite frontend, FFprobe ingestion, SHA-256 fingerprinting, SQLite cache, NudeNet 320n + subtitle profanity adapters, policy manifest, and FFmpeg export.

## Phase 2: Hardening, Speech Pipeline, 1080p/MKV Performance & Cinematic UI (Completed — v0.2–v0.3)
- [x] Temporal reliability (1-to-1 overlapping region tracking, velocity prediction, margins, boundary clamping, uncertainty routing, opaque masking, coverage reporting).
- [x] Optional lazy-loaded Faster-Whisper ASR adapter separating ASR vs. classification uncertainty.
- [x] Instant `< 70 ms` 1080p/MKV import, native Windows file picker, `80×` CUDA FFmpeg pipe, batched NudeNet, embedded SRT auto-extraction, multi-audio MKV streaming, and `52×` faster `opencv_mask_pipe` export.
- [x] Cinematic dark-ink & lilac 5-view frontend (Library, Watch, Studio, Profiles, Settings).

## Phase 3: First Practical Desktop Release (Completed — v0.4.0)
- [x] Promote `Thorough` to default + add `High-Frequency (4 fps)` mode + phase-offset short-flash study.
- [x] Pre-rendered, manifest-hashed **Strict Viewing Mode** cache + Live Overlay leak audit (seek, buffer, fullscreen, track switch, policy change).
- [x] Honest scan-provenance coverage indicators (`coverage_summary`).
- [x] Tauri 2 desktop shell (`src-tauri/`) with managed local Python backend lifecycle, `GET /api/system/diagnostics`, `scripts/install.ps1`, `scripts/launch.ps1`, `RELEASE.md`, and `v0.4.0` Git tag.

## Phase 4: Real-World Evaluation & Additional Validated Categories (Future)
- [ ] Evaluate NudeNet 320n / candidate replacement models on user-supplied lawful annotated evaluation material.
- [ ] Independently evaluate and validate dedicated detectors for graphic violence and intimacy/kissing.
- [ ] Custom user category adapter (zero-shot / custom ONNX) and optional contextual scene classification research.


## v0.7.0 Completed Milestones (2026-12-21)
- [x] Persistent bidirectional ByteTrack-Kalman + RTS tracking with motion-aware mask expansion and shot-cut termination
- [x] Person-centered whole-person coverage (`blur_person`, `cover_person`) with bystander preservation
- [x] Hierarchical shot-aware semantic temporal classification (`MobileCLIP2-S0/S2`) & distinct categories (`sexual_activity`, `suggestive_scene`, `inappropriate_audio`)
- [x] Non-verbal acoustic censorship engine (AudioSet-527 AST) with audio-visual context fusion
- [x] `Every Frame` screening mode + `requestVideoFrameCallback()` smooth interpolated live playback
