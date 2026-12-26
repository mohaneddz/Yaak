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


## v0.8.0 Completed Milestones (2026-12-21)
- [x] Honest benchmark audit (`v0.6`/`v0.7`) & real-world rendered whole-person pixel coverage validation (`93.6%–97.9%`)
- [x] Wired selective `SSDLite` whole-person localization + close-up fallback + multi-region person unification + pre-onset backward velocity projection
- [x] Single-pass shared NVDEC visual decode + concurrent parallel audio execution (`17.23× RT` all-detectors 128.2-min 1080p movie, `675 MB` peak VRAM)
- [x] Canonical multimodal evidence fusion (`fusion.py`) + 4 built-in profiles (`Balanced`, `Strict`, `Maximum`, `Custom`) + `Adaptive` mode + scene-level Studio review
- [x] Non-verbal audio positive-recall validation & bug fixes (`1.000` precision, `0.500` recall, `0.0 FP/hr`) + Whisper profanity regression recovery (`0.9167` F1 `base`, `1.000` F1 `small`)


## v0.8.1 Completed Milestones (2026-12-21)
- [x] Persistent person-centric semantic tracking (`BoT-SORT + Optical-Flow CMC + HSV Re-ID + Bidirectional RTS`) verified across 23 real-world clips (`07_swimwear_beach.mp4` gap `4.55 s → 0.04 s`)
- [x] Decoupled Policy schema (Visual Target × Visual Method + independent Audio & Subtitle actions + spatial/blur/temporal controls + lossless legacy migration + live & export pixelation)
- [x] Wider resizable/collapsible Studio sidebar with dedicated `Rules` & `Event Review` tabs and expandable category rule cards
- [x] Library right-click menus, batch selection, prune-missing, clear-library, clear-history, and distinct Numpad-driven Timeline Zoom vs Playback Speed steppers
- [x] **v0.9.0:** Application-wide strict Veil lavender/muted-purple/dark-ink palette audit & responsive verification (`1440×900` and `1100×720`)
- [x] **v0.9.0:** Context-sensitive Profiles & Viewing Rules with single-line profile CRUD header, `Ctrl+S` save, and built-in preset protection
- [x] **v0.9.0:** Persisted `Use cached` toggle, explicit versioned cache keys, manual-edit-preserving cache clear, and real instrumented stage/ETA progress
- [x] **v0.9.0:** 3-mode Viewing Protection (`Unfiltered preview`, `Screen current frame` exact-PTS, `Protected playback` async lookahead with seek reprioritization)
- [x] **v0.10.0:** Hierarchical scene intelligence (`sexual_activity` persistence across dropouts, `conservative_scene_protection` profile toggle, 0 false promotions on benign controls)
- [x] **v0.10.0:** Asymmetric mask smoothing (immediate expansion, slow contraction), selective COCO 17-keypoint pose fallback, and `6–12 FPS` boundary refinement
- [x] **v0.10.0:** Unified canonical mask composition across manifest, FFmpeg renderer, and live WebView player + speed-compensated `1×–4×` playback sync + borderless watching
- [x] **v0.10.1:** Selective pose-conditioned body-relative propagation for lateral, rear, and cropped viewpoints (`100%` lateral/cropped recall with Sexual Activity & Suggestive disabled)
- [x] **v1.0.0 (Yaak):** Standalone Windows NSIS installer (`Yaak_1.0.0_x64-setup.exe`), bundled backend resources, 10-item one-by-one remote dependency self-installer (`deps.rs` + `DependencyManager.tsx`), clean-room verification, and GitHub Release
- [x] **v1.1.0 (Yaak):** SVG film-grain texture & custom geometric SVG empty-state art, batched CUDA FP16 person tracking + idle VRAM release, Gaussian-feathered blur/pixelate masks, 403-term expanded Darija/multilingual profanity dictionary, and in-app allowlist + dictionary inspector
