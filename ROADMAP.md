# Veil Roadmap

## Phase 1: Baseline Foundation (Completed)
- [x] Repository setup, isolated Python 3.11 venv (`uv`) and React/Vite frontend.
- [x] Core architecture & planning documentation (`PROJECT.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`).
- [x] Local video ingestion, FFprobe metadata, deterministic fingerprinting, and SQLite event/cache database.
- [x] Modular detector interface + NudeNet 3.4.2 (`320n.onnx`) visual adapter + subtitle profanity detector + synthetic test-marker detector.
- [x] PySceneDetect scene boundaries, baseline IoU/interpolated tracker, and temporal event merger.
- [x] Policy engine and non-destructive `EditManifest` compilation + filtered FFmpeg export.

## Phase 2: Hardening, Speech Pipeline, Profiling & Cinematic UI (Completed)
- [x] Temporal censorship reliability: 1-to-1 overlapping region tracking, velocity-predicted matching, configurable margins & padding, file-boundary clamping, uncertainty flags, opaque full-frame/region masking, and analyzed vs. unanalyzed coverage tracking.
- [x] Optional lazy-loaded Faster-Whisper ASR adapter (`tiny.en`, CPU `int8` fallback, word timestamps, companion SRT, explicit ASR vs. classification uncertainty attribution).
- [x] Scalable single-pass OpenCV masked pipe + FFmpeg `-filter_complex_script` renderer (`52×` faster on 12s clip; `9.06s` on 90s 720p with 15 moving masks, `5.0 ms` A/V drift), multi-audio stream preservation, job cancellation, and local API security hardening.
- [x] Expanded synthetic regression suite (`test_hardening.py`) + honest per-category evaluation harness (`veil/evaluation.py`).
- [x] Cinematic dark-ink & lilac 5-view frontend redesign (Library, Watch, Studio, Profiles, Settings) with live end-to-end browser verification.

## Phase 3: Tauri 2 Desktop Packaging & Real-World Validation
- [ ] Wrap React frontend and Python FastAPI sidecar in Tauri 2 (`src-tauri/`) with native file picker dialogs and per-session loopback token auth.
- [ ] Evaluate NudeNet 320n (and candidate 640m / replacement models) on user-supplied lawful annotated evaluation material.
- [ ] Optional WebAudio live bleep synthesis in Watch mode and optical-flow/ByteTrack tracker upgrade for extreme camera motion.

## Phase 4: Additional Validated Categories & Research
- [ ] Independently evaluate and validate dedicated detectors for graphic violence and intimacy/kissing.
- [ ] Custom user category adapter (zero-shot / custom ONNX).
- [ ] Research module: contextual scene classification and narrative relevance scoring (explicitly experimental).
