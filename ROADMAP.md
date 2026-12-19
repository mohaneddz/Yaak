# Veil Roadmap

## Phase 1: Baseline Foundation (Completed)
- [x] Repository setup, isolated Python 3.11 venv (`uv`) and React/Vite frontend.
- [x] Core architecture & planning documentation (`PROJECT.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`).
- [x] Local video ingestion, FFprobe metadata, deterministic fingerprinting, and SQLite event/cache database.
- [x] Modular detector interface + NudeNet 3.4.2 (`320n.onnx`) visual adapter + subtitle profanity detector + synthetic test-marker detector.
- [x] Policy engine, non-destructive `EditManifest`, and filtered FFmpeg export.

## Phase 2: Reliability Hardening, Speech Pipeline, 1080p/MKV Performance & Cinematic UI (Completed)
- [x] Temporal censorship reliability: 1-to-1 overlapping region tracking, velocity prediction, configurable padding & margins, file-boundary clamping, uncertainty flags, opaque masking (`cover_region`, `cover_frame`), and analyzed vs. unanalyzed coverage tracking.
- [x] Optional lazy-loaded Faster-Whisper ASR adapter (`tiny.en`, CPU `int8` fallback, word timestamps, companion SRT, explicit ASR vs. classification uncertainty attribution).
- [x] Scalable single-pass `opencv_mask_pipe` + FFmpeg `-filter_complex_script` export (`52×` faster on 12s clip; `9.06s` on 90s 720p, `5.0 ms` A/V drift), multi-audio stream preservation, job cancellation, and local API security hardening.
- [x] Instant `< 70 ms` import for 1–2 hour 1080p 10-bit HEVC MKVs, native Windows file picker, embedded SRT auto-extraction, on-the-fly MKV/HEVC/EAC3 live streaming with multi-audio track switching, and `80×` realtime CUDA FFmpeg analysis pipe with batched NudeNet.
- [x] Experimental full-decode vs. `skip_frame noref` study, configurable **Fast / Balanced / Thorough** modes with adaptive full-decode edge refinement, and zero-leak 60 Hz filtered playback curtains.
- [x] Cinematic dark-ink & lilac 5-view frontend (Library, Watch, Studio, Profiles, Settings) with live browser verification and 9/9 regression tests.

## Phase 3: Tauri 2 Desktop Packaging & Real-World Evaluation
- [ ] Wrap React frontend and Python FastAPI sidecar in Tauri 2 (`src-tauri/`) with native file picker dialogs and per-session loopback token auth.
- [ ] Evaluate NudeNet 320n (and candidate 640m / replacement models) on user-supplied lawful annotated evaluation material.
- [ ] Optional WebAudio live bleep synthesis in Watch mode and optical-flow/ByteTrack tracker upgrade for extreme camera motion.

## Phase 4: Additional Validated Categories & Research
- [ ] Independently evaluate and validate dedicated detectors for graphic violence and intimacy/kissing.
- [ ] Custom user category adapter (zero-shot / custom ONNX).
- [ ] Research module: contextual scene classification and narrative relevance scoring (explicitly experimental).
