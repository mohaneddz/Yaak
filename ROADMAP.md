# Veil Roadmap

## Phase 1: Baseline Foundation (Current Mission)
- [x] Repository setup, isolated Python 3.11 venv (`uv`) and React/Vite frontend.
- [x] Core architecture & planning documentation (`PROJECT.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`).
- [ ] Local video ingestion, FFprobe metadata, deterministic fingerprinting, and SQLite event/cache database.
- [ ] Modular detector interface + NudeNet 3.4.2 (`320n.onnx`) visual adapter + subtitle profanity detector + synthetic test-marker detector.
- [ ] PySceneDetect scene boundaries, baseline IoU/interpolated tracker, and temporal event merger.
- [ ] Policy engine supporting all 9 action modes and non-destructive `EditManifest` compilation.
- [ ] Filtered export engine (visual blur/cover/obscure, audio mute/bleep, interval skip with A/V sync, subtitle redaction & timestamp remapping).
- [ ] Interactive React timeline, safe-by-default preview, event review workflow, policy editor, and export UI.
- [ ] Lawful synthetic fixture test suite, A/V sync verification, and initial `BENCHMARKS.md` + `PROGRESS.md`.

## Phase 2: Audio ASR & Real-World Detector Validation
- [ ] Integrate Faster-Whisper (`large-v3-turbo` / `small.en` int8/fp16) for word-level timestamped profanity detection when subtitles are absent.
- [ ] GPU acceleration benchmarking on RTX 4070 (`onnxruntime-gpu` CUDAExecutionProvider vs CPUExecutionProvider) with VRAM profiling.
- [ ] Curated, lawful evaluation benchmarks measuring precision, recall, F1, temporal IoU, and tracking stability.
- [ ] Optical-flow / CSRT / ByteTrack upgrade over the baseline IoU linear tracker for fast camera motion.

## Phase 3: Tauri 2 Desktop Packaging & Playback
- [ ] Wrap React frontend and Python FastAPI sidecar in Tauri 2 (`src-tauri/`).
- [ ] Native file picker dialogs, drag-and-drop ingestion, and per-session loopback authentication.
- [ ] Real-time filtered playback player (live CSS/canvas blur overlay, WebAudio mute/bleep, and auto-skip during playback without needing an export).

## Phase 4: Additional Validated Categories & Research
- [ ] Evaluate and validate dedicated adapters for graphic violence / blood and kissing / romantic scenes independently.
- [ ] Custom user category adapter (e.g., CLIP / zero-shot or user-supplied ONNX models).
- [ ] Research module: contextual scene classification and narrative relevance scoring (explicitly experimental).
