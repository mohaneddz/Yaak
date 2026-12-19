# Veil Progress & Known Limitations

## Completed (Baseline v0.1)

- **Environment & Repository:** Initialized `D:\Programming\Desktop\Tauri\Personal\Veil` with isolated Python 3.11.15 venv (`uv`) and React 19 / TypeScript / Vite frontend (`frontend/`).
- **Documentation:** Authored `PROJECT.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`, `BENCHMARKS.md`, and `PROGRESS.md`.
- **Media Ingestion & Database:** Implemented FFprobe metadata extraction, deterministic chunked SHA-256 fingerprinting, PySceneDetect scene boundary detection, safe-by-default blurred thumbnail/preview extraction, and SQLite storage (WAL mode) with analysis caching keyed by `(fingerprint, detector_id, model_version, settings_hash)`.
- **Detectors:**
  - `nudenet_320n`: Real ONNX Runtime adapter wrapping NudeNet 3.4.2 (`320n.onnx`, MIT license) with configurable confidence threshold, NMS, and provider selection (fixing upstream's hardcoded thresholds and commented-out providers).
  - `subtitle_profanity`: `pysubs2`-based SRT/VTT/ASS/SSA profanity matcher with configurable lexicon.
  - `synthetic_marker`: Deterministic HSV magenta-block detector strictly for lawful synthetic pipeline tests.
- **Tracking & Temporal Merging:** Baseline greedy IoU + center-proximity tracker with linear bounding-box interpolation and scene-boundary-aware temporal event merging.
- **Policy & Non-Destructive Export:** All 9 policy actions (`ignore`, `blur_region`, `cover_region`, `obscure_frame`, `mute_audio`, `bleep_audio`, `replace_subtitle`, `skip_interval`, `manual_review`) compile into a deterministic `EditManifest` JSON without touching original files. FFmpeg renderer executes visual masking, audio mute/bleep, and `trim`/`atrim`/`concat` interval skipping with verified A/V sync (`16.99 ms` drift) and post-cut subtitle timestamp remapping.
- **Interactive React UI:** Built media ingest bar, safe-by-default preview with explicit reveal toggle, interactive multi-lane timeline (scene cuts, events, skipped intervals), event review table (confirm/reject), live policy editor, and export panel. Frontend compiles cleanly (`tsc -b && vite build`).
- **Automated Verification:** End-to-end `pytest` suite (`backend/tests/test_pipeline.py`) passes on lawful synthetic fixtures + NudeNet adapter smoke test.

## Unresolved Limitations & Open Work

1. **No Labeled Real-World Precision/Recall Yet:** NudeNet 320n has only been smoke-tested on non-explicit synthetic frames (0 false positives, 133.5 FPS CPU). Formal precision/recall evaluation requires a lawful labeled evaluation set.
2. **Unsupported Categories Remain Planned:** Kissing, contextual sexual content, graphic violence, and custom user categories are **not implemented** and are explicitly labeled `planned` in the API and UI. `revealing_clothing` (NudeNet covered/belly classes) is experimental.
3. **Audio ASR Profanity (Faster-Whisper) Not Yet Wired:** Profanity detection currently requires an external `.srt`/`.vtt`/`.ass` subtitle file. Faster-Whisper word-timestamp ASR is scoped for Phase 2.
4. **FFmpeg `blur_region` Scaling:** Piecewise `split/crop/boxblur/overlay` chains took `18.51s` on a 12s 360p clip. Longer/higher-res videos will need box coalescing, NVENC encoding, or a single-pass masked frame pipeline.
5. **Tauri 2 Desktop Packaging Pending:** React and Python apps are intentionally developed and verified independently first; Tauri 2 sidecar bundling and live filtered playback are scheduled for Phase 3.
6. **GPU Execution Provider:** Baseline uses `onnxruntime` CPUExecutionProvider (`133.5 FPS` on NudeNet 320n). `onnxruntime-gpu` (CUDA 12.2 on RTX 4070) has not yet been benchmarked.
