# Veil Benchmarks

All measurements below were recorded on the target development machine using `scripts/run_benchmarks.py` and `pytest -v backend/tests/`.

## Environment
- **OS:** Windows (x64)
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB VRAM, driver 617.71, CUDA 12.2)
- **Python:** 3.11.15 (`uv` isolated `.venv`)
- **ONNX Runtime:** `onnxruntime==1.32.0` (`CPUExecutionProvider`)
- **ASR:** `faster-whisper==1.2.1` (lazy-loaded `tiny.en`, CPU `int8` fallback)
- **FFmpeg:** `N-120493-g9a32b86307-20250804` (`libx264`, `h264_nvenc`, `aac`)

## Stage-by-Stage Pipeline Performance (v0.2 Hardened)

### 1. Short Synthetic Clip (12.0s, 640×360 @ 30 fps, 2 visual + 1 dialogue event)

| Stage / Metric | v0.1 Baseline | v0.2 Hardened | Notes |
| --- | --- | --- | --- |
| FFprobe + SHA-256 fingerprint | 38.79 ms | **50.87 ms** | Deterministic head/mid/tail chunk fingerprint |
| PySceneDetect (`ContentDetector`) | 175.92 ms | **195.03 ms** | Exact cuts at `[4.0s, 8.0s]` |
| NudeNet 320n (`320n.onnx`, CPU) | 133.5 FPS | **123.87 FPS** (`8.07 ms/frame`) | 60 decoded frames, 0 false positives |
| Visual decode (4 fps sample) | — | **22.76 ms** | OpenCV `grab`/`retrieve` |
| Synthetic visual inference | — | **18.07 ms** | 4 fps sampling |
| Tracking + temporal merge | — | **0.81 ms** | Velocity-predicted IoU + interpolation |
| SQLite write | — | **22.08 ms** | WAL mode |
| Warm cache hit | 3.97 ms | **4.32 ms** | Keyed by `(fingerprint, detector_id, model_version, settings_hash)` |
| Filtered export (`libx264`) | 18.51 s | **0.352 s** | **52× faster** via single-pass `opencv_mask_pipe` |
| Filtered export (`h264_nvenc`) | — | **0.660 s** | Slower than `libx264` on short 360p clip due to NVENC init overhead |
| A/V sync drift (post-cut) | 16.99 ms | **17.98 ms** | `9.866s` actual vs `9.884s` expected |

### 2. Long Synthetic Clip (90.0s, 1280×720 @ 30 fps, 15 moving visual + 6 audio events)

| Stage / Metric | Measured Result | Notes |
| --- | --- | --- |
| Total events detected | **21** | 15 moving visual markers + 6 profanity cues |
| Decode (`2.0 fps` sampling) | **493.76 ms** | OpenCV frame grab/retrieve across 2,700 frames |
| Inference (synthetic visual) | **291.22 ms** | 180 sampled 720p frames |
| Tracking + temporal merge | **2.31 ms** | 15 moving tracks with linear interpolation |
| SQLite write | **23.41 ms** | 21 events + interpolated boxes |
| Filtered export (`opencv_mask_pipe`, `libx264`) | **9.06 s** | ~10× realtime for 90s 720p with 15 moving blurs + 6 mutes |
| Filtered export (`opencv_mask_pipe`, `h264_nvenc`) | **9.318 s** | No measurable gain over `libx264 veryfast` at 720p (CPU pipe bound); CPU default retained |
| A/V sync drift | **5.0 ms** | Across full 90s 720p export |

## Quality, Coverage & Evaluation Protocol

> [!IMPORTANT]
> **Synthetic Pipeline Verification vs. Real-World Detection Accuracy**
> Automated tests in `backend/tests/test_pipeline.py` and `backend/tests/test_hardening.py` measure pipeline reliability on **lawful, non-explicit synthetic fixtures**. Real-world labeled detection accuracy (precision/recall on explicit imagery) is explicitly marked **`unmeasured`** until evaluated against user-supplied local annotated material via `veil.evaluation.evaluate_predictions_against_annotations`.

| Check | Scope | Result |
| --- | --- | --- |
| NudeNet 320n negative smoke test | 60 non-explicit synthetic frames | **0 false positives** (`123.87 FPS` CPU) |
| Real-world explicit precision / recall / F1 | Labeled explicit dataset | **Unmeasured** (no explicit datasets scraped or collected) |
| Synthetic temporal recall & coverage | Moving + static markers | **100% recall**, **≥ 95% temporal coverage** |
| Opaque visual mask suppression (`cover_region`) | Moving synthetic marker | **≥ 98% magenta pixel suppression** |
| Audio muting (`mute_audio`) & bleep (`bleep_audio`) | 440 Hz stereo + dual-stream audio | Muted RMS `< 0.01`, bleep RMS `> 0.05` across all audio streams |
| Subtitle redaction & post-cut remapping | Multi-cue `.srt` across cuts | Skipped cues dropped; post-cut cues shifted within `< 50 ms` |
| Original file immutability | Source MP4 SHA-256 | Unchanged before/after all exports |
| Live UI end-to-end smoke test (5 views) | `127.0.0.1:5173` + `127.0.0.1:8765` | **9/9 steps passed**, 0 JS console errors, 0 HTTP 4xx/5xx errors; live export `0.576s`, `10 ms` A/V drift |
