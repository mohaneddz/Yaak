# Veil Benchmarks

All measurements below were recorded on the target development machine using `scripts/run_benchmarks.py` and `pytest -v backend/tests/test_pipeline.py`.

## Environment
- **OS:** Windows (x64)
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB VRAM, driver 617.71, CUDA 12.2 installed)
- **Python:** 3.11.15 (`uv` isolated `.venv`)
- **ONNX Runtime:** `onnxruntime==1.32.0` (`CPUExecutionProvider` active in baseline; `onnxruntime-gpu` CUDA benchmark planned for Phase 2)
- **FFmpeg:** `N-120493-g9a32b86307-20250804` (`libx264` + `aac`)
- **Synthetic Fixture:** 12.0s, 640×360 @ 30 fps H.264, 48 kHz stereo AAC audio, 3 scenes (cuts at 4.0s and 8.0s), 1 moving magenta marker (1.0–3.0s), 1 static magenta marker (5.0–7.0s), 4-cue `.srt` subtitle file.

## Measured Performance (Baseline v0.1)

| Stage / Metric | Measured Result | Notes |
| --- | --- | --- |
| FFprobe + SHA-256 fingerprint | **38.79 ms** | Deterministic head/mid/tail chunk fingerprint |
| PySceneDetect (`ContentDetector`) | **175.92 ms** | Detected exact cuts at `[4.0s, 8.0s]` on 12s clip |
| NudeNet 320n (`320n.onnx`, CPU) | **133.5 FPS** (`7.49 ms/frame`) | 60 decoded 640×360 frames on `CPUExecutionProvider` |
| Synthetic visual + subtitle analysis (cold) | **48.49 ms** | 4 fps visual sampling + `pysubs2` lexicon scan |
| Cached analysis re-run (warm SQLite hit) | **3.97 ms** | Keyed by `(fingerprint, detector_id, model_version, settings_hash)` |
| Combined filtered export (`blur_region` + `mute_audio` + `skip_interval`) | **18.51 s** | 12.0s input -> 10.03s output; CPU `libx264 veryfast` + chained FFmpeg `split/crop/boxblur/overlay` |
| Expected vs actual video duration (post-cut) | **10.034 s** vs **10.033 s** | 1 ms delta |
| Audio/Video sync drift (post-cut) | **16.99 ms** | `video=10.033s`, `audio=10.050s` (well within perceptual threshold) |

## Quality & Verification Distinction

> [!IMPORTANT]
> **Synthetic Pipeline Verification vs. Real Detector Validation**
> The tests in `backend/tests/test_pipeline.py` validate ingestion, caching, tracking, temporal merging, visual masking, audio muting, interval skipping, A/V sync, and subtitle remapping using **lawful, non-explicit synthetic fixtures**. They do **not** constitute labeled precision/recall validation of NudeNet on real-world explicit imagery.

| Check | Scope | Result |
| --- | --- | --- |
| NudeNet 320n adapter smoke test (non-explicit synthetic frames) | Real ONNX model inference | **0 false positives** across 60 synthetic frames |
| NudeNet labeled explicit precision / recall / F1 | Real-world labeled dataset | **Not yet evaluated** (requires lawful labeled evaluation set in Phase 2) |
| Moving region tracking + `blur_region` masking | Synthetic moving marker (1–3s) | Tracked with linear interpolation (`>= 5` boxes), masked cleanly |
| Audio muting verification (`mute_audio`) | 440 Hz tone during 3.2–4.2s | Audible RMS > 0.05 vs muted RMS < 0.01 |
| Subtitle redaction & post-cut timestamp remapping | 4-cue `.srt` across ~2.0s skip | Skipped cue dropped; post-cut cue shifted within < 50 ms of exact cut length |
| Original file immutability | Source MP4 SHA-256 | Unchanged before/after full pipeline |

## Observed Bottlenecks
1. **Chained FFmpeg `blur_region` filtergraph (`18.51s` for 12s 360p clip):** Each piecewise tracked box adds a `split -> crop -> boxblur -> overlay` stage in FFmpeg. On longer videos or 1080p/4K inputs, this will scale poorly. Planned optimization: coalesce stationary/slow boxes, use NVENC (`h264_nvenc`) on RTX 4070, or render dynamic region masks in a single-pass OpenCV/FFmpeg pipe.
2. **CPU-only ONNX Runtime in baseline:** `nudenet==3.4.2` installs CPU `onnxruntime`. While 133.5 FPS on CPU is already fast for 2–4 FPS sampling, switching to `onnxruntime-gpu` (CUDAExecutionProvider) will be benchmarked when heavier models (e.g., 640m, violence, or Whisper) are added.
