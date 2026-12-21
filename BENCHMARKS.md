# Veil Benchmarks

All measurements below were recorded on the target development machine using `scripts/experiment_decode_modes.py`, `scripts/benchmark_real_1080p.py`, `scripts/run_benchmarks.py`, and `pytest -v backend/tests/`.

## Environment
- **OS:** Windows (x64)
- **GPU:** NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB VRAM, driver 617.71, CUDA 12.2, NVDEC hardware decode)
- **Python:** 3.11.15 (`uv` isolated `.venv`)
- **ONNX Runtime:** `onnxruntime==1.32.0` (`CPUExecutionProvider`, batched `batch_size=16`)
- **ASR:** `faster-whisper==1.2.1` (lazy-loaded `tiny.en`, CPU `int8` fallback)
- **FFmpeg:** `N-120493-g9a32b86307-20250804` (`cuda`/`scale_cuda`, `libx264`, `h264_nvenc`, `aac`)

---

## 1. Full Decode vs. `-skip_frame noref` & Adaptive Refinement Experiment

Measured on a lawful 34.0s `1280×720 @ 24 fps` **10-bit HEVC (`bframes=4`) MKV** with 8 ground-truth annotations (ranging from `0.30s` short flashes to `3.0s` moving spans and a scene-cut-adjacent event at `16.0s`) via `scripts/experiment_decode_modes.py`.

| Sample FPS | Decode Mode | Elapsed | Recall (TP/8) | Missed (FN) | Temporal Coverage | Mean IoU | Boundary MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 FPS | Full decode | 289.8 ms | 37.5% (3/8) | 5 | 55.1% | 0.583 | 666.7 ms |
| 0.5 FPS | `skip_frame noref` | 150.9 ms | 37.5% (3/8) | 5 | 55.1% | 0.583 | 666.7 ms |
| 1.0 FPS | Full decode | 285.2 ms | 87.5% (7/8) | 1 | 91.7% | 0.724 | 250.0 ms |
| 1.0 FPS | `skip_frame noref` | 156.5 ms | 87.5% (7/8) | 1 | 91.7% | 0.724 | 250.0 ms |
| **2.0 FPS** | **Full decode** | 281.6 ms | **100.0% (8/8)** | **0** | **100.0%** | **0.888** | **37.5 ms** |
| 2.0 FPS | `skip_frame noref` | 159.1 ms | 87.5% (7/8) | 1 (`0.30s` flash) | 97.3% | 0.929 | 28.6 ms |
| 4.0 FPS | Full decode | 295.9 ms | 100.0% (8/8) | 0 | 98.2% | 0.876 | 39.1 ms |
| 4.0 FPS | `skip_frame noref` | 183.8 ms | 100.0% (8/8) | 0 | 98.2% | 0.876 | 39.1 ms |

### Adaptive 2nd-Pass Refinement (`1.5 FPS noref` Pass 1 → `4.0 FPS full decode` Pass 2 around detections & scene cuts)
- **Boundary MAE:** improved **2.3×** (`188.8 ms` → **`82.6 ms`**)
- **Mean IoU:** improved from `0.743` → **`0.861`**
- **Temporal Coverage:** improved from `85.3%` → **`92.2%`**
- **Recall:** unchanged (`75.0%` → `75.0%`)

### Sampling-Phase Offset Study (`scripts/experiment_phase_offsets.py`)

Testing 3 short flashes (`250 ms` and `400 ms`) across 5 sampling-phase offsets (`0.0s, 0.1s, 0.2s, 0.3s, 0.4s`) on 10-bit HEVC (`bframes=4`) MKVs demonstrates why aligned synthetic recall (`8/8`) **must not** be generalized to real-world detection accuracy:

| Flash Duration | Mode | Mean Recall | Worst-Phase Recall | Mean Temporal Coverage | Worst-Phase Missed (of 3) |
| --- | --- | --- | --- | --- | --- |
| `250 ms` | Fast (`1 fps noref`) | 60.0% | **0.0%** | 60.0% | 3 / 3 |
| `250 ms` | Thorough (`2 fps full`) | 60.0% | **0.0%** | 60.0% | 3 / 3 |
| **`250 ms`** | **High-Freq (`4 fps full`)** | **100.0%** | **100.0%** | **88.0%** | **0 / 3** |
| `400 ms` | Fast (`1 fps noref`) | 80.0% | **0.0%** | 80.0% | 3 / 3 |
| `400 ms` | Thorough (`2 fps full`) | 80.0% | **0.0%** | 70.0% | 3 / 3 |
| **`400 ms`** | **High-Freq (`4 fps full`)** | **100.0%** | **100.0%** | **92.5%** | **0 / 3** |

> [!IMPORTANT]
> **Honest Limitation of Sampled Detection & Adaptive Refinement**
> At `2.0 FPS` (`500 ms` grid), a `250–400 ms` flash can fall entirely between two sampled timestamps in the worst phase (`0%` recall). **High-Frequency (`4.0 FPS` full decode)** eliminates this blind spot for `>= 250 ms` events at ~2× compute cost. Adaptive 2nd-pass refinement sharpens detected events but cannot discover isolated flashes missed in Pass 1.

---

## 2. Real-World 1080p Media Throughput (Import + Complete Analysis Pipeline)

### Instant Import Latency (`POST /api/media/ingest`)

| Real Local Media | Duration / Format | Ingest Latency | Embedded Metadata |
| --- | --- | --- | --- |
| `The.Uprising.2026...10Bit.DDP5.1.x265.mkv` | 128.2 min, 1080p 10-bit HEVC + EAC3 | **66.1 ms** | 3 embedded SRT tracks |
| `Better.Call.Saul.S01E01...mp4` | 53.2 min, 1080p H.264 + AAC | **65.2 ms** | Browser-native MP4 |
| `Dark.S02E01.Anfänge...10bit.x265.mkv` | 53.9 min, 1080p 10-bit HEVC + Dual Audio | **59.8 ms** | 2 audio tracks, 26 embedded SRT tracks |

### Complete Analysis Pipeline Breakdown (`scripts/benchmark_real_1080p.py`, 180s slice with real batched NudeNet 320n + CUDA decode + tracking + SQLite writes)

| Media & Mode | Backend | Decode | NudeNet Inference | Track/Merge | DB Write | Slice Total | Speed vs. RT | Est. Full Episode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Dark (1080p 10-bit HEVC MKV, 53.9m)** — `Fast` (1 fps, `noref`) | `ffmpeg_cuda_noref` | 582 ms | 1,518 ms | 0.69 ms | 24.0 ms | **2.14 s** | **84.1×** | **~38.5 s** |
| **Dark (1080p 10-bit HEVC MKV, 53.9m)** — `Balanced` (2 fps, `noref`) | `ffmpeg_cuda_noref` | 352 ms | 2,912 ms | 0.91 ms | 26.4 ms | **3.31 s** | **54.3×** | **~59.6 s** |
| **Dark (1080p 10-bit HEVC MKV, 53.9m)** — `Thorough` (2 fps, **full**) | `ffmpeg_cuda_full` | 410 ms | 2,979 ms | 0.97 ms | 48.7 ms | **3.46 s** | **52.0×** | **~62.2 s** |
| **Dark (1080p 10-bit HEVC MKV, 53.9m)** — `High-Freq` (4 fps, **full**) | `ffmpeg_cuda_full` | 568 ms | 5,997 ms | — | — | **6.60 s** | **27.3×** | **~118.6 s** |
| **Better Call Saul (1080p H.264 MP4, 53.2m)** — `Fast` (1 fps, `noref`) | `ffmpeg_cuda_noref` | 1,399 ms | 1,380 ms | 0.50 ms | 22.4 ms | **2.82 s** | **63.9×** | **~49.9 s** |
| **Better Call Saul (1080p H.264 MP4, 53.2m)** — `Balanced` (2 fps, `noref`) | `ffmpeg_cuda_noref` | 412 ms | 2,828 ms | 0.72 ms | 21.5 ms | **3.29 s** | **54.7×** | **~58.3 s** |
| **Better Call Saul (1080p H.264 MP4, 53.2m)** — `Thorough` (2 fps, **full**) | `ffmpeg_cuda_full` | 2,124 ms | 2,765 ms | 0.77 ms | 21.9 ms | **4.94 s** | **36.5×** | **~87.5 s** |

- **Embedded MKV SRT Extraction & Profanity Scan (full 54-min episode):** `673.8 ms` extract + `13.1 ms` profanity scan (7 events found automatically with no external `.srt`).
- **Key Resource Trade-Off Finding:** On the RTX 4070 with NVDEC (`ffmpeg_cuda_full`), HEVC 10-bit decoding runs largely in parallel with CPU batched NudeNet inference (`~8 ms/frame`), so `Thorough` (full decode) costs only **~4% more wall time** than `Balanced` (`62.2s` vs `59.6s` on a 54-min 10-bit HEVC episode) while eliminating all B-frame blind spots! On H.264 MP4 or CPU-only machines, `skip_frame noref` yields a larger decode speedup (~1.5×–3.8×).

---

## 3. Filtered Export & A/V Synchronization (`scripts/run_benchmarks.py`)

| Clip | Render Mode | Visual/Audio Ops | CPU (`libx264`) | GPU (`h264_nvenc`) | A/V Sync Drift |
| --- | --- | --- | --- | --- | --- |
| 12s 360p synthetic (`v0.1` chained FFmpeg) | `ffmpeg_filtergraph` | 1 blur + 1 mute + 1 skip | 18.51 s | — | 16.99 ms |
| 12s 360p synthetic (`v0.2` mask pipe) | `opencv_mask_pipe` | 1 blur + 1 mute + 1 skip | **0.352 s** (**52× faster**) | 0.660 s | **17.98 ms** |
| 90s 720p synthetic (long clip) | `opencv_mask_pipe` | 15 moving blurs + 6 mutes | **9.06 s** (~10× RT) | 9.318 s | **5.0 ms** |

## 4. Quality & Evaluation Distinction

> [!IMPORTANT]
> Automated tests (`9/9` passing across `test_pipeline.py`, `test_hardening.py`, and `test_reliability_and_mkv.py`) verify pipeline mechanics on **lawful, non-explicit synthetic fixtures** (including 10-bit HEVC B-frame MKVs with dual audio and embedded SRTs). Real-world labeled detection accuracy (explicit-content precision/recall) remains honestly marked **`unmeasured`** until evaluated on user-supplied lawful annotated material via `veil.evaluation`.


---

## Independent Held-Out Validation (`v0.5.0` Frozen → `v0.5.1`, 2026-12-20)

Full report & artifacts: `D:\Downloads\VEIL\09_Independent_Validation\07_Reports\INDEPENDENT_VALIDATION_REPORT.md`

### 1. Frozen `v0.5.0` Blind Held-Out Results (22 Disjoint Unseen YouTube Clips)
- **Zero tuning on held-out set** (frozen snapshot `frozen_config_v050.json`, commit `047ae83`).
- **Kissing:** Clip P `0.75`, R `1.00`, **F1 `0.857`** (`3 TP, 1 FP, 0 FN, 18 TN`; `7 TP / 2 FP` events).
- **Intimacy:** Clip P `1.00`, R `0.333`, **F1 `0.500`** (`1 TP, 0 FP, 2 FN, 19 TN`). Demoted to `IGNORE` (experimental, disabled by default) in `v0.5.1`.
- **Revealing Clothing (frozen `v0.5.0`):** Clip P `0.60`, R `1.00`, **F1 `0.750`** (`3 TP, 2 FP, 0 FN, 17 TN`).
- **Partial Nudity / Torso:** Clip P `1.00`, R `0.667`, **F1 `0.800`** (`2 TP, 0 FP, 1 FN, 19 TN`).
- **Profanity (Whisper Tiny ASR):** Clip P `1.00`, R `0.500`, **F1 `0.667`** (`2 TP, 0 FP, 2 FN, 18 TN`).
- **Negative controls (6 clips):** `1/6` (`16.7%`) false-censored under default policy (`ho_21_neg_baking` close-up pasta/hands triggered 1 NudeNet `nudity_explicit` FP).
- **Explicit nudity:** Remains `unmeasured` on public YouTube scope (verified on synthetic fixtures only).
- **System telemetry (22 clips, 51 s):** Peak VRAM `899.3 MB`, RAM `1633.1 MB`, CPU `430.2%`.

### 2. Dedicated Lightweight Classifier Investigation (Dev-Calibrated → Blind Held-Out)
- **Dedicated Swimwear Binary Contrastive OpenCLIP Head (`margin >= 0.055`, dev-calibrated):**
  - Dev (21 clips): P `1.00`, R `1.00`, F1 `1.00` (`2 TP, 0 FP`).
  - Blind Held-Out (22 clips): P `1.00`, R `1.00`, **F1 `1.00`** (`3 TP, 0 FP, 19 TN`) vs `0.75` frozen `v0.5.0`.
  - **Integrated** into `ClipContextAdapter` (zero extra VRAM); category kept `IGNORE` (opt-in experimental) by default.
- **Dedicated Torso Binary Contrastive OpenCLIP Head:**
  - Dev: `0/2` recall (`F1 0.00`); Blind Held-Out: `F1 0.80` (no gain over NudeNet). **Rejected**; kept `nudity_partial` on `MANUAL_REVIEW`.

### 3. Long-Form 2.1-Hour Film Strict Segmented Playback (`The.Uprising.2026...mkv`, 128.2 min, 513 × 15 s segments)
- Fixed O(N)→O(1) late-segment seeking via `segment_window` + input-side FFmpeg `-ss` raw pipe (`renderer.py`, `strict_cache.py`).
- **Ingest:** `96.5 ms`.
- **Cold segment renders:** `seg 0` (`00:00`, cover) `5.645 s` (`15.02 ms` drift), `seg 160` (`40:00`, cover) `6.257 s`, `seg 161` (`40:15`, 3 s skip) `4.018 s` (`12.012 s` output, `10.0 ms` drift), `seg 400` (`100:00`, mute) `4.693 s` (`15.0 ms` drift).
- **Warm cache hits:** `0.69–1.94 ms`.
- **Dual-audio MKV (`Dark.S02E01...mkv`, `seg 60`):** `2.949 s`, preserves `2/2` audio streams.
- **Fail-closed:** Unprepared `/filtered-stream` returns HTTP `423 Locked`; policy edits invalidate cache hash.
- **Cache growth:** `30.94 MB` for 4 segments (~`3.87 GB` estimated for full 2.1h film); sustained CPU `38.5%`, RAM `27.7 MB`.
- **All-action verification:** `9/9` supported censorship actions freshly exported & verified (`04_All_Action_Exports/`); `14/14` pytest regression tests pass in `19.78 s`.


---

## Multilingual Spoken Profanity KWS Tournament (`v0.6.0`, 2026-12-21)

Full deliverables, raw CSV/JSON, playable before/after examples, and interactive HTML dashboard:
`D:\Downloads\Tests\VEIL\Profanity_KWS\08_Reports\kws_benchmark_dashboard.html`

### Held-Out Test Split Comparison (EN, FR, MSA Arabic, Algerian Darija, Unseen Custom Keyword, Confusable Controls)
| Candidate | Precision | Recall | **F1** | FP/Hr | Temp Cov | Speed (RTF) | Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faster-Whisper Base Multilingual (INT8, VAD + Phonetic Lexicon)** | 0.917 | **0.917** | **0.917** | 23.5 | **81.8%** | 8.6× | 142 MB |
| **Faster-Whisper Tiny Multilingual (INT8, VAD + Phonetic Lexicon)** | **1.000** | 0.667 | **0.800** | **0.0** | 39.8% | **26.1×** (119.9× movie) | 75 MB |
| **Faster-Whisper Tiny EN (Previous Baseline)** | 1.000 | 0.417 | 0.588 | 0.0 | 18.2% | 12.2× | 75 MB |
| **CLAP-IPA Base (GPU FP16)** | 0.385 | 0.417 | 0.400 | 187.7 | 11.0% | 239.2× | 172 MB |
| **CLAP-IPA Tiny (GPU FP16)** | 0.207 | 0.462 | 0.286 | 539.8 | 9.3% | **260.6×** (**1,723.9×** movie) | 64 MB |
| **CLAP-IPA Tiny (CPU FP32)** | 0.207 | 0.462 | 0.286 | 539.8 | 9.3% | 95.9× | 64 MB |
| **Allosaurus IPA (CPU)** | 0.000 | 0.000 | 0.000 | 0.0 | 0.0% | 19.1× | 49 MB |
| **WakePhoneHuBERT INT8** | — | — | — | — | — | N/A (head-only ONNX) | 1.02 MB |

- **CLAP-IPA Tiny Keyword Scaling (30 s audio, GPU FP16):** `10` kw (`21.9 ms`, `1,140× RT`), `100` kw (`31.1 ms`), `500` kw (`23.3 ms`), `1,000` kw (`16.5 ms`), `5,000` kw (`30.4 ms`, `822× RT`, bank precompute `428.9 ms`).
- **Complete 128.2-Minute Movie (`The.Uprising.2026...mkv`):** FFmpeg 16 kHz decode `11.02 s`; CLAP-IPA Tiny FP16 scanned the full 2.1h film in **`4.46 s` (`1,723.9× RT`, `312.4 MB` peak VRAM)**; Faster-Whisper Tiny Multilingual INT8 ran at **`119.9× RT`** (~`64.2 s` full movie).
- **Production Decision:** Upgraded Veil's default spoken profanity detector from English-only `tiny.en` (`0.588 F1`) to **Multilingual `base` INT8 + EN/FR/MSA/Algerian Darija Phonetic Lexicon (`0.917 F1`)** with subtitle/acoustic deduplication; kept **CLAP-IPA Tiny (`clap_ipa_kws`)** as an opt-in experimental ultra-fast KWS adapter since standalone phonetic similarity did not meet the false-positive target.


---

## Spatiotemporal & Multimodal Censorship Upgrade (`v0.7.0`, 2026-12-21)

Full deliverables, tracking videos, mask visualizations, raw JSON, and interactive HTML dashboard:
`D:\Downloads\Tests\VEIL\Spatiotemporal\10_Reports\spatiotemporal_dashboard.html`

### 1. Tracking A/B Benchmark (Pixel-Verified: Flicker + 0.55 s Occlusion + Fast Diagonal Motion + Shot Cut + Bystander)
| Tracker | Sensitive Pixel Cov | Temporal Cov | Uncensored Frames | Max Gap | Flicker Transitions | Shot Bleed | Bystander Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy Greedy IoU | 68.54% | 68.75% | 35 | 800.0 ms | 5 | 0 | 0.0% |
| **Bidirectional ByteTrack-Kalman + RTS + Motion Expansion** | **100.0%** | **100.0%** | **0** | **0.0 ms** | **1** (entry only) | **0** | **0.0%** |

### 2. Person-Centered Whole-Person Association (BSD-3-Clause `torchvision`)
- `ssdlite320_mobilenet_v3`: **`100.0%`** association (`19/19`), **`31.3 MB`** peak VRAM, `3.81 s` cold load.
- `maskrcnn_resnet50_fpn_v2`: **`100.0%`** association (`19/19`), `665.5 MB` peak VRAM, `23.31 s` cold load.

### 3. Semantic & Temporal Tournament (22 Blind Held-Out Clips + Shot-Aware Hysteresis)
| Model | Speed | Peak VRAM | Kissing F1 | Swimwear F1 | Negative Control FPs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Apple MobileCLIP2-S0 (`dfndr2b`)** | **168.0 FPS** | **325.3 MB** | 0.800 | **1.000** | **0/6** |
| Apple MobileCLIP2-S2 (`dfndr2b`) | 120.6 FPS | 391.0 MB | 0.800 | **1.000** | **0/6** |
| OpenCLIP ViT-B/32 (`laion2b`) | 226.2 FPS | 591.9 MB | 0.800 | **1.000** | **0/6** |

### 4. Acoustic Engines
- **Improved Faster-Whisper Base Multilingual (v0.7.0, `beam=2`, safe inflection + bigram + short-word padding):** Precision `0.846`, Recall **`0.917`**, **F1 `0.880`**, Temporal Coverage **`82.4%`**, `10.5× RT`.
- **Non-Verbal AudioSet AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3-Clause):** **`0` FPs** across `165.6 s` of exercise/MMA/beach-run/soccer/office/cooking/speech confusables (`0.0 FP/hr`), **`33.8× RT`**, **`375.3 MB`** peak VRAM.

### 5. Analysis Modes & Complete 128.2-Minute 1080p Movie (`The.Uprising.2026...mkv`)
- Modes on 35 s clip: `fast` (`77.1× RT`), `balanced` (`26.3× RT`), `thorough` (`22.1× RT`), `high_frequency` (`11.7× RT`), **`every_frame` (`3.7× RT`, `840/840` frames)**.
- **Full 128.2-min 1080p 10-bit HEVC Movie:** Ingest **`41.0 ms`**, Full Visual Analysis **`160.13 s` (`48.0× RT`, `16,084` frames, `ffmpeg_cuda_full`)**, Peak RAM **`535.9 MB`**, Peak VRAM **`375.0 MB`**.


---

## v0.8.0 — Production Reliability, Intelligence & Optimization Campaign (2026-12-21)

Full campaign artifacts, raw measurements, audit report, failure taxonomy, playable censored clips/audio, and HTML dashboard saved under `D:\Downloads\Tests\VEIL\Reliability_Campaign\`.

### 1. Audit Corrections (`00_Audit/AUDIT_v06_v07.md`)
- Audited all `v0.6.0` / `v0.7.0` claims honestly before further optimization.
- Found and fixed: (a) `PersonSegmenterAdapter` was not wired into `runner.py` / `merger.py` to populate `person_regions`; (b) the earlier `48.0× RT` movie benchmark ran NudeNet-only rather than all production detectors; (c) `NonVerbalAudioAdapter` had `min_rms=0.012` dropping quiet heavy breathing AND `"Wail, moan"` misclassified as a confusable (`0%` held-out positive recall prior to fix); (d) Whisper `beam_size=2` caused the `0.917 → 0.870` profanity F1 regression.

### 2. Real-World Rendered Whole-Person Pixel Coverage & Multi-FPS Ablation (EXP 1)
Evaluated on real moving footage against independent Mask R-CNN full-body silhouettes (actual rendered pixels, not synthetic boxes):

| Real Moving Clip | Events (Person-Tracked) | Region-Only Body Coverage | Whole-Person Body Coverage | Background Over-Censorship |
|---|---:|---:|---:|---:|
| `06_swimwear_fashion.mp4` | 13 / 13 (100%) | 22.0% | **93.6%** | 19.8% |
| `vis_rapid_fashion_04.mp4` (held-out rapid cuts) | 50 / 50 (100%) | 42.5% | **97.9%** | 45.7% |
| `ho_11_torso_mma.mp4` (held-out combat) | 33 / 33 (100%) | 30.5% | **97.7%** | 69.9% |

**Multi-FPS Ablation (`06_swimwear_fashion.mp4`, 14.5 s):**
- `2_fps`: `8.5× RT`, `1.71 s`, `8.50 s` flagged
- `4_fps`: `4.7× RT`, `3.12 s`, `11.62 s` flagged
- `8_fps`: `2.8× RT`, `5.26 s`, `11.50 s` flagged
- `12_fps`: `1.6× RT`, `9.08 s`, `12.71 s` flagged
- `every_frame` (`29.9 fps`, 434 frames): `0.6× RT`, `25.71 s`, `14.29 s` flagged

### 3. Semantic Scene Understanding Ablations (EXP 2 — 22 Dev, 28 Strictly Blind Held-Out Clips)
| Approach | TP / FP / FN / TN | Precision | Recall (95% Wilson CI) | F1 | Hard-Negative FPs |
|---|---:|---:|---:|---:|---:|
| **MobileCLIP2-S0 Zero-Shot (independent frame)** | 9 / 0 / 2 / 17 | **1.000** | 0.818 `[0.523, 0.949]` | **0.900** | **0** |
| MobileCLIP2-S0 Zero-Shot + Shot Hysteresis | 8 / 0 / 3 / 17 | 1.000 | 0.727 `[0.434, 0.903]` | 0.842 | **0** |
| Frozen MobileCLIP2-S0 + Logistic Head (dev-trained) | 10 / 2 / 1 / 15 | 0.833 | **0.909** `[0.623, 0.984]` | 0.870 | 1 |
| Frozen MobileCLIP2-S0 + MLP Head (dev-trained) | 10 / 2 / 1 / 15 | 0.833 | **0.909** `[0.623, 0.984]` | 0.870 | 1 |

### 4. Non-Verbal Audio Positive Recall + Hard Confusables (EXP 3 — 7 Dev/Val, 6 Blind Held-Out Clips)
- **Pre-fix AudioSet AST (buggy `min_rms=0.012`, `"Wail, moan"` in confusables):** P=`0.000`, R=`0.000`, F1=`0.000`.
- **Post-fix AudioSet AST (`min_rms=0.002`, `"Wail, moan"` in targets, `score_threshold=0.18`):** **Precision `1.000`, Recall `0.500` (1/2 positives), F1 `0.667`, `0.0 FP/hr`** across hard confusables (exercise, crying, opera singing, yawns/sighs) — outperforming the dev-trained Logistic head (`P=0.500, R=0.500, F1=0.500, 56.7 FP/hr`).

### 5. Profanity Regression Recovery & Two-Stage CLAP-IPA Verification (EXP 4 — Held-Out Multilingual Audio)
| Configuration | TP / FP / FN | Precision | Recall | F1 | Temporal Coverage | FP/hr | Unnec. Muting | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whisper `base` v0.6 (`beam=1`, no pad) | 11 / 1 / 1 | 0.9167 | 0.9167 | 0.9167 | 81.8% | 23.5 | 0.117% | 9.1× |
| Whisper `base` v0.7 (`beam=2`, 80ms pad) | 10 / 1 / 2 | 0.9091 | 0.8333 | 0.8696 | 71.2% | 23.5 | 0.222% | 5.3× |
| **Whisper `base` v0.8 (`beam=1`, 80ms pad — DEFAULT)** | 11 / 1 / 1 | **0.9167** | **0.9167** | **0.9167** | **87.7%** | 23.5 | 0.222% | **8.3×** |
| **Whisper `small` (`beam=1`, 80ms pad — HIGH-ACC)** | 12 / 0 / 0 | **1.0000** | **1.0000** | **1.0000** | **100.0%** | **0.0** | **0.000%** | 5.0× |
| Two-Stage `CLAP-IPA Tiny → Whisper Base` | 11 / 1 / 1 | 0.9167 | 0.9167 | 0.9167 | **90.7%** | 23.5 | 0.222% | 7.6× |

### 6. Complete 128.2-Minute 1080p 10-Bit HEVC Movie Benchmark — ALL Production Detectors Enabled Simultaneously (EXP 5)
- **File:** `The.Uprising.2026.1080p.WEBRip.10Bit.DDP5.1.x265-NeoNoir.mkv` (`1920×1040`, `128.21 min`, `hevc/eac3`)
- **Enabled Simultaneously:** Shared NVDEC Decode + NudeNet 320n + MobileCLIP2-S0 + Selective SSDLite Whole-Person Localization + Bidirectional ByteTrack-Kalman-RTS + Parallel Faster-Whisper (`tiny int8`) + NonVerbalAudioAST (`AudioSet-527`) + Canonical Multimodal Fusion.
- **Stage Breakdown:**
  - Ingest & Probe: **`48.7 ms`**
  - Shared FFmpeg NVDEC Decode (`15,385` frames @ 2 FPS): **`2.495 s`**
  - NudeNet 320n Inference (`15,385` frames): **`145.05 s`**
  - MobileCLIP2-S0 Semantic Inference (`15,385` frames): **`148.00 s`**
  - Selective SSDLite Person Localization (`308` flagged frames): **`148.55 s`**
  - Bidirectional ByteTrack-Kalman-RTS Tracking & Merge: **`386.4 ms`**
  - Parallel Audio Branch (overlapped concurrently with visual!): **`357.54 s`** (`Faster-Whisper`: `91.43 s`, `AudioSet AST`: `265.93 s`)
  - Canonical Multimodal Fusion: **`13.48 ms`** | Manifest Compile: **`5.99 ms`**
  - Strict Pre-Rendered Segment 0 (`00:00`): **`2.92 s`** | Segment 300 (`75:00`): **`3.29 s`**
- **Complete All-Detector Wall-Clock Time:** **`446.41 s` (7.44 min) = `17.23×` Realtime** (vs `~802 s` sequential)
- **Resource Envelope:** Peak RAM **`310.5 MB`**, Peak VRAM **`675.2 MB`** (well within 8 GB RTX 4070 budget)
- **Fused Output:** `81` events (`12` nudity_explicit, `2` nudity_partial, `21` revealing_clothing, `20` kissing, `10` sexual_activity, `3` profanity, `13` inappropriate_audio).


---

## v0.8.1 — Policy UX Redesign & Persistent Person-Centric Tracking (2026-12-21)

Full artifacts, playable before/after exports, timeline strip, UI screenshots, raw CSV/JSON, and HTML dashboard saved under `D:\Downloads\Tests\VEIL\Persistent_Tracking\`.

### 1. Frame-by-Frame Audit of `07_swimwear_beach.mp4` (`297` frames, `v0.7` vs `v0.8.1`)
- **`v0.7` Legacy (anatomical-only):** Censored `0.00 s → 5.50 s` only (`109 / 246` visible person frames uncensored, **`4.55 s` longest gap**, `67.2%` body pixel coverage).
- **`v0.8.1` Persistent Person-Centric BoT-SORT + CMC + Re-ID:** Censored **`0.00 s → 10.43 s`** (`1 / 246` uncensored frames = **`99.6%` temporal continuity**, **`0.04 s` longest gap**, **`92.7%` rendered body pixel coverage**, `15.7%` background over-censorship, `0.980` mask stability IoU, **`100.0%` live-vs-strict render consistency**).

### 2. 23-Clip Real-World Benchmark Summary (`v0.7` → `v0.8.1`)
- **Uncensored Frames (11 Positive Clips):** `491` → **`165`** (`-66.4%`)
- **Average Rendered Body Pixel Coverage:** `29.4%` → **`60.4%`** (`+31.0 pp`)
- **Mask Temporal Stability (Avg IoU):** `0.580` → **`0.821`**
- **Track Fragmentation:** `66` → **`59`** (`vis_rapid_fashion_04`: `24 → 8`; `ho_07_swimwear_pool`: `3 → 1`; `ho_08_swimwear_surf`: `4 → 2`; `18_motion_occlusion`: gap `27.3 s → 0.0 s`, body cov `2.0% → 74.2%`)
- **Clothed Negative Controls (`n=9`, tightened hysteresis `>=0.50` or `2×>=0.32`):** **`2 / 9` clips** (`25.51 s`, matching `v0.7`'s `2 / 9`; `21_neg_sports`, `ho_18_neg_office`, `ho_20_neg_soccer`, `ho_21_neg_baking`, `17_lowlight_night`, `19_neg_landscape`, `vis_neg_lowlight_08` all `0` FPs)
- **Efficiency:** Avg `6.66× RT` (`25×–46× RT` on clean shots), Peak RAM `519.3 MB`, Peak VRAM `679.2 MB`.

---

## v0.9.0 Progressive Analysis, PTS Screening & Cache Verification (`2026-12-21`)

Full metrics, raw JSON, safe UI screenshots, and self-contained HTML dashboard archived at `D:\Downloads\Tests\VEIL\Progressive_Analysis\` (`05_Reports/progressive_analysis_dashboard.html`).

### 1. Exact-PTS Single-Frame Screening & Lookahead (`07_swimwear_beach.mp4`, 12.4 s)
| Measurement | Result | Notes |
|---|---:|---|
| Cold first-frame screen (`t=0.0 s`) | `3126.1 ms` | Includes ONNX/SSDLite cold load; `flagged=true` |
| Warm LRU cache hit (same PTS) | `0.2 ms` | Bounded 256-entry PTS cache |
| Warm new-PTS frame screen (`t=4.2 s`) | `137.4 ms` | `flagged=true` |
| Protected playback start (lookahead) | `2.729 s` | `safe_to_play=true`, `100%` coverage, `1` persistent track |

### 2. Progressive Lookahead & Seek Recovery on 128.21-Min 1080p HEVC Movie
Source: `The.Uprising.2026.1080p.WEBRip.10Bit.DDP5.1.x265-NeoNoir.mkv` (1080p 10-bit HEVC, 128.21 min)
| Operation | Measured Latency | Verification |
|---|---:|---|
| Exact-PTS screen at `00:00` | `98.6 ms` | Single-frame visual screen (not continuous audio/video) |
| Exact-PTS screen at `75:00` | `267.3 ms` | Fast keyframe seek + exact-PTS frame extraction |
| Protected playback start (`20 s` initial chunk) | `6.987 s` | Ready to play without scanning the full 2+ hour movie |
| Seek recovery at `35:00` (`20 s` chunk) | `7.612 s` | Obsolete work cancelled; seek target prioritized |
| Seek recovery at `75:00` (`20 s` chunk) | `7.518 s` | Prior chunks preserved (`3` analyzed intervals retained) |
| Revisit `00:00` | Instant (`already_covered=true`) | Zero redundant re-computation |
| Peak RAM / Peak VRAM | `347.1 MB` / `34.3 MB` | Bounded progressive memory footprint |

### 3. Analysis Cache Hit, Bypass & Manual-Edit Preservation
- Fresh run (`use_cache=False`): `cached=false`
- Matching cached run (`use_cache=True`): `cached=true` in `2.22 ms`
- Explicit cache bypass (`use_cache=False`): `cached=false` (fresh inference executed, stale results not silently reused)
- Manual annotations & event edits (`manual_edited=1`): **`100% preserved`** across both fresh re-analysis and `Clear Analysis Cache`

### 4. Rejected Ablation — Blind Multi-Scale Person-Crop Rescue (Honest Negative Result)
- Tested blind NudeNet person-cropping and zero-shot MobileCLIP2-S0 on distant/small shirtless torso clips (`ho_10_torso_calisthenics.mp4`, `09_torso_boxing.mp4`) vs clothed negatives (`21_neg_sports`, `ho_18_neg_office`, `ho_20_neg_soccer`).
- Blind person-cropping gave `0/12 -> 0/12` recall gain on calisthenics/boxing while adding `+1/12` false positive on clothed sports; MobileCLIP2-S0 margins were negative (`-0.013` / `-0.016`) vs `+0.004` on clothed sports.
- **Decision:** Rejected (`enable_multiscale_crop=False`) rather than shipping an unvalidated heuristic that increases false censorship.

---

## v0.10.0 Hierarchical Scene Intelligence & Censorship Reliability (`2026-12-21`)

Full forensic traces, raw metrics JSON, and dark-ink HTML dashboard archived at `D:\Downloads\Tests\VEIL\Reliability\` (`05_Reports/reliability_v010_dashboard.html`). All analysis of `pe984dsa.mp4` remained strictly local with zero uncensored frames exported.

### 1. v0.9.0 vs v0.10.0 Regression Intervals (`pe984dsa.mp4`: `08:22`, `11:00`, `11:17`, `11:20`)
| Window | v0.9 Scene Persistence | v0.10 Scene Persistence | v0.9 Max Step Shrink | v0.10 Max Step Shrink | v0.9 Area Ratio | v0.10 Area Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `08:22` | `0` | **`1`** | `-15.4%` | **`-4.8%`** | `1.84×` | **`1.38×`** |
| `11:00` | `0` | **`1`** | `-23.0%` | **`-4.5%`** | `20.86×` | **`6.78×`** |
| `11:17` | `0` | **`1`** | `-67.6%` | **`-4.9%`** | `26.59×` | **`1.87×`** |
| `11:20` | `0` | **`1`** | `-67.6%` | **`-7.7%`** | `26.59×` | **`2.10×`** |

- **Scene Persistence:** `0/4` → **`4/4`** regression windows covered by continuous shot-bounded `sexual_activity` events.
- **Canonical Mask Composition @ `11:17`:** Eliminated **`4 → 0`** redundant stacked visual ops inside the skipped explicit scene (and suppresses region blurs whenever an equal-or-stronger full-frame blackout/opaque op is active).
- **Non-Explicit Negative Control Guardrail:** **`0`** false `sexual_activity` promotions across all 7 non-explicit clips (`07_swimwear_beach.mp4`, `11_profanity_clear_kitchen.mp4`, `03_kissing_cinema.mp4`, `02_kissing_sunset.mp4`, `01_kissing_wedding.mp4`, `Better.Call.Saul.S01E01`, `synthetic_test.mp4`).
- **Playback Speed Sync (`1×`, `1.25×`, `2×`, `4×`):** Direct `requestVideoFrameCallback` local PTS tracking + adaptive onset lead (`45–240 ms`) covers `>= 1` full frame ahead across all playback speeds.

---

## v0.10.1 Viewpoint Robustness Pass (Sexual Activity & Suggestive Disabled, `2026-12-21`)

Full viewpoint-stratified benchmark archived at `D:\Downloads\Tests\VEIL\Viewpoint_Robustness\` (`02_Reports/viewpoint_robustness_dashboard.html`).

| Viewpoint (`n=137` frames) | `NudeNet 320n` | `320n + FlipTTA` | `NudeNet 640m` (`210 ms/f`) | **Pose-Conditioned Track** | `320n` Torso Cov | **Pose-Track Torso Cov** | Mask Frame Area |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Frontal** (`n=101`) | `92.1%` | `93.1%` | `93.1%` | **`100.0%`** | `24.3%` | **`65.9%`** | `23.5%` |
| **Lateral / Side** (`n=16`) | `87.5%` | `87.5%` | `87.5%` | **`100.0%`** | `11.2%` | **`54.0%`** | `12.6%` |
| **Cropped** (`n=9`) | `33.3%` | `33.3%` | `33.3%` | **`100.0%`** | `3.9%` | **`84.0%`** | `16.6%` |
| **Occluded** (`n=11`) | `18.2%` | `18.2%` | `18.2%` | **`36.4%`** | `0.8%` | **`7.4%`** | `4.6%` |

- **Per-Category Recall:** `nudity_explicit`: `92.9%` (`320n`) / `93.9%` (`640m`) → **`100.0%`** (Pose-Conditioned Track); `revealing_clothing`: `52.6%` → **`81.6%`**.
- **Clothed Sports Negative Control (`0.45` conf):** **`0`** false positives across all models.
- **Model Decision:** Rejected `NudeNet 640m` as default (`210.19 ms/frame` = `16.2×` slower than `320n`'s `12.95 ms/frame`, with `+0.0%` gain on lateral/cropped/occluded views). Integrated selective **Pose-Conditioned Body-Relative Propagation** (`KeypointRCNN` on confirmed dropout frames only) into `_run_persistent_person_pass()`.
