# Veil Progress & Known Limitations

## Completed (v0.2 Hardened + Cinematic UI)

- **Temporal Censorship Reliability:**
  - Upgraded tracker (`veil/processing/tracker.py`) to frame-grouped 1-to-1 matching (preserving simultaneous overlapping regions as distinct tracks) with constant-velocity box prediction for rapid movement and occlusion recovery.
  - Added configurable temporal padding, tracked-region safety margins (`region_margin_pct`, `region_margin_px`), file-boundary clamping (`t=0.0s` / `duration_s`), and explicit uncertainty flags (`low_confidence`, `single_frame_detection`, `occlusion_gap`, `rapid_motion`).
  - Added full coverage tracking (`CoverageReport`: `analyzed_intervals`, `unanalyzed_intervals`, `uncertain_event_ids`) so unanalyzed intervals are never silently presented as safe.
  - Added opaque full-frame blackout (`cover_frame`) in addition to opaque region masking (`cover_region`), region blur (`blur_region`), and full-frame blur (`obscure_frame`), plus conservative per-category `uncertain_action` routing.
- **Speech Pipeline (Faster-Whisper):**
  - Integrated optional lazy-loaded `WhisperProfanityDetector` (`faster-whisper==1.2.1`, default `tiny.en`, automatic CPU `int8` fallback) with word-level timestamps, configurable dictionaries, companion SRT generation, and explicit separation of `asr_transcription_uncertainty` vs. `profanity_classification_uncertainty`.
- **Scalable Export, Cancellation & Local Security:**
  - Replaced chained FFmpeg `split/crop/boxblur/overlay` graphs with a single-pass OpenCV masked video pipe (`opencv_mask_pipe`) + FFmpeg `-filter_complex_script`, cutting 12s 360p export time from `18.51s` to **`0.352s`** (52× faster) and rendering a 90s 720p clip with 15 moving masks + 6 audio mutes in **`9.06s`** (`5.0 ms` A/V sync drift).
  - Preserves multiple audio streams across muting, bleeping, and interval cuts.
  - Added thread-safe job cancellation (`/api/jobs/{job_id}/cancel`) that preserves partial `analyzed_intervals` on cancelled analysis and cleans up incomplete files on cancelled export.
  - Hardened local API: strict loopback CORS, optional `X-Veil-Token` auth header, path-traversal sanitization, explicit refusal to overwrite original source media, HTTP 422 on malformed media, and loopback-only HTTP Range streaming (`/api/media/{id}/stream`).
- **Cinematic Frontend Redesign & Live Smoke Test:**
  - Redesigned React frontend into a dark-ink & charcoal media studio with muted lilac accents, warm ivory editorial typography, abstract veiled-eye emblem, and 5 dedicated views: **Library**, **Watch**, **Studio** (viewport + 4-track timeline + contextual Viewing rules & Selected event inspector), **Profiles**, and **Settings**.
  - Verified live end-to-end across all 5 views (`9/9` browser smoke-test steps passed, 0 console errors, 0 HTTP 4xx/5xx errors).
- **Regression Tests & Evaluation Harness:**
  - 6/6 automated `pytest` tests passing (`test_pipeline.py` + `test_hardening.py`) covering temporal edge cases, opaque mask coverage (`>= 98%`), bleep/multi-audio, Whisper ASR uncertainty attribution, cancellation, malformed media, and API security.
  - Added `veil/evaluation.py` for honest per-category precision, recall, F1, false-positive rate, and temporal coverage reporting.

## Unresolved Limitations & Open Work

1. **Real-World Explicit Detection Accuracy Unmeasured:** No explicit datasets were scraped or collected. Formal precision/recall validation of NudeNet 320n requires user-supplied lawful labeled evaluation material.
2. **Unsupported Categories Remain Planned:** Intimacy/kissing, contextual sexual content, graphic violence, and custom user categories remain explicitly labeled `Planned` (disabled in UI, never faked). `revealing_clothing` remains experimental.
3. **Live Watch Mode Audio Bleep:** Watch mode currently mutes audio live during profanity intervals (bleep tone is rendered in Export; WebAudio live bleep synthesis in Watch mode is a minor follow-up).
4. **Tauri 2 Desktop Packaging Deferred:** Intentionally held until Phase 3 so backend/frontend reliability stays decoupled and fast to iterate.
5. **GPU Inference (`onnxruntime-gpu`):** NudeNet 320n runs at `123.87 FPS` on CPU (`CPUExecutionProvider`), and `h264_nvenc` showed no speedup over `libx264 veryfast` at 720p (`9.32s` vs `9.06s`). GPU execution will be revisited when heavier models or 4K pipelines are introduced.
