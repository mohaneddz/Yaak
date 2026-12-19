# Veil Progress & Known Limitations

## Completed (v0.3 Reliability-Validated & 1080p/MKV-Optimized)

- **Instant Real-World Import & MKV Support:**
  - Removed blocking full-video PySceneDetect from ingest: 1–2 hour 1080p 10-bit HEVC MKVs and H.264 MP4s import in **`60–66 ms`** with full Unicode path support (`Anfänge`), embedded text subtitle discovery, and browser-compatibility detection.
  - Added native Windows `OpenFileDialog` (`POST /api/system/pick-file`) for one-click video/subtitle browsing in the Open Media modal.
  - Added automatic embedded SRT extraction from MKVs (`~674 ms` on a 54-min episode) when `subtitle_profanity` runs without a sidecar `.srt`.
  - Added on-the-fly fragmented MP4 live transcoding (`/api/media/{id}/stream?start=...&audio_stream=...`) for MKV / 10-bit HEVC / EAC3 (DDP5.1) playback with multi-audio track switching, while keeping zero-copy HTTP 206 Range streaming for browser-native MP4s.
- **Experimentally Grounded Analysis Modes & Adaptive Refinement:**
  - Empirically compared `full decode` vs `-skip_frame noref` across `0.5 / 1.0 / 2.0 / 4.0 FPS` on a 10-bit HEVC (`bframes=4`) MKV fixture (`scripts/experiment_decode_modes.py`), fixing an important track-fragmentation bug (`effective_max_gap_s >= 1.5 / sample_fps`).
  - Added configurable **Fast** (`1 fps`, `noref`), **Balanced** (`2 fps`, `noref` + `4 fps` full-decode refinement), and **Thorough** (`2 fps`, **full decode** + `6 fps` refinement) modes with per-mode SQLite cache isolation and live job progress polling (`%`, processed frames, ETA, Cancel).
  - Verified on real 1080p 10-bit HEVC MKV (`Dark`, 53.9 min): `84× RT` (~38.5s) in Fast, `54× RT` (~59.6s) in Balanced, and `52× RT` (~62.2s) in Thorough with batched NudeNet 320n + CUDA NVDEC!
- **Zero-Leak Filtered Playback Hardening:**
  - Added `60 Hz` `requestAnimationFrame` sync loop in `CinemaViewport` so visual masks, mutes, and interval skips engage within ~1 frame (~16 ms) rather than HTML5's ~250 ms `onTimeUpdate` interval.
  - Added an opaque safety curtain during seek, load, and MKV transcode buffer transitions (`isTransitioning`), immediate opaque concealment during `skip_interval`s, and strict concealment of `unanalyzed` intervals in Watch mode (`enforceSafeUnanalyzed=true`).
- **Expanded Regression Verification:**
  - **9/9** `pytest` tests passing (`test_pipeline.py`, `test_hardening.py`, `test_reliability_and_mkv.py`) covering 10-bit HEVC B-frame MKVs, dual-audio track streaming & export preservation, embedded SRT auto-extraction & post-cut remapping, mode cache isolation, mid-stream FFmpeg cancellation with partial coverage reporting, Faster-Whisper ASR uncertainty attribution, and API security.

## Unresolved Limitations & Open Work

1. **Adaptive Refinement Recall Boundary:** Adaptive 2nd-pass refinement sharpens timestamps (`2.3×` lower boundary MAE) around detected/uncertain intervals and adjacent scene cuts, but **cannot discover** isolated short flashes missed entirely in Pass 1. Use **Thorough** mode when short-flash recall is critical.
2. **Real-World Explicit Detection Accuracy Unmeasured:** No explicit datasets were scraped or collected. Formal precision/recall validation of NudeNet 320n requires user-supplied lawful labeled evaluation material.
3. **Unsupported Categories Remain Planned:** Intimacy/kissing, contextual sexual content, graphic violence, and custom user categories remain explicitly labeled `Planned` (disabled in UI). `revealing_clothing` remains experimental.
4. **Live Watch Mode Audio Bleep:** Watch mode mutes audio live during profanity intervals (1 kHz bleep tone is rendered in Export; WebAudio live bleep synthesis in Watch mode is optional follow-up work).
5. **Tauri 2 Desktop Packaging Deferred:** Intentionally held for Phase 3 until all filtering & playback workflows are finalized.
