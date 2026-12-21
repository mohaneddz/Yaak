# Veil Architecture

## Pipeline Overview

```
Local Video + Optional Subtitles
        │
        ▼
[1. Ingestion & Probing]  ──► FFprobe metadata + SHA-256 partial/full fingerprint
        │
        ▼
[2. Cache Lookup (SQLite)] ──► Keyed by (media_fingerprint, model_id, model_version, settings_hash)
        │ (miss)
        ▼
[3. Modular Detectors]
   ├── Visual: NudeNetAdapter (320n.onnx) / SyntheticMarkerAdapter
   ├── Scene:  PySceneDetect (ContentDetector) -> scene boundary timestamps
   └── Text:   SubtitleProfanityAdapter (SRT/VTT/ASS via pysubs2)
               [Optional: Faster-Whisper ASR -> timestamped segments]
        │
        ▼
[4. Post-Processing]
   ├── Baseline Tracker (IoU + linear interpolation across sampled frames)
   └── Temporal Event Merger (gap bridging, scene-boundary respect, min-duration)
        │
        ▼
[5. Event Database (SQLite)]
   └── Media, AnalysisRuns, Events (category, start/end, confidence, model,
       tracked_regions JSON, review_status, metadata JSON), Policies
        │
        ▼
[6. Policy Engine]  ──► Maps (category, review_status, confidence) -> Action
   Actions: ignore | blur_region | cover_region | obscure_frame |
            mute_audio | bleep_audio | replace_subtitle | skip_interval |
            manual_review
        │
        ▼
[7. Non-Destructive Edit Manifest]
   └── Deterministic JSON plan: kept intervals, visual masks (with keyframes),
       audio mute/bleep intervals, subtitle replacements + timestamp remapping
        │
        ├──► [8a. Safe Preview & Interactive Timeline (React/Vite)]
        └──► [8b. Filtered Export Engine (FFmpeg + pysubs2)]
                 ├── Visual: boxblur / drawbox (per-region or full-frame obscure)
                 ├── Audio:  volume=0 (mute) or sine bleep overlay
                 ├── Cuts:   trim/atrim + setpts/asetpts + concat (A/V sync preserved)
                 └── Subs:   text redaction + exact post-cut timestamp remapping
```

## Component Boundaries

### 1. Backend (`backend/veil/`)
Python 3.11 FastAPI application bound strictly to `127.0.0.1:8765`.

- `config.py`: Local paths (`data/veil.db`, `data/thumbnails/`, `exports/`), loopback host/port, default settings.
- `db.py`: SQLite schema and repository layer (WAL mode, foreign keys enabled).
  - `media_items`: id, file_path, fingerprint, filename, duration_s, width, height, fps, has_audio, codec info, subtitle_path, created_at.
  - `analysis_runs`: id, media_id, fingerprint, detector_id, model_version, settings_hash, settings_json, status, duration_ms, frame_count, created_at. Enables caching so changing policies never triggers re-inference.
  - `events`: id, media_id, run_id, category, raw_label, start_s, end_s, confidence, source_model, tracked_regions_json, review_status (`pending` | `confirmed` | `rejected`), metadata_json.
  - `policies`: id, name, rules_json (per-category action, min_confidence, padding_s, blur_strength, replacement_text), updated_at.
- `media/probe.py`: FFprobe wrapper extracting streams, duration, FPS, resolution, codecs, and computing a fast deterministic file fingerprint (file size + SHA-256 of head, mid, and tail chunks).
- `media/thumbnails.py`: Safe thumbnail generator. Produces low-res preview frames and automatically applies heavy Gaussian blur to thumbnails overlapping flagged events unless explicitly revealed in review mode.
- `detectors/base.py`: Abstract `VisualDetector` and `TextDetector` interfaces plus `DetectorInfo` metadata (id, version, license, supported classes, status).
- `detectors/nudenet_adapter.py`: Modular adapter wrapping NudeNet 3.4.2's `320n.onnx` (MIT license) directly via `onnxruntime.InferenceSession`. Fixes upstream's commented-out provider selection and hardcoded thresholds so GPU/CPU execution providers and confidence thresholds are configurable.
- `detectors/synthetic_adapter.py`: Deterministic HSV color-block detector (`test_marker`) used exclusively for lawful, non-explicit synthetic pipeline verification.
- `detectors/subtitle_profanity.py`: Subtitle parser (`pysubs2`) with configurable profanity lexicon, word-boundary regex matching, and optional embedded-subtitle extraction via FFmpeg.
- `detectors/scene_detect.py`: PySceneDetect wrapper returning scene cut timestamps so temporal merging does not bridge unrelated scenes.
- `processing/tracker.py`: Baseline multi-frame IoU tracker with linear bounding-box interpolation across sampled frames and padding/clamping to frame bounds.
- `processing/merger.py`: Temporal event merger that groups frame-level detections into intervals, respects scene boundaries, bridges short gaps (`max_gap_s`), and pads intervals cleanly.
- `policy/manifest.py`: Compiles `(media, events, policy)` into a deterministic, non-destructive `EditManifest` JSON object containing:
  - `visual_ops`: region blur/cover or full-frame obscure intervals with interpolated keyframes
  - `audio_ops`: mute or bleep intervals
  - `skip_intervals`: merged non-overlapping cut ranges
  - `keep_segments`: exact complement of `skip_intervals` over `[0, duration_s]`
  - `subtitle_ops`: text redactions and post-cut timestamp mapping
- `export/renderer.py`: FFmpeg filtergraph builder and executor.
  - Applies visual ops (`boxblur` / `drawbox`) and audio ops (`volume=0` / `sine` bleep mix) on original timeline timestamps.
  - Applies interval skipping via `trim`/`atrim` + `setpts=PTS-STARTPTS`/`asetpts=PTS-STARTPTS` + `concat=n=K:v=1:a=1` so audio and video stay synchronized across cuts.
  - Remaps external subtitle timestamps against `keep_segments` (dropping cues inside skipped intervals, trimming boundary cues, shifting remaining cues by cumulative removed duration) and applies text redactions.
- `api/`: FastAPI routers (`/api/media`, `/api/analysis`, `/api/events`, `/api/policies`, `/api/manifest`, `/api/export`, `/api/system`).

### 2. Frontend (`frontend/src/`)
Independent React 19 + TypeScript + Vite SPA communicating with `http://127.0.0.1:8765/api` (proxied in dev).
- Media ingestion panel (local path + optional subtitle path + probe metadata).
- Analysis runner with detector selection, FPS sampling rate, confidence threshold, and cache-hit indicator.
- Interactive multi-track timeline showing scene boundaries, detected events color-coded by category, policy actions, and review status.
- Event inspector with approve/reject/pending toggles, interval editing, and **safe-by-default preview** (blurred by default with explicit temporary reveal toggle).
- Policy editor mapping every category to independent actions (`ignore`, `blur_region`, `cover_region`, `obscure_frame`, `mute_audio`, `bleep_audio`, `replace_subtitle`, `skip_interval`, `manual_review`).
- Non-destructive manifest preview & export trigger with live export status and A/V verification summary.

### 3. Desktop Packaging (Planned Phase)
Tauri 2 (`src-tauri/`) will bundle the built React static assets and spawn/supervise the local Python FastAPI sidecar on an ephemeral loopback port with a per-session auth token.


---

## Multilingual Spoken Profanity & Open-Vocabulary KWS Architecture (v0.6.0)
- **Lexicon & Phonetic G2P (`backend/veil/detectors/profanity_lexicon.py`):** Supports English, French, Modern Standard Arabic, Algerian Darija (Arabic script & Arabizi), curated IPA pronunciation variants, rule-based zero-retrain G2P for custom words, and contrastive confusable-word lists.
- **Default Spoken Profanity Engine (`whisper_profanity`):** Multilingual Faster-Whisper `base` (INT8, VAD-filtered, word-level timestamps) paired with the multilingual lexicon and automatic subtitle/acoustic event reconciliation in `backend/veil/processing/runner.py`.
- **Optional Ultra-Fast Open-Vocabulary KWS (`clap_ipa_kws`):** Local `anyspeech/clap-ipa-tiny-speech` + `anyspeech/clap-ipa-tiny-phone` (~64 MB) with cached phonetic keyword banks, shared 50 Hz acoustic feature extraction, multi-scale sliding-window pooling, confusable suppression, and cross-chunk NMS.


---

## Spatiotemporal & Multimodal Engine Architecture (v0.7.0)
- **Persistent Bidirectional Tracker (`backend/veil/processing/tracker.py`, `merger.py`):** 8-state variable-`dt` `BoxKalmanFilter` + Hungarian two-stage ByteTrack association (recovering low-confidence detections down to `0.14`) + offline bidirectional RTS smoothing + occlusion reconnection + velocity-proportional mask expansion + strict shot-boundary termination.
- **Person-Centered Censorship (`backend/veil/detectors/person_segmenter.py`):** BSD-3-Clause `torchvision` (`ssdlite320_mobilenet_v3` / `maskrcnn_resnet50_fpn_v2`) invoked selectively on flagged frames to map anatomical boxes onto full person instances (`blur_person`, `cover_person`) while preserving unrelated people and scenery.
- **Hierarchical Semantic & Temporal Understanding (`backend/veil/detectors/semantic_temporal.py`):** Apple `MobileCLIP2-S0/S2` & `OpenCLIP` with shot-aware dual-threshold temporal hysteresis across `kissing`, `sexual_activity`, `suggestive_scene`, `revealing_clothing`, and `nudity_partial`.
- **Non-Verbal Audio Engine (`backend/veil/detectors/nonverbal_audio.py`):** BSD-3-Clause AudioSet-527 AST with short overlapping windows, contrastive confusable suppression, and optional audio-visual context fusion (`inappropriate_audio`).
- **Unified PTS Playback & Export (`CinemaViewport.tsx`, `manifest.py`, `renderer.py`):** `requestVideoFrameCallback()` exact presentation-timestamp sync + linear keyframe interpolation consuming the exact same canonical `EditManifest.visual_ops[].regions` used by offline export and strict pre-rendered playback.


---

## Production Reliability, Shared-Decode Pipeline & Multimodal Fusion (v0.8.0)
- **Single-Pass Shared NVDEC Decode + Parallel Audio Runner (`backend/veil/processing/runner.py` — `run_shared_visual_and_parallel_audio`):** Decodes frames once via `ffmpeg` CUDA NVDEC and feeds `NudeNet 320n`, `MobileCLIP2-S0`, and selective on-demand `SSDLite` whole-person localization in a shared visual stream while running `Faster-Whisper` and `NonVerbalAudioAST` concurrently in a `ThreadPoolExecutor` (`17.23× RT` end-to-end across a 128.2-minute 1080p movie with all 6 stages enabled, `675.2 MB` peak VRAM).
- **Wired Whole-Person Tracking (`person_segmenter.py`, `merger.py`, `tracker.py`):** Elevates flagged anatomical detections onto unified person boxes (merging multi-region detections per `person_id`), escalates large unlocalized close-ups (`>= 28%` frame area) conservatively to full-frame fallback, projects entering trajectories backward pre-onset, and stores parallel RTS-smoothed `person_regions` directly on `EventRecord.metadata`.
- **Canonical Multimodal Evidence Fusion (`backend/veil/processing/fusion.py`):** Combines anatomical tracks, semantic temporal intervals, non-verbal audio, spoken profanity, subtitles, and shot boundaries — corroborating overlapping audio/visual intimacy signals, assigning narrative `scene_id`s for scene-level Studio review, reconciling duplicate subtitle/ASR profanity intervals, and never silently discarding strong single-modality detections.
- **Built-in Viewing Profiles & Analysis Modes (`db.py`, `models.py`, `StudioInspector.tsx`, `SettingsView.tsx`):** Ships 4 built-in profiles (`Balanced`, `Strict (Whole-Person)`, `Maximum (Zero-Exposure)`, `Custom`), adds `AnalysisMode.ADAPTIVE` (`2 fps` full + `8 fps` boundary refinement), and exposes scene-level `Confirm scene` / `Dismiss scene` controls in Studio.


---

## Persistent Person-Centric Tracking & Decoupled Policy Architecture (v0.8.1)
- **Persistent Person-Centric Tracker (`backend/veil/processing/person_tracker.py`):** Shot-gated BoT-SORT tracker with sparse Lucas-Kanade optical-flow Camera Motion Compensation (CMC), torso-weighted HSV appearance Re-ID, multi-frame evidence accumulation with strict entry hysteresis (`>=0.50` or `>=2` distinct frames `>=0.32`), bidirectional RTS propagation across detector dropouts, and histogram-verified shot-cut handling. Emits continuous `tracked_regions`, `body_regions` (head-trimmed upright), and `person_regions` (head-to-toe) per person track.
- **Decoupled Policy Schema & Multi-Method Rendering (`models.py`, `manifest.py`, `renderer.py`, `CinemaViewport.tsx`):** Separates `VisualTarget` (`sensitive_regions`, `entire_body`, `entire_person`, `entire_frame`) from `VisualMethod` (`blur`, `opaque_hide`, `pixelate`, `blackout`, `skip_interval`), plus independent `AudioAction` (`original`, `mute`, `bleep`) and `SubtitleAction` (`original`, `redact`, `replace`) with lossless migration of legacy saved policies and full parity across live WebView canvas pixelation/overlay, strict pre-rendered MP4 cache, and offline export.
- **Studio & Library UX (`StudioInspector.tsx`, `LibraryView.tsx`, `MultitrackTimeline.tsx`, `ContextMenu.tsx`):** Wider resizable (`300–620 px`) and collapsible right sidebar with separate `Rules` and `Event Review` tabs, expandable category cards with sliders, dark-ink right-click context menus in Library and Timeline, batch Library delete/prune/clear/history controls, and distinct `− / 100% / +` timeline zoom (`Numpad +/-/0`) vs `− / 1× / +` playback speed (`Numpad / and *` or `Shift+Numpad -/+`) steppers.

## v0.9.0 Progressive Analysis, Strict Palette & Cache Governance

- **Exact-PTS Screening & Progressive Lookahead (`backend/veil/processing/progressive.py`):**
  - `screen_frame_at_pts()` extracts the exact presentation-timestamp frame via FFmpeg/OpenCV with a bounded 256-entry LRU cache and explicit scope disclosure (single-frame screening is never advertised as equivalent to continuous video/audio analysis).
  - `ProgressiveLookaheadManager` prioritizes the active playback position + configurable `15–60 s` lookahead window, reprioritizes and cancels obsolete work on seek, maintains `1.0 s` cross-chunk overlap for temporal continuity, and persists completed chunk coverage into `analysis_runs` so lookahead work contributes to full-video coverage without redundant recomputation.
- **Versioned Analysis Cache & Manual-Edit Preservation (`backend/veil/config.py`, `db.py`, `runner.py`):**
  - Cache keys incorporate explicit `SCENE_DETECT_VERSION`, `TRACKER_VERSION`, `RENDERER_VERSION`, `POLICY_SCHEMA_VERSION`, audio stream count, source fingerprint, model versions, and analysis settings.
  - `use_cache` toggle (`POST /api/media/{id}/analyze`) allows fresh re-analysis without silent fallback, atomic rollback on cancellation, and guaranteed preservation of `manual_edited=1` events (including anchor-run preservation during `DELETE /api/system/analysis-cache`).
- **Instrumented Progress (`backend/veil/jobs.py`):** Tracks actual stages (`Preparing media`, `Loading models`, `Visual screening`, `Person tracking`, `Audio analysis`, `Subtitle analysis`, `Refining detections`, `Using cached analysis`), `analyzed_duration_s`, `processed_frames`, `realtime_factor`, `elapsed_s`, and non-fabricated `eta_s` (emitted only once `>= 1.5 s` and `>= 3%` complete).
- **Strict Veil Palette & Context-Sensitive Profiles (`frontend/src/styles.css`, `ProfilesView.tsx`, `SettingsView.tsx`, `CinemaViewport.tsx`):** Zero green/orange/yellow/red/blue UI chrome (all states expressed via lavender/muted-purple/ink/ivory tokens, borders, patterns, and icons; custom lavender range sliders), context-sensitive category & method controls with collapsed `Advanced audio override` warnings, single-line profile header with CRUD/preset protection (`Ctrl+S`), and 3-mode `Viewing Protection` (`Unfiltered preview`, `Screen current frame`, `Protected playback`) with fail-closed conceal+mute+auto-pause when approaching unverified footage.

## v0.10.0 Hierarchical Scene Intelligence, Asymmetric Mask Smoothing & Canonical Composition

- **Hierarchical Scene Intelligence (`backend/veil/processing/scene_intelligence.py`, `fusion.py`):** Combines sustained `nudity_explicit` person tracks, corroborating `inappropriate_audio`, and semantic cues to maintain continuous shot-bounded `sexual_activity` scene classifications without requiring per-frame anatomical hits, while keeping ordinary non-explicit footage untouched. Supports optional `conservative_scene_protection` per viewing profile (extending confirmed explicit scenes to enclosing shot boundaries).
- **Asymmetric Mask Smoothing & Pose Fallback (`tracker.py`, `person_tracker.py`, `pose_fallback.py`):** Applies neighboring-frame union (`±1` step) + bidirectional asymmetric smoothing (immediate expansion, capped slow contraction `<= 7%–8%` per step) + motion-aware padding, alongside selective GPU COCO 17-keypoint pose fallback (`KeypointRCNN ResNet50-FPN`) for side/rear viewpoints.
- **Selective High-Frequency Boundary Refinement (`runner.py`):** Probes `1.0 s` pre-onset and `0.8 s` post-offset around confirmed visual events at `6–12 FPS` (clamped to shot cuts) to catch fast clothing transitions between coarse `2 FPS` samples.
- **Unified Canonical Mask Composition (`manifest.py`, `renderer.py`, `CinemaViewport.tsx`):** Resolves overlapping visual ops by protection dominance (`SKIP > BLACKOUT > OPAQUE_HIDE > PIXELATE > BLUR`), suppresses redundant stacked masks under full-frame concealment, unions overlapping same-method screen boxes, hides technical mask borders during ordinary watching, and uses direct `requestVideoFrameCallback` PTS + speed-compensated onset lead across `1×–4×` playback.
