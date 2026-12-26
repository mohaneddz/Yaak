# Veil Progress & Known Limitations

## Completed (v0.4.0 — First Practical Desktop Release)

- **Analysis Modes & Phase-Offset Validation:**
  - Promoted **`Thorough`** (`2 fps` full decode, zero skipped B-frames + `6 fps` refinement) to the recommended default.
  - Added optional **`High-Frequency`** (`4 fps` full decode + `8 fps` refinement) mode, achieving `100%` synthetic recall across all 5 phase offsets on `250–400 ms` flashes (`27.3×` RT / `~118.6s` per 54-min 1080p 10-bit HEVC episode).
  - Upgraded `CoverageReport` with honest provenance (`detectors_used`, `modes_used`, `max_sample_fps`, `coverage_summary` explicitly stating `"sampled, not guaranteed"`).
- **Strict Viewing Mode & Playback Leak Audit:**
  - Implemented pre-rendered, manifest-hashed Strict Viewing cache (`veil/export/strict_cache.py`, `/api/media/{id}/filtered-status`, `/prepare-filtered`, `/filtered-stream`) so visual masks, audio mutes/bleeps, and cuts are baked into a cached browser-native MP4 where transient seek/buffer/fullscreen leaks are physically impossible.
  - Hardened Live Overlay mode in `CinemaViewport.tsx` with `60 Hz` rAF sync, pre-seek muting, and opaque safety curtains during seeking, buffering, fullscreen transitions, audio track switching, and policy changes.
- **Tauri 2 Desktop Shell, Diagnostics & Install/Launch Scripts:**
  - Added `src-tauri/` (`veil-desktop v0.4.0`, verified via `cargo check` with 0 warnings) managing the local Python FastAPI backend lifecycle automatically (spawn on startup, TCP readiness wait, clean kill on exit).
  - Added `GET /api/system/diagnostics`, `scripts/check_deps.py`, `scripts/install.ps1`, `scripts/launch.ps1`, and `RELEASE.md`.
- **Regression Suite:** **12/12** `pytest` tests passing (`14.16s`), clean `npm run build` (`1.69s`), and clean `cargo check` (`src-tauri/`).

## Unresolved Limitations & Open Work

1. **Real-World Explicit Detection Accuracy Unmeasured:** No explicit datasets were scraped or collected. Formal precision/recall validation of NudeNet 320n requires user-supplied lawful annotated media via `veil.evaluation`.
2. **Unsupported Categories Remain Planned:** Intimacy/kissing, contextual sexual content, graphic violence, and custom user categories remain explicitly labeled `Planned` (disabled in UI). `revealing_clothing` remains experimental.
3. **Sub-250ms Flashes & Sampling Limits:** Even `High-Frequency (4 fps)` samples every `250 ms`; single-frame subliminal flashes (< 250 ms) are not guaranteed to be caught by sampled visual detection.
4. **Live Watch Mode Audio Bleep:** Live Overlay mode mutes audio during profanity intervals; use **Strict (Pre-rendered)** mode or **Export** for baked 1 kHz bleep tones.


## v0.5.1 — Independent Validation & O(1) Long-Form Strict Playback (2026-12-20)
- Completed blind independent validation of frozen `v0.5.0` (`047ae83`) on 22 brand-new, disjoint YouTube clips (`D:\Downloads\VEIL\09_Independent_Validation\`).
- Fixed late-segment strict playback rendering from O(N) frame-0 decode to **O(1)** input-side FFmpeg `-ss` `segment_window` piping (`renderer.py`, `strict_cache.py`), verified at minute 100 of a 2.1-hour 10-bit HEVC film (`4.69 s` cold render, `1.94 ms` warm hit, `15 ms` drift).
- Integrated dev-calibrated binary contrastive swimwear gate into `ClipContextAdapter` (`0.75 → 1.00` blind held-out F1, zero extra VRAM); rejected dedicated torso head (`0/2` dev recall); set `intimacy` default policy to `IGNORE` (experimental, disabled by default).
- Audited all 6 `v0.5.0` exports (documenting 3 empty-manifest exports from the earlier benchmark script) and verified `9/9` freshly rendered all-action exports.
- Automated regression suite expanded to `14/14` passing tests (`19.78 s`).


## v0.6.0 — Instant App Startup, UI Cleanup, and Multilingual Profanity KWS Upgrade (2026-12-21)
- **Instant Desktop Startup:** Moved Tauri's `spawn_local_backend()` off `.setup()` onto a background thread (`src-tauri/src/lib.rs`) with graceful frontend health-retry polling (`App.tsx`) so the desktop window opens immediately.
- **Multilingual Profanity KWS Tournament:** Implemented `CLAP-IPA Tiny/Base` (`backend/veil/detectors/clap_ipa_kws.py`, 64 MB, `1,723.9× RT` across 128-min movie, O(1) 5,000-keyword scaling), upgraded `profanity_lexicon.py` with English, French, MSA Arabic, Algerian Darija (DziriOFN-informed + Arabizi), IPA pronunciation variants, confusable-word suppression, and zero-retrain G2P.
- **Honest Winner Selection:** Promoted **Multilingual Faster-Whisper `base` INT8 + Multilingual Phonetic Lexicon** (`0.917` held-out F1 vs `0.588` `tiny.en`, `0` FPs on confusable minimal pairs) as default spoken profanity detector with subtitle/acoustic deduplication; kept `clap_ipa_kws` as opt-in experimental adapter.
- **Settings UI:** Added `Algerian Darija` toggle alongside `English`, `French`, and `Arabic (MSA)` with custom word support.


## v0.7.0 — Spatiotemporal Tracking, Person-Centered Censorship & Multimodal Audio (2026-12-21)
- Replaced greedy IoU tracking with **Persistent Bidirectional ByteTrack-Kalman + RTS + Motion Expansion** (`100.0%` pixel & temporal coverage, `0` uncensored frames, `0.0 ms` max gap across 0.55 s occlusion + low-conf dips, `0` shot-cut bleed, `0.0%` bystander leakage).
- Added **Person-Centered Whole-Person Policies** (`blur_person`, `cover_person`) backed by BSD-3-Clause `torchvision` (`100%` association, `31.3 MB` VRAM on `ssdlite`).
- Added **Shot-Aware Temporal Semantic Classifier (`MobileCLIP2-S0`, `168 FPS`, `325 MB` VRAM, `0/6` negative control FPs)** and **Non-Verbal AudioSet AST (`33.8× RT`, `0.0 FP/hr` on confusables)** plus fixed Whisper profanity false-positive suffix rule (`0.880` F1, `91.7%` recall, `82.4%` coverage).
- Added **`every_frame`** screening mode (`3.7× RT`), verified full 128.2-min 1080p movie analysis in `160.13 s` (`48.0× RT`, `535.9 MB` RAM, `375 MB` VRAM), and upgraded `CinemaViewport.tsx` to `requestVideoFrameCallback()` + linear box interpolation.


## v0.8.0 — Production Reliability, Intelligence & Optimization Campaign (2026-12-21)
- **Honest Audit & Bug Eviction:** Audited v0.6/v0.7 claims (`00_Audit/AUDIT_v06_v07.md`), wired selective `SSDLite` whole-person localization end-to-end into `runner.py` + `merger.py` (`93.6%–97.9%` actual rendered full-body pixel coverage vs `22.0%–42.5%` region-only on real moving videos), fixed `nonverbal_audio.py` (`min_rms: 0.012 → 0.002` + moved `"Wail, moan"` into targets, raising blind held-out positive recall from `0% → 50%` at `1.000` precision / `0.0 FP/hr`), and fixed Whisper `beam_size=2` regression (`0.870 → 0.9167` F1 with `87.7%` temporal coverage on `base`, and `1.000` F1 / `100.0%` coverage on `small`).
- **Shared-Decode + Parallel Audio Architecture & Multimodal Fusion:** Implemented `run_shared_visual_and_parallel_audio()` and `fuse_multimodal_events()`, running ALL 6 production detectors simultaneously across a complete 128.2-minute 1080p 10-bit HEVC movie in **`446.41 s` (`17.23× RT`)** at **`310.5 MB` RAM / `675.2 MB` VRAM**.
- **Product Polish & Verification:** Added 4 built-in profiles (`Balanced`, `Strict (Whole-Person)`, `Maximum (Zero-Exposure)`, `Custom`), `AnalysisMode.ADAPTIVE`, and scene-level `Confirm scene` / `Dismiss scene` review in Studio; verified **23/23** `pytest` tests, clean `pnpm build`, clean `cargo check`, and live browser end-to-end verification across all 5 views.
- **Remaining Limitations (Documented Honestly):** Rectangular whole-person masks trade `19.8%–69.9%` background area on diagonal/close-up poses; `every_frame` screening runs at `0.6× RT`; non-verbal audio remains inherently ambiguous without visual context (`50%` positive recall at `0.0 FP/hr` on small `n=6` blind acoustic set); real-world explicit adult nudity accuracy remains unmeasured without user-supplied lawful annotations.


## v0.8.1 — Policy UX Redesign, Library QoL & Persistent Person-Centric Tracking (2026-12-21)
- **Solved `07_swimwear_beach.mp4` Censorship Dropout:** Diagnosed pose-induced NudeNet dropout + anatomical-only tracking + false pan cuts; implemented shot-gated `PersistentPersonTracker` (`BoT-SORT + Optical-Flow CMC + HSV Re-ID + Bidirectional RTS`), cutting `07_swimwear_beach.mp4` uncensored frames from `109 → 1` (`4.55 s → 0.04 s` max gap, `67.2% → 92.7%` rendered body coverage, `100%` live-vs-strict consistency) and more than doubling average body coverage (`29.4% → 60.4%`) across 23 real-world clips while keeping clothed negative-control FPs at `2/9`.
- **Redesigned Sidebar & Decoupled Policy Engine:** Built wider resizable/collapsible right sidebar with `Rules` & `Event Review` tabs, expandable category cards decoupling Target (`sensitive_regions`, `entire_body`, `entire_person`, `entire_frame`) from Method (`blur`, `opaque_hide`, `pixelate`, `blackout`, `skip_interval`), independent Audio/Subtitle actions, spatial/blur/temporal sliders, genuine live canvas + offline pixelation, and lossless legacy policy migration.
- **Library QoL & Zoom/Speed Separation:** Added dark-ink right-click context menus in Library & Timeline, batch select/delete/prune-missing/clear-library/clear-history controls, graceful missing-thumbnail fallbacks, and distinct compact `− / +` steppers with Numpad shortcuts for Timeline Zoom (`100%–1200%`) vs Playback Speed (`0.25×–4×`).
- **Verification:** **26/26** `pytest` passing, clean `pnpm build`, clean `cargo check`, and 0-console-error live browser E2E walkthrough across all views.

### v0.9.0 — UX Refinement, Progressive Analysis & Reliability (`2026-12-21`)
- **Strict Lavender / Muted-Purple / Dark-Ink UI Audit:** Eliminated all non-Veil green/orange/yellow/red/blue accents across all 5 views (`PALETTE_LEAKS=0`), added global lavender slider/checkbox/radio styling (catching and fixing a default browser blue slider in Settings during live browser verification), and verified clean responsive layout at both `1440×900` and `1100×720`.
- **Context-Sensitive Profiles & Single-Line Header:** Replaced noisy rule tables with category- and method-adaptive controls (hiding irrelevant visual controls on `Profanity`, hiding blur/pixel strength on `Opaque hide`, tucking visual audio overrides under an expandable `Advanced audio override` with interval-wide warning). Added single-line profile header (`Preset` tag, `Unsaved changes` pill, `Save` with `Ctrl+S`, `…` overflow menu for New/Duplicate/Rename/Reset/Delete) with validation and built-in preset protection.
- **Analysis Cache Controls & Real Instrumented Progress:** Added persisted `Use cached` toggle beside `Analyze Clip`, explicit component-version cache keys, `Clear Analysis Cache` (preserving `manual_edited=1` events via safe anchor-run retention) vs `Clear Rendered Cache`, atomic rollback on cancelled fresh runs, and real stage-by-stage progress telemetry with non-fabricated ETA.
- **Screen-Before-Display & Progressive Lookahead:** Implemented 3-mode `Viewing Protection` (`Unfiltered preview`, `Screen current frame`, `Protected playback`) with exact-PTS screening (`98.6 ms` at `00:00`, `267.3 ms` at `75:00` on 128.2-min 1080p HEVC movie) and async lookahead (`6.99 s` start, `7.52–7.61 s` seek recovery, `347.1 MB` peak RAM / `34.3 MB` peak VRAM).
- **Honest Ablation Discipline:** Benchmarked and rejected blind multi-scale person-crop rescue (`enable_multiscale_crop=False`) because it yielded `0/12` recall gain on distant shirtless torso clips while adding `+1/12` false positive on clothed sports.
- **Verification:** **30/30** `pytest` passing, clean `pnpm build`, clean native Tauri release build (`veil-desktop.exe`), live browser E2E verification across all 5 views + compact `1100×720` layout, and full deliverables saved to `D:\Downloads\Tests\VEIL\Progressive_Analysis\`.

### v0.10.0 — Hierarchical Scene Intelligence & Censorship Reliability (`2026-12-21`)
- **Forensic Root-Cause Diagnosis (`pe984dsa.mp4` @ `08:22`, `11:00`, `11:17`, `11:20`):** Identified 5 root causes: missing hierarchical scene promotion (`0/4` windows had `sexual_activity`), erratic raw-box pulsing (`26.59×` area ratio, `-67.6%` single-step shrink), stacked redundant visual ops with visible `.region-veil-box` borders, coarse `2 FPS` boundary gaps, and React-state overlay lag at `1.25×–4×` speed.
- **Hierarchical Scene Intelligence & Conservative Scene Protection:** Implemented `build_hierarchical_scene_events()` (`0/4 → 4/4` scene persistence on regression windows; `0` false promotions across 7 non-explicit control clips) plus per-profile `conservative_scene_protection` toggle in `ProfilesView`.
- **Asymmetric Mask Smoothing, Pose Fallback & Boundary Refinement:** Added `apply_asymmetric_mask_smoothing()` (slashing max single-step shrink from `-67.6%` to `-4.5%..-7.7%` and area ratio at `11:17` from `26.59×` to `1.87×`), selective `KeypointRCNN` pose fallback (`pose_fallback.py`), and `6–12 FPS` pre/post boundary refinement in `runner.py`.
- **Unified Canonical Mask Composition & High-Speed Sync:** Implemented protection-strength dominance in `manifest.py`, `renderer.py`, and `CinemaViewport.tsx` (eliminating stacked effects & border outlines during ordinary watching) plus direct `requestVideoFrameCallback` PTS + adaptive onset lead for `1×–4×` playback.
- **Verification:** **34/34** `pytest` passing, clean `pnpm build`, clean native Tauri release build (`veil-desktop.exe`), and full `v0.9 vs v0.10` report under `D:\Downloads\Tests\VEIL\Reliability\`.

### v0.10.1 — Viewpoint Robustness Pass (`2026-12-21`)
- **Viewpoint-Stratified Tournament (Sexual Activity & Suggestive Disabled):** Benchmarked `NudeNet 320n`, `320n + FlipTTA`, `NudeNet 640m` (`103.5 MB`), and **Pose-Conditioned Body-Relative Propagation (`KeypointRCNN`)** across frontal, lateral/side, cropped, and occluded views (`D:\Downloads\Tests\VEIL\Viewpoint_Robustness\`).
- **Integrated Winner:** Wired selective `PoseAnatomicalFallback` into `_run_persistent_person_pass()`, raising lateral/side recall `87.5% → 100.0%` (`torso cov 11.2% → 54.0%` at `12.6%` frame area), cropped recall `33.3% → 100.0%` (`torso cov 3.9% → 84.0%`), and occluded recall `18.2% → 36.4%`, with `0` FPs on clothed controls. Rejected `NudeNet 640m` as default (`16.2×` slower for `+0.0%` side/cropped gain).
- **Progress & Speed Fix:** Fixed shared-pipeline live stage transitions (`Visual screening → Person tracking → Refining detections → Audio analysis → Preparing censorship manifest`) and removed a redundant double-SSDLite pass during screening.
- **Verification:** **36/36** `pytest` passing, clean `pnpm build` & native Tauri release build (`veil-desktop.exe`).

### v1.0.0 — Yaak Standalone Desktop Release & Remote Self-Installer (`2026-12-21`)
- **Product Rebrand to Yaak (`yaak.`):** Updated window title, wordmark, Tauri `productName` (`Yaak`), bundle identifier (`com.yaak.desktop`), executable (`yaak.exe`), installer (`Yaak_1.0.0_x64-setup.exe`), runtime directory (`%LOCALAPPDATA%\Yaak\`), and FastAPI title while keeping internal Python package compatibility intact.
- **Zero-Prerequisite Rust Dependency Manager (`src-tauri/src/deps.rs`) & In-App Setup UI (`DependencyManager.tsx`):** Lists all **10 dependencies** one by one (`uv`, `python_runtime`, `ffmpeg`, `backend_core`, `nudenet`, `pytorch` auto CUDA/CPU, `person_pose_models`, `semantic_clip`, `whisper_profanity`, `nonverbal_audio`), downloads & verifies every item remotely with live byte-level/stdout streaming progress, auto-resolves prerequisites, and auto-launches First-Run Setup on clean user PCs.
- **Bundled Backend Resources & Hardened Offline Startup:** Bundled `backend/veil` + `pyproject.toml` inside the NSIS installer resources, made `torch` lazy/optional so Core-Only installs boot cleanly (`CLEANROOM_FASTAPI_OK 1.0.0` verified in isolated clean-room test!), added offline-first `local_files_only=True` loading for Faster-Whisper, AudioSet AST, and MobileCLIP2-S0, and added SQLite `busy_timeout=15000` + global JSON error handler in `main.py`.
- **Verification:** **36/36** Python `pytest`, Rust catalog + isolated clean-room bootstrap tests passing, live 5-tab E2E browser audit (`Library`, `Studio`, `Watch`, `Profiles`, `Settings`) passing with 0 HTTP 500s / 0 console errors, and compiled Windows NSIS installer `Yaak_1.0.0_x64-setup.exe`.

### v1.1.0 — UI Craft, Batched FP16 Speed, Feathered Masks & Expanded Darija Dictionary (`2026-12-26`)
- **UI Craft (`YaakIllustrations.tsx`, `styles.css`):** Added whisper-light inline SVG film-grain texture (`feTurbulence` at 2.8% opacity) + atmospheric lavender vignette + inner-hairline surface highlights, plus custom lavender/ink geometric SVG illustrations (`EmptyLibraryArt`, `EmptyCinemaArt`) for empty Library, Studio, and Watch views.
- **Performance & Memory (`person_segmenter.py`, `pose_fallback.py`, `person_tracker.py`, `registry.py`):** Upgraded `PersonSegmenterAdapter` to batched CUDA FP16 AMP (`detect_persons_batch`, `batch_size=8`), enabled CUDA FP16 AMP for `KeypointRCNN` pose fallback, added `release_heavy_vram()` + `POST /api/system/free-memory` + Settings **`Free Idle GPU Memory`** button, and auto-freed unused CUDA allocator cache after analysis runs.
- **Quality & Multilingual Profanity (`renderer.py`, `profanity_lexicon.py`, `SettingsView.tsx`):** Added Gaussian-feathered soft-edge alpha blending for blurred/pixelated regions (keeping inner core 100% obscured and `OPAQUE_HIDE`/`BLACKOUT` razor-solid), expanded the built-in lexicon to **403 unique terms** (`241` Algerian Darija Arabic/`ڨ`/Arabizi/Franco-Algerian variants + EN/FR/MSA), and added an in-app **Allowlist (ignored words)** + interactive **Inspect built-in dictionary** chip viewer.
- **Verification:** **39/39** backend `pytest` passing (`24.07 s`), Rust tests passing (`0.71 s`), clean `pnpm build` (`2.52 s`), and compiled `Yaak_1.1.0_x64-setup.exe` published to GitHub Releases.
