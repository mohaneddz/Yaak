from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from veil.config import DATA_DIR, RENDERER_VERSION, SCENE_DETECT_VERSION, TRACKER_VERSION
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.clap_ipa_kws import ClapIpaKwsAdapter
from veil.detectors.clip_context_adapter import ClipContextAdapter
from veil.detectors.nonverbal_audio import NonVerbalAudioAdapter
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.registry import (
    get_clap_ipa_kws_detector,
    get_nonverbal_audio_detector,
    get_person_segmenter,
    get_pose_fallback,
    get_semantic_temporal_detector,
    get_subtitle_profanity_detector,
    get_visual_detector,
    get_whisper_profanity_detector,
)
from veil.detectors.semantic_temporal import (
    FrameSemanticScore,
    SemanticTemporalAdapter,
    apply_temporal_hysteresis,
)
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.jobs import job_registry
from veil.media.probe import extract_best_embedded_subtitle
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisRunRecord,
    EventRecord,
    MediaItem,
    TimeInterval,
)
from veil.policy.manifest import merge_intervals
from veil.processing.fusion import fuse_multimodal_events
from veil.processing.merger import merge_visual_detections
from veil.processing.person_tracker import (
    build_persistent_person_tracks,
    synthesize_persistent_person_events,
)


def _refine_event_boundaries_dense(
    media: MediaItem,
    events: list[EventRecord],
    nudenet: NudeNetAdapter,
    scene_boundaries: list[float],
    refine_fps: float = 8.0,
    pre_window_s: float = 1.0,
    post_window_s: float = 0.8,
    min_conf: float = 0.28,
    max_events: int = 24,
    cancel_event: threading.Event | None = None,
) -> list[EventRecord]:
    """
    Selective high-frequency boundary refinement for confirmed sensitive visual events:
    Probes `pre_window_s` before `start_s` and `post_window_s` after `end_s` (clamped to
    shot boundaries) at `refine_fps` (e.g. 8 FPS) to catch clothing transitions and fast
    movement that occurred between coarse 2 FPS samples.
    """
    sens_cats = {"nudity_explicit", "nudity_partial", "revealing_clothing"}
    targets = [e for e in events if e.category in sens_cats and not e.uncertain][:max_events]
    if not targets:
        return events

    cuts = sorted(c for c in scene_boundaries if 0.05 < c < media.duration_s - 0.05)
    cap = cv2.VideoCapture(media.file_path)
    if not cap.isOpened():
        return events
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or media.fps or 25.0)
    step = max(1, int(round(vid_fps / max(2.0, refine_fps))))

    def _shot_limits(t: float) -> tuple[float, float]:
        s0, s1 = 0.0, media.duration_s
        for c in cuts:
            if c <= t:
                s0 = c
            else:
                s1 = c
                break
        return s0, s1

    try:
        for ev in targets:
            if cancel_event is not None and cancel_event.is_set():
                break
            shot_s0, shot_s1 = _shot_limits(0.5 * (ev.start_s + ev.end_s))

            # 1. Pre-onset backward probe
            p0 = max(shot_s0, ev.start_s - pre_window_s)
            p1 = ev.start_s
            if p1 - p0 >= 0.15:
                fi0 = max(0, int(round(p0 * vid_fps)))
                fi1 = max(fi0 + 1, int(round(p1 * vid_fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi0)
                earliest_hit: float | None = None
                fi = fi0
                while fi <= fi1:
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        break
                    if (fi - fi0) % step == 0:
                        ts = round(fi / vid_fps, 3)
                        dets = nudenet.detect_frame(fr, ts, fi)
                        if any(d.category in sens_cats and d.confidence >= min_conf for d in dets):
                            earliest_hit = ts
                            break
                    fi += 1
                if earliest_hit is not None and earliest_hit < ev.start_s:
                    new_start = round(max(shot_s0, earliest_hit - 0.12), 3)
                    if ev.tracked_regions:
                        first_b = ev.tracked_regions[0]
                        ev.tracked_regions.insert(
                            0,
                            first_b.model_copy(update={"timestamp_s": new_start, "interpolated": True}),
                        )
                    ev.start_s = new_start
                    ev.metadata["boundary_refined_pre"] = True

            # 2. Post-offset forward probe
            q0 = ev.end_s
            q1 = min(shot_s1, ev.end_s + post_window_s)
            if q1 - q0 >= 0.15:
                fi0 = max(0, int(round(q0 * vid_fps)))
                fi1 = max(fi0 + 1, int(round(q1 * vid_fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi0)
                latest_hit: float | None = None
                fi = fi0
                while fi <= fi1:
                    ok, fr = cap.read()
                    if not ok or fr is None:
                        break
                    if (fi - fi0) % step == 0:
                        ts = round(fi / vid_fps, 3)
                        dets = nudenet.detect_frame(fr, ts, fi)
                        if any(d.category in sens_cats and d.confidence >= min_conf for d in dets):
                            latest_hit = ts
                    fi += 1
                if latest_hit is not None and latest_hit > ev.end_s:
                    new_end = round(min(shot_s1, latest_hit + 0.12), 3)
                    if ev.tracked_regions:
                        last_b = ev.tracked_regions[-1]
                        ev.tracked_regions.append(
                            last_b.model_copy(update={"timestamp_s": new_end, "interpolated": True})
                        )
                    ev.end_s = new_end
                    ev.metadata["boundary_refined_post"] = True
    finally:
        cap.release()
    return events


def _run_persistent_person_pass(
    media: MediaItem,
    raw_dets: list[RawFrameDetection],
    scene_list: list[float],
    sample_fps: float,
    run_id: str,
    source_model: str,
    req: AnalysisRequest,
    cancel_event: threading.Event | None = None,
    job_id: str | None = None,
) -> list[EventRecord] | None:
    """
    Shot-wide Persistent Person-Centric Semantic Tracking pass for NudeNet detections.
    Runs ONLY on shots containing at least one anatomical candidate (>= 0.16), keeping
    clean shots at zero overhead while preventing censorship from vanishing mid-shot
    during pose changes, turns, crouching, or temporary detector dropouts.
    """
    sens_dets = [
        d for d in raw_dets
        if d.box is not None and d.category in ("nudity_explicit", "nudity_partial", "revealing_clothing")
    ]
    if not sens_dets:
        return None

    try:
        pseg = get_person_segmenter("ssdlite")
        pseg.min_person_conf = min(pseg.min_person_conf, 0.30)
        pseg.ensure_loaded()
    except Exception:
        return None

    # Build shot intervals [s0, s1] from scene boundaries, keeping only shots with sensitive candidates
    cuts = [0.0] + [c for c in sorted(scene_list) if 0.2 < c < media.duration_s - 0.2] + [media.duration_s]
    active_windows: list[tuple[float, float]] = []
    for i in range(len(cuts) - 1):
        s0, s1 = cuts[i], cuts[i + 1]
        if any(s0 - 0.2 <= d.timestamp_s <= s1 + 0.2 for d in sens_dets):
            # Sub-chunk very long shots (> 60s) to bound RAM cleanly on full movies
            cur = s0
            while cur < s1:
                nxt = min(s1, cur + 60.0)
                if any(cur - 0.5 <= d.timestamp_s <= nxt + 0.5 for d in sens_dets):
                    active_windows.append((max(0.0, cur - 0.5), min(media.duration_s, nxt + 0.5)))
                cur = nxt

    if not active_windows:
        return None

    # Merge adjacent/overlapping windows (e.g. across subtle false cuts) up to 75s
    merged_wins: list[list[float]] = []
    for w0, w1 in sorted(active_windows):
        if merged_wins and w0 <= merged_wins[-1][1] + 1.0 and (w1 - merged_wins[-1][0]) <= 75.0:
            merged_wins[-1][1] = max(merged_wins[-1][1], w1)
        else:
            merged_wins.append([w0, w1])

    all_person_events: list[EventRecord] = []
    covered_det_ids: set[int] = set()
    fps_track = max(2.0, min(6.0, float(sample_fps)))

    cap = cv2.VideoCapture(media.file_path)
    if not cap.isOpened():
        return None
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or media.fps or 25.0)
    step_frames = max(1, int(round(vid_fps / fps_track)))

    try:
        total_wins = len(merged_wins)
        for win_idx, (w0, w1) in enumerate(merged_wins):
            if cancel_event is not None and cancel_event.is_set():
                break
            if job_id is not None:
                job_registry.update_progress(
                    job_id,
                    stage=f"Person tracking ({win_idx + 1}/{total_wins})",
                    progress_pct=round((win_idx / max(1, total_wins)) * 100.0, 1),
                    analyzed_duration_s=round(w0, 1),
                    total_duration_s=media.duration_s,
                    indeterminate=False,
                )
            start_fi = max(0, int(round(w0 * vid_fps)))
            end_fi = max(start_fi + 1, int(round(w1 * vid_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_fi)

            frs: list[np.ndarray] = []
            tss: list[float] = []
            fidxs: list[int] = []
            fi = start_fi
            while fi <= end_fi:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if (fi - start_fi) % step_frames == 0:
                    # Downscale >720p frames cleanly for fast GPU SSDLite tracking
                    h, w = fr.shape[:2]
                    if w > 960:
                        nh = max(2, int(round(h * (960.0 / w))))
                        fr = cv2.resize(fr, (960, nh), interpolation=cv2.INTER_AREA)
                    frs.append(fr)
                    tss.append(round(fi / max(1.0, vid_fps), 3))
                    fidxs.append(fi)
                fi += 1

            if not frs:
                continue

            # Map raw NudeNet detections inside this window to their nearest tracked frame index
            anat_by_f: dict[int, list[RawFrameDetection]] = {}
            win_dets = [
                (idx, d) for idx, d in enumerate(sens_dets)
                if w0 - 0.35 <= d.timestamp_s <= w1 + 0.35
            ]
            for idx, d in win_dets:
                nearest_i = min(range(len(tss)), key=lambda k: abs(tss[k] - d.timestamp_s))
                if abs(tss[nearest_i] - d.timestamp_s) <= max(0.65, 1.2 / fps_track):
                    anat_by_f.setdefault(fidxs[nearest_i], []).append(d)

            tracks = build_persistent_person_tracks(
                frames_bgr=frs,
                timestamps_s=tss,
                frame_indices=fidxs,
                anatomical_by_fidx=anat_by_f,
                person_detector=pseg,
                frame_width=media.width,
                frame_height=media.height,
                scene_boundaries=scene_list,
                max_occlusion_s=1.8,
                reid_sim_threshold=0.55,
            )
            pose_est = get_pose_fallback()
            frames_by_t = {round(t, 3): fr for t, fr in zip(tss, frs)}
            pevs = synthesize_persistent_person_events(
                person_tracks=tracks,
                media_id=media.id,
                run_id=run_id,
                source_model=source_model,
                duration_s=media.duration_s,
                frame_width=media.width,
                frame_height=media.height,
                sample_fps=fps_track,
                min_strong_conf=max(0.48, req.min_confidence + 0.05),
                min_multi_conf=0.32,
                pad_s=req.pad_s,
                frames_by_t=frames_by_t,
                pose_estimator=pose_est,
            )
            all_person_events.extend(pevs)
            for idx, d in win_dets:
                if any(
                    ev.category == d.category and ev.start_s - 0.2 <= d.timestamp_s <= ev.end_s + 0.2
                    for ev in pevs
                ):
                    covered_det_ids.add(idx)
    finally:
        cap.release()

    # Keep any unlocalized extreme close-ups (where SSDLite found no person) via fallback merger
    uncovered = [d for idx, d in enumerate(sens_dets) if idx not in covered_det_ids]
    other_dets = [
        d for d in raw_dets
        if d.category not in ("nudity_explicit", "nudity_partial", "revealing_clothing")
    ]
    fallback_dets = uncovered + other_dets
    if fallback_dets:
        fb_events = merge_visual_detections(
            detections=fallback_dets,
            media_id=media.id,
            run_id=run_id,
            source_model=source_model,
            duration_s=media.duration_s,
            frame_width=media.width,
            frame_height=media.height,
            sample_fps=sample_fps,
            min_confidence=req.min_confidence,
            max_gap_s=req.max_gap_s,
            pad_s=req.pad_s,
            region_margin_pct=req.region_margin_pct,
            region_margin_px=req.region_margin_px,
            scene_boundaries=scene_list,
        )
        all_person_events.extend(fb_events)

    return sorted(all_person_events, key=lambda e: (e.start_s, e.end_s))


@dataclass
class ResolvedModeConfig:
    mode: AnalysisMode
    sample_fps: float
    skip_frame_noref: bool
    adaptive_refine: bool
    refine_fps: float


MODE_PRESETS: dict[AnalysisMode, tuple[float, bool, bool, float]] = {
    # (sample_fps, skip_frame_noref, adaptive_refine, refine_fps)
    AnalysisMode.FAST: (1.0, True, False, 4.0),
    AnalysisMode.BALANCED: (2.0, True, True, 4.0),
    AnalysisMode.THOROUGH: (2.0, False, True, 6.0),
    AnalysisMode.ADAPTIVE: (2.0, False, True, 8.0),
    AnalysisMode.HIGH_FREQUENCY: (4.0, False, True, 8.0),
    AnalysisMode.EVERY_FRAME: (30.0, False, False, 30.0),
    AnalysisMode.CUSTOM: (2.0, False, False, 4.0),
}


def resolve_analysis_mode(req: AnalysisRequest, media_fps: float | None = None) -> ResolvedModeConfig:
    base_fps, base_skip, base_refine, base_ref_fps = MODE_PRESETS[req.analysis_mode]
    if req.analysis_mode == AnalysisMode.EVERY_FRAME and media_fps and media_fps > 0:
        base_fps = float(media_fps)
        base_ref_fps = float(media_fps)
    return ResolvedModeConfig(
        mode=req.analysis_mode,
        sample_fps=req.sample_fps if req.sample_fps is not None else base_fps,
        skip_frame_noref=req.skip_frame_noref if req.skip_frame_noref is not None else base_skip,
        adaptive_refine=req.adaptive_refine if req.adaptive_refine is not None else base_refine,
        refine_fps=req.refine_fps if req.analysis_mode == AnalysisMode.CUSTOM else base_ref_fps,
    )


def _hash_settings(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def run_analysis(
    db: Database,
    media: MediaItem,
    req: AnalysisRequest,
    cancel_event: threading.Event | None = None,
    stage_timings: dict[str, float | str] | None = None,
    job_id: str | None = None,
) -> tuple[list[AnalysisRunRecord], list[EventRecord]]:
    """
    Execute requested detectors on a MediaItem with fingerprint/version/settings caching,
    configurable Fast/Balanced/Thorough modes, adaptive 2nd-pass full-decode refinement,
    inline scene-cut detection, embedded MKV subtitle extraction, and live job progress.
    """
    runs: list[AnalysisRunRecord] = []
    mode_cfg = resolve_analysis_mode(req, media_fps=media.fps)
    bypass_cache = req.force_rerun or (not req.use_cache)
    job_registry.update_progress(
        job_id,
        stage="Preparing media",
        total_duration_s=media.duration_s,
        indeterminate=True,
        cache_status="fresh" if bypass_cache else "cached",
    )

    for detector_id in req.detector_ids:
        if cancel_event is not None and cancel_event.is_set():
            break

        if detector_id == SubtitleProfanityDetector.DETECTOR_ID:
            sub_path = media.subtitle_path
            if (not sub_path or not Path(sub_path).exists()) and media.embedded_subtitle_count > 0:
                job_registry.update_progress(job_id, stage="Extracting embedded subtitle track…")
                out_srt = DATA_DIR / "subtitles" / f"{media.id}_embedded.srt"
                extracted = extract_best_embedded_subtitle(media.file_path, out_srt)
                if extracted is not None:
                    sub_path = str(extracted)
                    db.update_media_subtitle(media.id, sub_path)
                    media.subtitle_path = sub_path

            if not sub_path or not Path(sub_path).exists():
                continue

            sub_det = get_subtitle_profanity_detector()
            info = sub_det.info()
            prof_cfg = db.get_profanity_settings()
            sub_bytes = Path(sub_path).read_bytes()
            sub_hash = hashlib.sha256(sub_bytes).hexdigest()[:16]
            settings = {
                "subtitle_hash": sub_hash,
                "profanity_terms": sorted(req.profanity_terms) if req.profanity_terms else "default",
                "languages": sorted(prof_cfg["languages"]),
                "custom_terms": sorted(prof_cfg["custom_terms"]),
                "allowed_terms": sorted(prof_cfg.get("allowed_terms") or []),
            }
            settings_hash = _hash_settings(settings)

            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Scanning subtitles for profanity (EN/FR/AR)…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            events = sub_det.detect_file(
                subtitle_path=sub_path,
                media_id=media.id,
                run_id=run_id,
                terms=req.profanity_terms,
                languages=prof_cfg["languages"],
                custom_terms=prof_cfg["custom_terms"],
                allowed_terms=prof_cfg.get("allowed_terms") or [],
            )
            # Clip out-of-range subtitle events past the video duration
            events = [e for e in events if e.start_s < media.duration_s]
            # Reconcile acoustic profanity against existing subtitle profanity to prevent duplicate events
            existing_sub_evs = [
                e for e in db.list_events(media.id)
                if e.category == "profanity" and e.source_model == SubtitleProfanityDetector.DETECTOR_ID
            ]
            if existing_sub_evs:
                events = [
                    ev for ev in events
                    if not any(ev.start_s <= s.end_s + 0.5 and ev.end_s >= s.start_s - 0.5 for s in existing_sub_evs)
                ]

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        if detector_id == NonVerbalAudioAdapter.DETECTOR_ID:
            if not media.has_audio:
                continue
            nv_det = get_nonverbal_audio_detector()
            info = nv_det.info()
            settings = {"window_s": nv_det.window_s, "stride_s": nv_det.stride_s, "threshold": nv_det.score_threshold}
            settings_hash = _hash_settings(settings)
            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Analyzing non-verbal audio vocalizations…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            vis_evs = [e for e in db.list_events(media.id) if e.category not in ("profanity", "inappropriate_audio")]
            events = nv_det.detect_media(
                media_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                visual_events=vis_evs,
                cancel_event=cancel_event,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="cancelled" if (cancel_event is not None and cancel_event.is_set()) else "completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        if detector_id == ClapIpaKwsAdapter.DETECTOR_ID:
            if not media.has_audio:
                continue
            kws_det = get_clap_ipa_kws_detector("tiny")
            info = kws_det.info()
            prof_cfg = db.get_profanity_settings()
            settings = {
                "variant": kws_det.variant,
                "languages": sorted(prof_cfg["languages"]),
                "custom_terms": sorted(prof_cfg["custom_terms"]),
                "allowed_terms": sorted(prof_cfg.get("allowed_terms") or []),
            }
            settings_hash = _hash_settings(settings)
            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Scanning audio with CLAP-IPA Keyword Spotter…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            events = kws_det.detect_media(
                media_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                languages=prof_cfg["languages"],
                custom_terms=prof_cfg["custom_terms"],
                cancel_event=cancel_event,
            )
            existing_sub_evs = [
                e for e in db.list_events(media.id)
                if e.category == "profanity" and e.source_model == SubtitleProfanityDetector.DETECTOR_ID
            ]
            if existing_sub_evs:
                events = [
                    ev for ev in events
                    if not any(ev.start_s <= s.end_s + 0.5 and ev.end_s >= s.start_s - 0.5 for s in existing_sub_evs)
                ]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="cancelled" if (cancel_event is not None and cancel_event.is_set()) else "completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        if detector_id == WhisperProfanityDetector.DETECTOR_ID:
            if not media.has_audio:
                continue
            asr_det = get_whisper_profanity_detector(req.whisper_model_size)
            info = asr_det.info()
            prof_cfg = db.get_profanity_settings()
            settings = {
                "model_size": req.whisper_model_size,
                "profanity_terms": sorted(req.profanity_terms) if req.profanity_terms else "default",
                "languages": sorted(prof_cfg["languages"]),
                "custom_terms": sorted(prof_cfg["custom_terms"]),
                "allowed_terms": sorted(prof_cfg.get("allowed_terms") or []),
            }
            settings_hash = _hash_settings(settings)

            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Transcribing audio with Faster-Whisper…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            srt_out = (DATA_DIR / "transcripts" / f"{media.id}_asr.srt") if not media.subtitle_path else None
            events, srt_written = asr_det.detect_media(
                video_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                terms=req.profanity_terms,
                languages=prof_cfg["languages"],
                custom_terms=prof_cfg["custom_terms"],
                allowed_terms=prof_cfg.get("allowed_terms") or [],
                transcript_srt_out=srt_out,
            )
            if srt_written and not media.subtitle_path:
                db.update_media_subtitle(media.id, str(srt_written))
                media.subtitle_path = str(srt_written)

            # Reconcile acoustic profanity against existing subtitle profanity to prevent duplicate events
            existing_sub_evs = [
                e for e in db.list_events(media.id)
                if e.category == "profanity" and e.source_model == SubtitleProfanityDetector.DETECTOR_ID
            ]
            if existing_sub_evs:
                events = [
                    ev for ev in events
                    if not any(ev.start_s <= s.end_s + 0.5 and ev.end_s >= s.start_s - 0.5 for s in existing_sub_evs)
                ]

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        if detector_id == NonVerbalAudioAdapter.DETECTOR_ID:
            if not media.has_audio:
                continue
            nv_det = get_nonverbal_audio_detector()
            info = nv_det.info()
            settings = {"window_s": nv_det.window_s, "stride_s": nv_det.stride_s, "threshold": nv_det.score_threshold}
            settings_hash = _hash_settings(settings)
            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Analyzing non-verbal audio vocalizations…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            vis_evs = [e for e in db.list_events(media.id) if e.category not in ("profanity", "inappropriate_audio")]
            events = nv_det.detect_media(
                media_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                visual_events=vis_evs,
                cancel_event=cancel_event,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="cancelled" if (cancel_event is not None and cancel_event.is_set()) else "completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        if detector_id == ClapIpaKwsAdapter.DETECTOR_ID:
            if not media.has_audio:
                continue
            kws_det = get_clap_ipa_kws_detector("tiny")
            info = kws_det.info()
            prof_cfg = db.get_profanity_settings()
            settings = {
                "variant": kws_det.variant,
                "languages": sorted(prof_cfg["languages"]),
                "custom_terms": sorted(prof_cfg["custom_terms"]),
                "allowed_terms": sorted(prof_cfg.get("allowed_terms") or []),
            }
            settings_hash = _hash_settings(settings)
            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            job_registry.update_progress(job_id, stage="Scanning audio with CLAP-IPA Keyword Spotter…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            events = kws_det.detect_media(
                media_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                languages=prof_cfg["languages"],
                custom_terms=prof_cfg["custom_terms"],
                cancel_event=cancel_event,
            )
            existing_sub_evs = [
                e for e in db.list_events(media.id)
                if e.category == "profanity" and e.source_model == SubtitleProfanityDetector.DETECTOR_ID
            ]
            if existing_sub_evs:
                events = [
                    ev for ev in events
                    if not any(ev.start_s <= s.end_s + 0.5 and ev.end_s >= s.start_s - 0.5 for s in existing_sub_evs)
                ]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            run_rec = AnalysisRunRecord(
                id=run_id,
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=info.id,
                model_version=info.model_version,
                settings_hash=settings_hash,
                settings=settings,
                status="cancelled" if (cancel_event is not None and cancel_event.is_set()) else "completed",
                cached=False,
                event_count=len(events),
                duration_ms=elapsed_ms,
                frame_count=0,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, info.id, events)
            runs.append(run_rec)
            continue

        # Visual detector path
        vis_det = get_visual_detector(detector_id)
        info = vis_det.info()
        # Capture low-confidence anatomical cues (>= 0.18) for NudeNet so persistent person tracks
        # can accumulate multi-frame confirmatory evidence while entry hysteresis prevents single-blip FPs.
        scan_min_conf = min(req.min_confidence, req.uncertain_min_confidence, 0.18) if isinstance(vis_det, NudeNetAdapter) else min(req.min_confidence, req.uncertain_min_confidence)
        settings = {
            "analysis_mode": mode_cfg.mode.value,
            "sample_fps": mode_cfg.sample_fps,
            "skip_frame_noref": mode_cfg.skip_frame_noref,
            "adaptive_refine": mode_cfg.adaptive_refine,
            "refine_fps": mode_cfg.refine_fps,
            "min_confidence": req.min_confidence,
            "uncertain_min_confidence": req.uncertain_min_confidence,
            "max_gap_s": req.max_gap_s,
            "pad_s": req.pad_s,
            "region_margin_pct": req.region_margin_pct,
            "region_margin_px": req.region_margin_px,
            "respect_scene_boundaries": req.respect_scene_boundaries,
            "persistent_person_tracker": isinstance(vis_det, NudeNetAdapter),
            "scene_detect_version": SCENE_DETECT_VERSION,
            "tracker_version": TRACKER_VERSION,
            "renderer_version": RENDERER_VERSION,
            "audio_stream_count": media.audio_stream_count,
        }
        settings_hash = _hash_settings(settings)

        if not bypass_cache:
            cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
            if cached:
                runs.append(cached)
                continue

        job_registry.update_progress(
            job_id,
            stage="Loading models",
            total_duration_s=media.duration_s,
            indeterminate=True,
            cache_status="fresh",
        )
        t0 = time.perf_counter()
        raw_dets, frame_count, last_ts_s, was_cancelled, inline_scenes, scan_profile = _scan_video_ffmpeg_pipe(
            media=media,
            detector=vis_det,
            sample_fps=mode_cfg.sample_fps,
            min_confidence=scan_min_conf,
            skip_frame_noref=mode_cfg.skip_frame_noref,
            cancel_event=cancel_event,
            job_id=job_id,
        )

        # Atomic fresh re-analysis: if user bypassed cache and cancelled mid-way,
        # keep previously valid completed events intact instead of corrupting them.
        if was_cancelled and bypass_cache and db.list_runs_for_media(media.id):
            continue

        if not was_cancelled:
            db.update_media_scenes(media.id, inline_scenes)
            media.scene_boundaries = inline_scenes

        scene_list = media.scene_boundaries if req.respect_scene_boundaries else []
        run_id = str(uuid.uuid4())

        # Pass 1 merge (use Persistent Person-Centric Tracker for NudeNet so censorship
        # stays locked on the same visible person across pose changes & temporary drops!)
        t_merge = time.perf_counter()
        if isinstance(vis_det, NudeNetAdapter) and not was_cancelled:
            job_registry.update_progress(job_id, stage="Person tracking", indeterminate=True)
        persistent_evs = (
            _run_persistent_person_pass(
                media=media,
                raw_dets=raw_dets,
                scene_list=scene_list,
                sample_fps=mode_cfg.sample_fps,
                run_id=run_id,
                source_model=info.id,
                req=req,
                cancel_event=cancel_event,
                job_id=job_id,
            )
            if isinstance(vis_det, NudeNetAdapter) and not was_cancelled
            else None
        )
        if persistent_evs is not None:
            pass1_events = persistent_evs
            if mode_cfg.adaptive_refine and isinstance(vis_det, NudeNetAdapter) and not was_cancelled:
                pass1_events = _refine_event_boundaries_dense(
                    media=media,
                    events=pass1_events,
                    nudenet=vis_det,
                    scene_boundaries=scene_list,
                    refine_fps=max(6.0, min(12.0, mode_cfg.refine_fps)),
                    cancel_event=cancel_event,
                )
        else:
            pass1_events = merge_visual_detections(
                detections=raw_dets,
                media_id=media.id,
                run_id=run_id,
                source_model=info.id,
                duration_s=media.duration_s,
                frame_width=media.width,
                frame_height=media.height,
                sample_fps=mode_cfg.sample_fps,
                min_confidence=req.min_confidence,
                max_gap_s=req.max_gap_s,
                pad_s=req.pad_s,
                region_margin_pct=req.region_margin_pct,
                region_margin_px=req.region_margin_px,
                scene_boundaries=scene_list,
            )
        merge_ms = (time.perf_counter() - t_merge) * 1000.0

        # Pass 2: Adaptive full-decode refinement around detected/uncertain intervals & nearby scene cuts
        refine_ms = 0.0
        refine_frames = 0
        final_events = pass1_events
        if (
            mode_cfg.adaptive_refine
            and not was_cancelled
            and len(pass1_events) > 0
            and mode_cfg.refine_fps > mode_cfg.sample_fps
        ):
            job_registry.update_progress(job_id, stage="Refining detected & uncertain boundaries…")
            t_ref = time.perf_counter()
            refine_windows = _build_refinement_windows(
                pass1_events,
                scene_list,
                media.duration_s,
                margin_s=max(0.5, 1.0 / mode_cfg.sample_fps),
                max_windows=24,
            )
            # Replace Pass 1 detections inside refinement windows with the denser Pass 2 detections
            # (prevents duplicate overlapping events from stacking Pass 1 + Pass 2 timestamps)
            combined_dets = [
                d
                for d in raw_dets
                if not any(w.start_s <= d.timestamp_s <= w.end_s for w in refine_windows)
            ]
            for win in refine_windows:
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    break
                rd, rf, _, r_cancel, _, _ = _scan_video_ffmpeg_pipe(
                    media=media,
                    detector=vis_det,
                    sample_fps=mode_cfg.refine_fps,
                    min_confidence=scan_min_conf,
                    skip_frame_noref=False,  # Always full decode during boundary refinement!
                    start_s=win.start_s,
                    end_s=win.end_s,
                    cancel_event=cancel_event,
                    job_id=None,
                )
                combined_dets.extend(rd)
                refine_frames += rf
                if r_cancel:
                    was_cancelled = True
                    break

            refine_ms = (time.perf_counter() - t_ref) * 1000.0
            if not was_cancelled and refine_frames > 0:
                t_m2 = time.perf_counter()
                ref_persistent = (
                    _run_persistent_person_pass(
                        media=media,
                        raw_dets=combined_dets,
                        scene_list=scene_list,
                        sample_fps=mode_cfg.refine_fps,
                        run_id=run_id,
                        source_model=info.id,
                        req=req,
                        cancel_event=cancel_event,
                    )
                    if isinstance(vis_det, NudeNetAdapter)
                    else None
                )
                if ref_persistent is not None:
                    final_events = ref_persistent
                else:
                    final_events = merge_visual_detections(
                        detections=combined_dets,
                        media_id=media.id,
                        run_id=run_id,
                        source_model=info.id,
                        duration_s=media.duration_s,
                        frame_width=media.width,
                        frame_height=media.height,
                        sample_fps=mode_cfg.refine_fps,
                        min_confidence=req.min_confidence,
                        max_gap_s=req.max_gap_s,
                        pad_s=req.pad_s,
                        region_margin_pct=req.region_margin_pct,
                        region_margin_px=req.region_margin_px,
                        scene_boundaries=scene_list,
                    )
                merge_ms += (time.perf_counter() - t_m2) * 1000.0

        analyzed_end = round(min(media.duration_s, last_ts_s), 3) if was_cancelled else media.duration_s
        analyzed_intervals = (
            [TimeInterval(start_s=0.0, end_s=analyzed_end)] if analyzed_end > 0.0 else []
        )

        t_db = time.perf_counter()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        run_rec = AnalysisRunRecord(
            id=run_id,
            media_id=media.id,
            fingerprint=media.fingerprint,
            detector_id=info.id,
            model_version=info.model_version,
            settings_hash=settings_hash,
            settings=settings,
            status="cancelled" if was_cancelled else "completed",
            cached=False,
            event_count=len(final_events),
            duration_ms=elapsed_ms,
            frame_count=frame_count + refine_frames,
            analyzed_intervals=analyzed_intervals,
            created_at=utc_now(),
        )
        db.save_analysis_run(run_rec)
        db.replace_events_for_detector(media.id, info.id, final_events)
        db_ms = round((time.perf_counter() - t_db) * 1000.0, 2)

        if stage_timings is not None:
            stage_timings["mode"] = mode_cfg.mode.value
            stage_timings["decode_ms"] = scan_profile["decode_ms"]
            stage_timings["inference_ms"] = scan_profile["inference_ms"]
            stage_timings["person_seg_ms"] = scan_profile.get("person_seg_ms", 0.0)
            stage_timings["person_seg_frames"] = scan_profile.get("person_seg_frames", 0)
            stage_timings["adaptive_refine_ms"] = round(refine_ms, 2)
            stage_timings["merge_track_ms"] = round(merge_ms, 2)
            stage_timings["db_write_ms"] = db_ms
            stage_timings["decode_backend"] = scan_profile["decode_backend"]
            stage_timings["total_frames"] = frame_count + refine_frames

        runs.append(run_rec)

    # Apply canonical multimodal evidence fusion across all persisted visual + audio + subtitle events
    raw_all = db.list_events(media.id)
    fused_all = fuse_multimodal_events(raw_all, scene_boundaries=media.scene_boundaries)
    return runs, fused_all


def run_shared_visual_and_parallel_audio(
    db: Database,
    media: MediaItem,
    req: AnalysisRequest,
    cancel_event: threading.Event | None = None,
    stage_timings: dict[str, Any] | None = None,
    job_id: str | None = None,
) -> tuple[list[AnalysisRunRecord], list[EventRecord]]:
    """
    Production single-pass shared-decode visual + parallel audio pipeline:
    - Decodes the video ONCE via NVDEC/CPU FFmpeg pipe and feeds every 16-frame batch
      simultaneously to NudeNet (with selective on-demand SSDLite whole-person elevation)
      AND MobileCLIP2-S0 (with full-video shot-aware temporal hysteresis).
    - Runs audio detectors (subtitle_profanity, whisper_profanity, nonverbal_audio_ast)
      concurrently in a background worker thread while visual GPU inference runs.
    - Reports exact per-stage timings separately (decode, nudenet, mobileclip2,
      person_seg, tracking, audio_parallel, fusion, db_write).
    """
    t_wall0 = time.perf_counter()
    mode_cfg = resolve_analysis_mode(req, media_fps=media.fps)
    bypass_cache = req.force_rerun or (not req.use_cache)
    job_registry.update_progress(
        job_id,
        stage="Preparing media",
        total_duration_s=media.duration_s,
        indeterminate=True,
        cache_status="fresh" if bypass_cache else "cached",
    )
    audio_ids = [
        d for d in req.detector_ids
        if d in (SubtitleProfanityDetector.DETECTOR_ID, WhisperProfanityDetector.DETECTOR_ID, NonVerbalAudioAdapter.DETECTOR_ID, ClapIpaKwsAdapter.DETECTOR_ID)
    ]
    visual_ids = [d for d in req.detector_ids if d not in audio_ids]

    shared_settings_hash = _hash_settings({
        "shared": True,
        "mode": mode_cfg.mode.value,
        "fps": mode_cfg.sample_fps,
        "min_conf": req.min_confidence,
        "scene_detect_version": SCENE_DETECT_VERSION,
        "tracker_version": TRACKER_VERSION,
        "renderer_version": RENDERER_VERSION,
        "audio_stream_count": media.audio_stream_count,
    })

    # Fast cache reuse across all requested visual + audio detectors when Use Cached is enabled!
    if not bypass_cache and visual_ids:
        cached_vis: list[AnalysisRunRecord] = []
        for vid in visual_ids:
            vdet = get_visual_detector(vid)
            vinfo = vdet.info()
            c_run = db.find_cached_run(media.fingerprint, vinfo.id, vinfo.model_version, shared_settings_hash)
            if c_run:
                cached_vis.append(c_run)
        if len(cached_vis) == len(visual_ids):
            a_runs: list[AnalysisRunRecord] = []
            if audio_ids:
                a_runs, _ = run_analysis(db, media, req.model_copy(update={"detector_ids": audio_ids}), cancel_event=cancel_event, job_id=None)
            all_r = cached_vis + a_runs
            fused_cached = fuse_multimodal_events(db.list_events(media.id), scene_boundaries=media.scene_boundaries)
            job_registry.update_progress(job_id, stage="Using cached analysis", progress_pct=100.0, indeterminate=False, cache_status="cached")
            return all_r, fused_cached

    runs: list[AnalysisRunRecord] = []
    audio_timings: dict[str, float] = {}

    def _run_audio_branch() -> list[AnalysisRunRecord]:
        if not audio_ids:
            return []
        ta0 = time.perf_counter()
        sub_req = req.model_copy(update={"detector_ids": audio_ids})
        a_runs, _ = run_analysis(db, media, sub_req, cancel_event=cancel_event, job_id=None)
        audio_timings["audio_branch_wall_s"] = round(time.perf_counter() - ta0, 3)
        for r in a_runs:
            audio_timings[f"audio_{r.detector_id}_ms"] = r.duration_ms
        return a_runs

    # Launch audio branch in parallel with single-pass visual branch!
    with ThreadPoolExecutor(max_workers=1) as pool:
        audio_future = pool.submit(_run_audio_branch)

        if len(visual_ids) >= 2 and set(visual_ids) <= {NudeNetAdapter.DETECTOR_ID, SemanticTemporalAdapter.DETECTOR_ID, ClipContextAdapter.DETECTOR_ID}:
            # True single-pass shared FFmpeg decode across NudeNet + Semantic classifier!
            scan_w, scan_h = _compute_scan_dims(media.width, media.height, max_width=320)
            frame_bytes = scan_w * scan_h * 3
            try_cuda = media.width >= 960 and media.duration_s >= 15.0
            backends = [True, False] if try_cuda else [False]

            nudenet = get_visual_detector(NudeNetAdapter.DETECTOR_ID) if NudeNetAdapter.DETECTOR_ID in visual_ids else None
            sem_id = SemanticTemporalAdapter.DETECTOR_ID if SemanticTemporalAdapter.DETECTOR_ID in visual_ids else (
                ClipContextAdapter.DETECTOR_ID if ClipContextAdapter.DETECTOR_ID in visual_ids else None
            )
            sem_det = get_visual_detector(sem_id) if sem_id else None
            pseg = get_person_segmenter("ssdlite") if nudenet is not None else None

            nn_raw: list[RawFrameDetection] = []
            sem_scores: list[FrameSemanticScore] = []
            clip_raw: list[RawFrameDetection] = []
            inline_scenes: list[float] = []
            decode_s = nn_s = sem_s = pseg_s = 0.0
            pseg_frames = 0
            processed = 0
            was_cancelled = False
            backend_used = "none"

            for use_cuda in backends:
                backend_used = (
                    ("ffmpeg_cuda_noref" if mode_cfg.skip_frame_noref else "ffmpeg_cuda_full")
                    if use_cuda
                    else ("ffmpeg_cpu_noref" if mode_cfg.skip_frame_noref else "ffmpeg_cpu_full")
                )
                cmd = _build_ffmpeg_scan_cmd(
                    media, mode_cfg.sample_fps, scan_w, scan_h, use_cuda=use_cuda, skip_frame_noref=mode_cfg.skip_frame_noref
                )
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                assert proc.stdout is not None
                b_frames: list[np.ndarray] = []
                b_ts: list[float] = []
                b_idx: list[int] = []
                prev_gray: np.ndarray | None = None
                processed = 0

                def _flush() -> None:
                    nonlocal nn_s, sem_s, pseg_s, pseg_frames
                    if not b_frames:
                        return
                    if nudenet is not None:
                        t0 = time.perf_counter()
                        ndets = nudenet.detect_batch(
                            b_frames, b_ts, b_idx,
                            min_confidence=max(0.14, req.min_confidence * 0.45),
                            target_w=media.width, target_h=media.height,
                        )
                        nn_s += time.perf_counter() - t0
                        nn_raw.extend(ndets)
                    if sem_det is not None:
                        t1 = time.perf_counter()
                        if isinstance(sem_det, SemanticTemporalAdapter):
                            sem_scores.extend(sem_det.score_batch(b_frames, b_ts, b_idx))
                        else:
                            clip_raw.extend(sem_det.detect_batch(b_frames, b_ts, b_idx, min_confidence=req.min_confidence))
                        sem_s += time.perf_counter() - t1
                    b_frames.clear()
                    b_ts.clear()
                    b_idx.clear()

                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            was_cancelled = True
                            proc.terminate()
                            break
                        td0 = time.perf_counter()
                        buf = proc.stdout.read(frame_bytes)
                        decode_s += time.perf_counter() - td0
                        if len(buf) < frame_bytes:
                            break
                        fr = np.frombuffer(buf, dtype=np.uint8).reshape((scan_h, scan_w, 3)).copy()
                        ts = round(min(media.duration_s, (processed + 0.5) / float(mode_cfg.sample_fps)), 3)
                        tg = cv2.cvtColor(fr[::4, ::4], cv2.COLOR_BGR2GRAY)
                        if prev_gray is not None:
                            if float(np.mean(np.abs(tg.astype(np.int16) - prev_gray.astype(np.int16)))) >= 34.0:
                                h1 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
                                h2 = cv2.calcHist([tg], [0], None, [32], [0, 256])
                                if float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)) < 0.65:
                                    if not inline_scenes or ts - inline_scenes[-1] >= 1.0:
                                        inline_scenes.append(ts)
                        prev_gray = tg
                        b_frames.append(fr)
                        b_ts.append(ts)
                        b_idx.append(processed)
                        processed += 1
                        if len(b_frames) >= 16:
                            _flush()
                            job_registry.update_progress(
                                job_id,
                                stage="Visual screening",
                                processed_frames=processed,
                                total_frames_est=max(processed, int(round(media.duration_s * mode_cfg.sample_fps))),
                                analyzed_duration_s=ts,
                                total_duration_s=media.duration_s,
                                indeterminate=False,
                                cache_status="fresh",
                            )
                    _flush()
                finally:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=2)
                if use_cuda and processed == 0 and not was_cancelled:
                    continue
                break

            if not was_cancelled:
                db.update_media_scenes(media.id, inline_scenes)
                media.scene_boundaries = inline_scenes

            t_track0 = time.perf_counter()
            scene_list = media.scene_boundaries if req.respect_scene_boundaries else []
            if nudenet is not None:
                info_n = nudenet.info()
                rid = str(uuid.uuid4())
                if not was_cancelled:
                    job_registry.update_progress(
                        job_id,
                        stage="Person tracking",
                        progress_pct=0.0,
                        indeterminate=True,
                    )
                evs_n = _run_persistent_person_pass(
                    media=media,
                    raw_dets=nn_raw,
                    scene_list=scene_list,
                    sample_fps=mode_cfg.sample_fps,
                    run_id=rid,
                    source_model=info_n.id,
                    req=req,
                    cancel_event=cancel_event,
                    job_id=job_id,
                )
                if evs_n is not None and mode_cfg.adaptive_refine and not was_cancelled:
                    job_registry.update_progress(
                        job_id,
                        stage="Refining detections",
                        indeterminate=True,
                    )
                    evs_n = _refine_event_boundaries_dense(
                        media=media,
                        events=evs_n,
                        nudenet=nudenet,
                        scene_boundaries=scene_list,
                        refine_fps=max(6.0, min(12.0, mode_cfg.refine_fps)),
                        cancel_event=cancel_event,
                    )
                if evs_n is None:
                    evs_n = merge_visual_detections(
                        nn_raw, media.id, rid, info_n.id, media.duration_s, media.width, media.height,
                        sample_fps=mode_cfg.sample_fps, min_confidence=req.min_confidence,
                        max_gap_s=req.max_gap_s, pad_s=req.pad_s, scene_boundaries=scene_list,
                    )
                r_n = AnalysisRunRecord(
                    id=rid, media_id=media.id, fingerprint=media.fingerprint, detector_id=info_n.id,
                    model_version=info_n.model_version, settings_hash=shared_settings_hash,
                    settings={
                        "analysis_mode": mode_cfg.mode.value,
                        "sample_fps": mode_cfg.sample_fps,
                        "shared_decode": True,
                        "scene_detect_version": SCENE_DETECT_VERSION,
                        "tracker_version": TRACKER_VERSION,
                    },
                    status="cancelled" if was_cancelled else "completed", cached=False,
                    event_count=len(evs_n), duration_ms=round((decode_s + nn_s + pseg_s) * 1000.0, 2),
                    frame_count=processed, analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)], created_at=utc_now(),
                )
                if not (was_cancelled and bypass_cache and db.list_runs_for_media(media.id)):
                    db.save_analysis_run(r_n)
                    db.replace_events_for_detector(media.id, info_n.id, evs_n, preserve_manual=True)
                runs.append(r_n)

            if sem_det is not None:
                info_s = sem_det.info()
                rid_s = str(uuid.uuid4())
                if isinstance(sem_det, SemanticTemporalAdapter):
                    sem_dets = apply_temporal_hysteresis(
                        sem_scores, scene_boundaries=scene_list,
                        enter_margin=sem_det.enter_margin, stay_margin=sem_det.stay_margin,
                        min_enter_prob=req.min_confidence,
                    )
                else:
                    sem_dets = clip_raw
                evs_s = merge_visual_detections(
                    sem_dets, media.id, rid_s, info_s.id, media.duration_s, media.width, media.height,
                    sample_fps=mode_cfg.sample_fps, min_confidence=req.min_confidence,
                    max_gap_s=req.max_gap_s, pad_s=req.pad_s, scene_boundaries=scene_list,
                )
                r_s = AnalysisRunRecord(
                    id=rid_s, media_id=media.id, fingerprint=media.fingerprint, detector_id=info_s.id,
                    model_version=info_s.model_version, settings_hash=shared_settings_hash,
                    settings={
                        "analysis_mode": mode_cfg.mode.value,
                        "sample_fps": mode_cfg.sample_fps,
                        "shared_decode": True,
                        "scene_detect_version": SCENE_DETECT_VERSION,
                        "tracker_version": TRACKER_VERSION,
                    },
                    status="cancelled" if was_cancelled else "completed", cached=False,
                    event_count=len(evs_s), duration_ms=round(sem_s * 1000.0, 2),
                    frame_count=processed, analyzed_intervals=[TimeInterval(start_s=0.0, end_s=media.duration_s)], created_at=utc_now(),
                )
                if not (was_cancelled and bypass_cache and db.list_runs_for_media(media.id)):
                    db.save_analysis_run(r_s)
                    db.replace_events_for_detector(media.id, info_s.id, evs_s, preserve_manual=True)
                runs.append(r_s)

            track_ms = round((time.perf_counter() - t_track0) * 1000.0, 2)
            if stage_timings is not None:
                stage_timings.update({
                    "shared_decode_s": round(decode_s, 3),
                    "nudenet_infer_s": round(nn_s, 3),
                    "semantic_infer_s": round(sem_s, 3),
                    "person_seg_s": round(pseg_s, 3),
                    "person_seg_frames": pseg_frames,
                    "tracking_merge_ms": track_ms,
                    "frames_decoded": processed,
                    "decode_backend": backend_used,
                })
        elif visual_ids:
            v_req = req.model_copy(update={"detector_ids": visual_ids})
            v_runs, _ = run_analysis(db, media, v_req, cancel_event=cancel_event, stage_timings=stage_timings, job_id=job_id)
            runs.extend(v_runs)

        # Collect parallel audio runs (report live stage if audio is still finishing!)
        if not audio_future.done():
            job_registry.update_progress(
                job_id,
                stage="Audio analysis",
                indeterminate=True,
            )
        runs.extend(audio_future.result())

    job_registry.update_progress(
        job_id,
        stage="Preparing censorship manifest",
        indeterminate=True,
    )
    t_fuse0 = time.perf_counter()
    fused = fuse_multimodal_events(
        db.list_events(media.id),
        scene_boundaries=media.scene_boundaries,
        duration_s=media.duration_s,
    )
    from veil.detectors.registry import release_heavy_vram
    release_heavy_vram(unload_models=False)
    if stage_timings is not None:
        stage_timings.update(audio_timings)
        stage_timings["fusion_ms"] = round((time.perf_counter() - t_fuse0) * 1000.0, 2)
        stage_timings["total_wall_s"] = round(time.perf_counter() - t_wall0, 3)
    return runs, fused


def _build_refinement_windows(
    events: list[EventRecord],
    scene_boundaries: list[float],
    duration_s: float,
    margin_s: float = 0.6,
    max_windows: int = 24,
) -> list[TimeInterval]:
    """
    Build merged refinement windows around detected events, uncertain intervals,
    and scene transitions adjacent to detections.
    Note: Adaptive refinement sharpens timestamps/coverage of detected events,
    but cannot discover isolated short events missed entirely in Pass 1.
    """
    raw: list[TimeInterval] = []
    for ev in events:
        extra = margin_s * 1.5 if ev.uncertain else margin_s
        s = max(0.0, ev.start_s - extra)
        e = min(duration_s, ev.end_s + extra)
        raw.append(TimeInterval(start_s=round(s, 3), end_s=round(e, 3)))
        # Include adjacent scene transitions within 1.5s of a detection
        for sc in scene_boundaries:
            if abs(sc - ev.start_s) <= 1.5 or abs(sc - ev.end_s) <= 1.5:
                raw.append(
                    TimeInterval(
                        start_s=round(max(0.0, sc - 0.8), 3),
                        end_s=round(min(duration_s, sc + 0.8), 3),
                    )
                )
    merged = merge_intervals(raw, eps=0.25)
    return merged[:max_windows]


def _compute_scan_dims(width: int, height: int, max_width: int = 320) -> tuple[int, int]:
    if width <= max_width:
        return width - (width % 2), height - (height % 2)
    scale = max_width / float(width)
    sw = max_width - (max_width % 2)
    sh = max(2, int(round(height * scale)))
    sh = sh - (sh % 2)
    return sw, sh


def _build_ffmpeg_scan_cmd(
    media: MediaItem,
    sample_fps: float,
    scan_w: int,
    scan_h: int,
    use_cuda: bool,
    skip_frame_noref: bool,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[str]:
    skip_args = ["-skip_frame", "noref"] if skip_frame_noref else []
    seek_args = ["-ss", f"{start_s:.3f}"] if start_s > 0.0 else []
    dur_args = ["-t", f"{max(0.1, end_s - start_s):.3f}"] if end_s is not None else []

    if use_cuda:
        return [
            "ffmpeg",
            "-v",
            "error",
            *skip_args,
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            *seek_args,
            "-i",
            media.file_path,
            *dur_args,
            "-an",
            "-sn",
            "-vf",
            f"fps={sample_fps:.4f},scale_cuda={scan_w}:{scan_h}:format=nv12,hwdownload,format=nv12",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]

    return [
        "ffmpeg",
        "-v",
        "error",
        *skip_args,
        "-threads",
        "0",
        *seek_args,
        "-i",
        media.file_path,
        *dur_args,
        "-an",
        "-sn",
        "-vf",
        f"fps={sample_fps:.4f},scale={scan_w}:{scan_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]


def _scan_video_ffmpeg_pipe(
    media: MediaItem,
    detector,
    sample_fps: float,
    min_confidence: float,
    skip_frame_noref: bool = False,
    start_s: float = 0.0,
    end_s: float | None = None,
    cancel_event: threading.Event | None = None,
    job_id: str | None = None,
    batch_size: int = 16,
) -> tuple[list[RawFrameDetection], int, float, bool, list[float], dict]:
    is_batched = isinstance(detector, (NudeNetAdapter, ClipContextAdapter, SemanticTemporalAdapter))
    max_w = 320 if is_batched else min(media.width, 640)
    scan_w, scan_h = _compute_scan_dims(media.width, media.height, max_width=max_w)
    frame_bytes = scan_w * scan_h * 3
    span_s = (end_s - start_s) if end_s is not None else max(0.1, media.duration_s - start_s)
    total_frames_est = max(1, int(round(span_s * sample_fps)))

    try_cuda = media.width >= 960 and span_s >= 15.0
    backends = [True, False] if try_cuda else [False]

    for use_cuda in backends:
        backend_label = (
            ("ffmpeg_cuda_noref" if skip_frame_noref else "ffmpeg_cuda_full")
            if use_cuda
            else ("ffmpeg_cpu_noref" if skip_frame_noref else "ffmpeg_cpu_full")
        )
        cmd = _build_ffmpeg_scan_cmd(
            media,
            sample_fps,
            scan_w,
            scan_h,
            use_cuda=use_cuda,
            skip_frame_noref=skip_frame_noref,
            start_s=start_s,
            end_s=end_s,
        )
        job_registry.update_progress(
            job_id,
            stage=f"Scanning video ({'GPU' if use_cuda else 'CPU'}, {'fast-skip' if skip_frame_noref else 'full decode'})…",
            processed_frames=0,
            total_frames_est=total_frames_est,
        )

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None

        raw_detections: list[RawFrameDetection] = []
        semantic_scores: list[FrameSemanticScore] = []
        inline_scenes: list[float] = []
        prev_gray: np.ndarray | None = None
        is_semantic = isinstance(detector, SemanticTemporalAdapter)
        is_nudenet = isinstance(detector, NudeNetAdapter)
        person_seg_s = 0.0
        person_frames = 0

        batch_frames: list[np.ndarray] = []
        batch_ts: list[float] = []
        batch_idx: list[int] = []

        processed = 0
        last_ts = start_s
        was_cancelled = False
        decode_s = 0.0
        infer_s = 0.0
        sx = media.width / float(scan_w)
        sy = media.height / float(scan_h)

        def flush_batch() -> None:
            nonlocal infer_s, person_seg_s, person_frames
            if not batch_frames:
                return
            ti0 = time.perf_counter()
            if is_semantic:
                semantic_scores.extend(detector.score_batch(batch_frames, batch_ts, batch_idx))
            elif is_batched:
                dets = detector.detect_batch(
                    batch_frames,
                    batch_ts,
                    batch_idx,
                    min_confidence=min_confidence,
                    target_w=media.width,
                    target_h=media.height,
                )
                # Selective on-demand whole-person localization ONLY on flagged anatomical frames
                if is_nudenet and dets:
                    tp0 = time.perf_counter()
                    try:
                        pseg = get_person_segmenter("ssdlite")
                        by_fidx: dict[int, list[RawFrameDetection]] = {}
                        for d in dets:
                            if d.box is not None and d.category in ("nudity_explicit", "nudity_partial", "revealing_clothing"):
                                by_fidx.setdefault(d.frame_index, []).append(d)
                        frame_lookup = {fidx: fr for fr, fidx in zip(batch_frames, batch_idx)}
                        for fidx, fdets in by_fidx.items():
                            fr = frame_lookup.get(fidx)
                            if fr is not None:
                                pseg.elevate_detections_to_persons(fr, fdets, media.width, media.height)
                                person_frames += 1
                    except Exception:
                        pass
                    person_seg_s += time.perf_counter() - tp0
                raw_detections.extend(dets)
            else:
                for fr, ts, fidx in zip(batch_frames, batch_ts, batch_idx):
                    dets = detector.detect_frame(fr, ts, fidx, min_confidence=min_confidence)
                    if sx != 1.0 or sy != 1.0:
                        for d in dets:
                            if d.box is not None:
                                bx, by, bw, bh = d.box
                                d.box = (
                                    int(round(bx * sx)),
                                    int(round(by * sy)),
                                    int(round(bw * sx)),
                                    int(round(bh * sy)),
                                )
                    raw_detections.extend(dets)
            infer_s += time.perf_counter() - ti0
            batch_frames.clear()
            batch_ts.clear()
            batch_idx.clear()
            job_registry.update_progress(
                job_id,
                processed_frames=processed,
                total_frames_est=total_frames_est,
            )

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    was_cancelled = True
                    proc.terminate()
                    break

                td0 = time.perf_counter()
                buf = proc.stdout.read(frame_bytes)
                decode_s += time.perf_counter() - td0

                if len(buf) < frame_bytes:
                    break

                frame = np.frombuffer(buf, dtype=np.uint8).reshape((scan_h, scan_w, 3)).copy()
                ts = round(min(media.duration_s, start_s + (processed + 0.5) / float(sample_fps)), 3)
                last_ts = ts

                if start_s == 0.0 and end_s is None:
                    tiny_gray = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        mad = float(np.mean(np.abs(tiny_gray.astype(np.int16) - prev_gray.astype(np.int16))))
                        if mad >= 34.0 and (not inline_scenes or ts - inline_scenes[-1] >= 1.0):
                            h1 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
                            h2 = cv2.calcHist([tiny_gray], [0], None, [32], [0, 256])
                            corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
                            if corr < 0.65:
                                inline_scenes.append(ts)
                    prev_gray = tiny_gray

                batch_frames.append(frame)
                batch_ts.append(ts)
                batch_idx.append(processed)
                processed += 1

                if len(batch_frames) >= batch_size:
                    flush_batch()

            flush_batch()
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()

        if use_cuda and processed == 0 and not was_cancelled:
            continue

        # Apply full-video shot-aware temporal hysteresis once across all collected MobileCLIP2 scores
        if is_semantic and semantic_scores:
            raw_detections = apply_temporal_hysteresis(
                semantic_scores,
                scene_boundaries=inline_scenes or media.scene_boundaries,
                enter_margin=detector.enter_margin,
                stay_margin=detector.stay_margin,
                min_enter_prob=min_confidence,
            )

        return (
            raw_detections,
            processed,
            last_ts,
            was_cancelled,
            inline_scenes,
            {
                "decode_ms": round(decode_s * 1000.0, 2),
                "inference_ms": round(infer_s * 1000.0, 2),
                "person_seg_ms": round(person_seg_s * 1000.0, 2),
                "person_seg_frames": person_frames,
                "decode_backend": backend_label,
            },
        )

    return [], 0, start_s, False, [], {"decode_ms": 0.0, "inference_ms": 0.0, "decode_backend": "none"}
