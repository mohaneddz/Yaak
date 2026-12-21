from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from veil.config import DATA_DIR
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.clap_ipa_kws import ClapIpaKwsAdapter
from veil.detectors.clip_context_adapter import ClipContextAdapter
from veil.detectors.nonverbal_audio import NonVerbalAudioAdapter
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.registry import (
    get_clap_ipa_kws_detector,
    get_nonverbal_audio_detector,
    get_semantic_temporal_detector,
    get_subtitle_profanity_detector,
    get_visual_detector,
    get_whisper_profanity_detector,
)
from veil.detectors.semantic_temporal import SemanticTemporalAdapter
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
from veil.processing.merger import merge_visual_detections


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
        scan_min_conf = min(req.min_confidence, req.uncertain_min_confidence)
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
        }
        settings_hash = _hash_settings(settings)

        if not req.force_rerun:
            cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
            if cached:
                runs.append(cached)
                continue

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

        if not media.scene_boundaries and inline_scenes:
            db.update_media_scenes(media.id, inline_scenes)
            media.scene_boundaries = inline_scenes

        scene_list = media.scene_boundaries if req.respect_scene_boundaries else []
        run_id = str(uuid.uuid4())

        # Pass 1 merge
        t_merge = time.perf_counter()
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
            stage_timings["adaptive_refine_ms"] = round(refine_ms, 2)
            stage_timings["merge_track_ms"] = round(merge_ms, 2)
            stage_timings["db_write_ms"] = db_ms
            stage_timings["decode_backend"] = scan_profile["decode_backend"]
            stage_timings["total_frames"] = frame_count + refine_frames

        runs.append(run_rec)

    all_events = db.list_events(media.id)
    return runs, all_events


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
        inline_scenes: list[float] = []
        prev_gray: np.ndarray | None = None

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
            nonlocal infer_s
            if not batch_frames:
                return
            ti0 = time.perf_counter()
            if is_batched:
                dets = detector.detect_batch(
                    batch_frames,
                    batch_ts,
                    batch_idx,
                    min_confidence=min_confidence,
                    target_w=media.width,
                    target_h=media.height,
                )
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
                        if mad >= 20.0 and (not inline_scenes or ts - inline_scenes[-1] >= 1.0):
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

        return (
            raw_detections,
            processed,
            last_ts,
            was_cancelled,
            inline_scenes,
            {
                "decode_ms": round(decode_s * 1000.0, 2),
                "inference_ms": round(infer_s * 1000.0, 2),
                "decode_backend": backend_label,
            },
        )

    return [], 0, start_s, False, [], {"decode_ms": 0.0, "inference_ms": 0.0, "decode_backend": "none"}
