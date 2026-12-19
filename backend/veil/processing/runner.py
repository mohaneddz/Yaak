from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
import cv2

from veil.config import DATA_DIR
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.registry import (
    get_subtitle_profanity_detector,
    get_visual_detector,
    get_whisper_profanity_detector,
)
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.models import AnalysisRequest, AnalysisRunRecord, EventRecord, MediaItem, TimeInterval
from veil.processing.merger import merge_visual_detections


def _hash_settings(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def run_analysis(
    db: Database,
    media: MediaItem,
    req: AnalysisRequest,
    cancel_event: threading.Event | None = None,
    stage_timings: dict[str, float] | None = None,
) -> tuple[list[AnalysisRunRecord], list[EventRecord]]:
    """
    Execute requested detectors on a MediaItem with fingerprint/version/settings caching,
    clean cancellation (preserving partial analyzed_intervals), and stage profiling.
    """
    runs: list[AnalysisRunRecord] = []

    for detector_id in req.detector_ids:
        if cancel_event is not None and cancel_event.is_set():
            break

        if detector_id == SubtitleProfanityDetector.DETECTOR_ID:
            if not media.subtitle_path or not Path(media.subtitle_path).exists():
                continue
            sub_det = get_subtitle_profanity_detector()
            info = sub_det.info()
            sub_bytes = Path(media.subtitle_path).read_bytes()
            sub_hash = hashlib.sha256(sub_bytes).hexdigest()[:16]
            settings = {
                "subtitle_hash": sub_hash,
                "profanity_terms": sorted(req.profanity_terms) if req.profanity_terms else "default",
            }
            settings_hash = _hash_settings(settings)

            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            events = sub_det.detect_file(
                subtitle_path=media.subtitle_path,
                media_id=media.id,
                run_id=run_id,
                terms=req.profanity_terms,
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

        if detector_id == WhisperProfanityDetector.DETECTOR_ID:
            if not media.has_audio:
                continue
            asr_det = get_whisper_profanity_detector(req.whisper_model_size)
            info = asr_det.info()
            settings = {
                "model_size": req.whisper_model_size,
                "profanity_terms": sorted(req.profanity_terms) if req.profanity_terms else "default",
            }
            settings_hash = _hash_settings(settings)

            if not req.force_rerun:
                cached = db.find_cached_run(media.fingerprint, info.id, info.model_version, settings_hash)
                if cached:
                    runs.append(cached)
                    continue

            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            srt_out = (DATA_DIR / "transcripts" / f"{media.id}_asr.srt") if not media.subtitle_path else None
            events, srt_written = asr_det.detect_media(
                video_path=media.file_path,
                media_id=media.id,
                run_id=run_id,
                terms=req.profanity_terms,
                transcript_srt_out=srt_out,
            )
            if srt_written and not media.subtitle_path:
                db.update_media_subtitle(media.id, str(srt_written))
                media.subtitle_path = str(srt_written)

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

        # Visual detector path
        vis_det = get_visual_detector(detector_id)
        info = vis_det.info()
        scan_min_conf = min(req.min_confidence, req.uncertain_min_confidence)
        settings = {
            "sample_fps": req.sample_fps,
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
        raw_dets, frame_count, last_ts_s, was_cancelled, scan_profile = _scan_video_visual(
            video_path=media.file_path,
            detector=vis_det,
            sample_fps=req.sample_fps,
            min_confidence=scan_min_conf,
            video_fps=media.fps,
            cancel_event=cancel_event,
        )

        t_merge = time.perf_counter()
        run_id = str(uuid.uuid4())
        merged = merge_visual_detections(
            detections=raw_dets,
            media_id=media.id,
            run_id=run_id,
            source_model=info.id,
            duration_s=media.duration_s,
            frame_width=media.width,
            frame_height=media.height,
            sample_fps=req.sample_fps,
            min_confidence=req.min_confidence,
            max_gap_s=req.max_gap_s,
            pad_s=req.pad_s,
            region_margin_pct=req.region_margin_pct,
            region_margin_px=req.region_margin_px,
            scene_boundaries=media.scene_boundaries if req.respect_scene_boundaries else [],
        )
        merge_ms = round((time.perf_counter() - t_merge) * 1000.0, 2)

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
            event_count=len(merged),
            duration_ms=elapsed_ms,
            frame_count=frame_count,
            analyzed_intervals=analyzed_intervals,
            created_at=utc_now(),
        )
        db.save_analysis_run(run_rec)
        db.replace_events_for_detector(media.id, info.id, merged)
        db_ms = round((time.perf_counter() - t_db) * 1000.0, 2)

        if stage_timings is not None:
            stage_timings["decode_ms"] = scan_profile["decode_ms"]
            stage_timings["inference_ms"] = scan_profile["inference_ms"]
            stage_timings["merge_track_ms"] = merge_ms
            stage_timings["db_write_ms"] = db_ms

        runs.append(run_rec)

    all_events = db.list_events(media.id)
    return runs, all_events


def _scan_video_visual(
    video_path: str,
    detector,
    sample_fps: float,
    min_confidence: float,
    video_fps: float,
    cancel_event: threading.Event | None = None,
) -> tuple[list[RawFrameDetection], int, float, bool, dict[str, float]]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for analysis: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or video_fps or 30.0
    frame_stride = max(1, int(round(native_fps / sample_fps)))

    raw_detections: list[RawFrameDetection] = []
    frame_idx = 0
    processed_frames = 0
    last_ts = 0.0
    was_cancelled = False

    decode_s = 0.0
    infer_s = 0.0

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                was_cancelled = True
                break

            td0 = time.perf_counter()
            ok = cap.grab()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                ok_ret, frame = cap.retrieve()
                decode_s += time.perf_counter() - td0
                if not ok_ret or frame is None:
                    break
                timestamp_s = frame_idx / float(native_fps)
                last_ts = timestamp_s

                ti0 = time.perf_counter()
                dets = detector.detect_frame(
                    frame_bgr=frame,
                    timestamp_s=round(timestamp_s, 3),
                    frame_index=frame_idx,
                    min_confidence=min_confidence,
                )
                infer_s += time.perf_counter() - ti0
                raw_detections.extend(dets)
                processed_frames += 1
            else:
                decode_s += time.perf_counter() - td0
            frame_idx += 1
    finally:
        cap.release()

    return (
        raw_detections,
        processed_frames,
        last_ts,
        was_cancelled,
        {
            "decode_ms": round(decode_s * 1000.0, 2),
            "inference_ms": round(infer_s * 1000.0, 2),
        },
    )
