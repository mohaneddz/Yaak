from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np

from veil.config import DATA_DIR
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.registry import (
    get_subtitle_profanity_detector,
    get_visual_detector,
    get_whisper_profanity_detector,
)
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.jobs import job_registry
from veil.media.probe import extract_best_embedded_subtitle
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
    job_id: str | None = None,
) -> tuple[list[AnalysisRunRecord], list[EventRecord]]:
    """
    Execute requested detectors on a MediaItem with fingerprint/version/settings caching,
    80x-realtime CUDA/CPU FFmpeg pipe decoding, batched visual inference, inline scene-cut
    detection, embedded MKV subtitle auto-extraction, and live job progress updates.
    """
    runs: list[AnalysisRunRecord] = []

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
            sub_bytes = Path(sub_path).read_bytes()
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

            job_registry.update_progress(job_id, stage="Scanning subtitles for profanity…")
            t0 = time.perf_counter()
            run_id = str(uuid.uuid4())
            events = sub_det.detect_file(
                subtitle_path=sub_path,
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

            job_registry.update_progress(job_id, stage="Transcribing audio with Faster-Whisper…")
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
        raw_dets, frame_count, last_ts_s, was_cancelled, inline_scenes, scan_profile = _scan_video_ffmpeg_pipe(
            media=media,
            detector=vis_det,
            sample_fps=req.sample_fps,
            min_confidence=scan_min_conf,
            cancel_event=cancel_event,
            job_id=job_id,
        )

        # Persist inline scene boundaries if none were previously detected (zero extra decode cost!)
        if not media.scene_boundaries and inline_scenes:
            db.update_media_scenes(media.id, inline_scenes)
            media.scene_boundaries = inline_scenes

        job_registry.update_progress(job_id, stage="Tracking regions & merging intervals…")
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
            stage_timings["decode_backend"] = scan_profile["decode_backend"]

        runs.append(run_rec)

    all_events = db.list_events(media.id)
    return runs, all_events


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
) -> list[str]:
    # Skip non-reference B-frames only for low-FPS movie scanning (<= 3 fps) where
    # it unlocks 80x realtime decoding on 10-bit 1080p HEVC without affecting coverage.
    skip_args = ["-skip_frame", "noref"] if (sample_fps <= 3.0 and media.duration_s >= 30.0) else []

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
            "-i",
            media.file_path,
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
        "-i",
        media.file_path,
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
    cancel_event: threading.Event | None = None,
    job_id: str | None = None,
    batch_size: int = 16,
) -> tuple[list[RawFrameDetection], int, float, bool, list[float], dict]:
    """
    High-throughput FFmpeg downscaled pipe decoder + batched detector + free inline
    scene-cut detection. Automatically uses CUDA GPU decoding + scale_cuda for HD/4K
    videos and falls back cleanly to multi-threaded CPU FFmpeg if CUDA is unavailable.
    """
    is_nudenet = isinstance(detector, NudeNetAdapter)
    # Keep full resolution for small synthetic clips (<= 640px); downscale HD/4K to 320px for NudeNet
    max_w = 320 if is_nudenet else min(media.width, 640)
    scan_w, scan_h = _compute_scan_dims(media.width, media.height, max_width=max_w)
    frame_bytes = scan_w * scan_h * 3
    total_frames_est = max(1, int(round(media.duration_s * sample_fps)))

    # Try CUDA hardware decode on HD+ videos; fall back immediately if first frame fails
    try_cuda = media.width >= 960 and media.duration_s >= 15.0
    backends = [True, False] if try_cuda else [False]

    for use_cuda in backends:
        backend_label = "ffmpeg_cuda_scale" if use_cuda else "ffmpeg_cpu_pipe"
        cmd = _build_ffmpeg_scan_cmd(media, sample_fps, scan_w, scan_h, use_cuda=use_cuda)
        job_registry.update_progress(
            job_id,
            stage=f"Scanning video ({'GPU decode' if use_cuda else 'CPU decode'})…",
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
        last_ts = 0.0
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
            if is_nudenet:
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
                ts = round(min(media.duration_s, (processed + 0.5) / float(sample_fps)), 3)
                last_ts = ts

                # Free inline scene-cut detection (~0.04 ms/frame)
                tiny_gray = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    mad = float(np.mean(np.abs(tiny_gray.astype(np.int16) - prev_gray.astype(np.int16))))
                    if mad >= 28.0 and (not inline_scenes or ts - inline_scenes[-1] >= 1.0):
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

        # If CUDA produced 0 frames (e.g., unsupported codec on GPU), fall back to CPU automatically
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

    return [], 0, 0.0, False, [], {"decode_ms": 0.0, "inference_ms": 0.0, "decode_backend": "none"}
