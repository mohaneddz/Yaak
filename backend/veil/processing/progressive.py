from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from veil.config import SCENE_DETECT_VERSION, TRACKER_VERSION
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.registry import get_person_segmenter, get_visual_detector
from veil.jobs import job_registry
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisRunRecord,
    EventRecord,
    MediaItem,
    PolicyRecord,
    ReviewStatus,
    TimeInterval,
    TrackedBox,
)
from veil.policy.manifest import compile_edit_manifest, compute_coverage_report, compute_keep_segments, merge_intervals
from veil.processing.person_tracker import (
    _body_box_from_person,
    build_persistent_person_tracks,
    synthesize_persistent_person_events,
)

# Bounded LRU cache for single-frame PTS screening (key -> result dict)
_FRAME_SCREEN_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_FRAME_SCREEN_LOCK = threading.Lock()
_FRAME_SCREEN_MAX = 256


def _extract_frame_at_pts(file_path: str, timestamp_s: float) -> tuple[np.ndarray | None, float]:
    """
    Decode the video frame at exact presentation timestamp `timestamp_s` using OpenCV
    millisecond seek with fallback to frame-0 if near start. Returns (frame_bgr, actual_pts_s).
    """
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        return None, timestamp_s
    try:
        t_clamped = max(0.0, float(timestamp_s))
        if t_clamped > 0.02:
            cap.set(cv2.CAP_PROP_POS_MSEC, t_clamped * 1000.0)
        ok, frame = cap.read()
        actual_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or (t_clamped * 1000.0))
        if not ok or frame is None:
            # Fallback to keyframe slightly before target PTS
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (t_clamped - 0.5) * 1000.0))
            ok, frame = cap.read()
            actual_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or (t_clamped * 1000.0))
        return (frame if ok else None), round(actual_ms / 1000.0, 3)
    finally:
        cap.release()


def screen_frame_at_pts(
    media: MediaItem,
    timestamp_s: float,
    policy: PolicyRecord,
    enable_multiscale_crop: bool = False,
) -> dict[str, Any]:
    """
    Screen a single video frame at presentation timestamp `timestamp_s` before display.
    Uses NudeNet + selective SSDLite person elevation + optional multi-scale person crop
    for small/distant subjects, compiles canonical VisualOperations under `policy`,
    and caches bounded results in memory for instant seek/hover revisits.

    NOTE: Single-frame screening protects individual frames on open/seek/hover; it is
    NOT equivalent to continuous temporal video & audio analysis.
    """
    t0 = time.perf_counter()
    t_clamped = round(max(0.0, min(media.duration_s, float(timestamp_s))), 2)
    pol_sig = hashlib.sha256(
        json.dumps({k: v.model_dump() for k, v in policy.rules.items()}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    cache_key = f"{media.fingerprint}:{t_clamped:.2f}:{pol_sig}:{int(enable_multiscale_crop)}"

    with _FRAME_SCREEN_LOCK:
        cached = _FRAME_SCREEN_CACHE.get(cache_key)
        if cached is not None:
            _FRAME_SCREEN_CACHE.move_to_end(cache_key)
            return {**cached, "cached": True, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    frame, actual_pts = _extract_frame_at_pts(media.file_path, t_clamped)
    if frame is None:
        return {
            "timestamp_s": t_clamped,
            "actual_pts_s": t_clamped,
            "flagged": False,
            "visual_ops": [],
            "skip_frame": False,
            "cached": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "scope_note": "Single-frame check only; does not replace continuous video and audio analysis.",
        }

    nn = get_visual_detector(NudeNetAdapter.DETECTOR_ID)
    dets = nn.detect_frame(frame, timestamp_s=actual_pts, frame_index=0, min_confidence=0.28)

    pseg = None
    try:
        pseg = get_person_segmenter("ssdlite")
        pseg.min_person_conf = min(pseg.min_person_conf, 0.32)
    except Exception:
        pseg = None

    # Selective multi-scale person-crop rescue for small/distant subjects missed by full-frame 320n!
    if enable_multiscale_crop and not dets and pseg is not None:
        try:
            persons = pseg.detect_persons(frame)
            h_img, w_img = frame.shape[:2]
            for pr in persons[:3]:
                px, py, pw, ph = pr.box
                area_frac = (pw * ph) / float(max(1, w_img * h_img))
                if 0.015 <= area_frac <= 0.35 and pw >= 24 and ph >= 32:
                    # Pad crop slightly & run NudeNet on the zoomed-in person crop
                    mx, my = int(pw * 0.15), int(ph * 0.10)
                    cx1, cy1 = max(0, px - mx), max(0, py - my)
                    cx2, cy2 = min(w_img, px + pw + mx), min(h_img, py + ph + my)
                    crop = frame[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        cdets = nn.detect_frame(crop, timestamp_s=actual_pts, frame_index=0, min_confidence=0.38)
                        for cd in cdets:
                            if cd.box is not None:
                                bx, by, bw, bh = cd.box
                                cd.box = (cx1 + bx, cy1 + by, bw, bh)
                                cd.metadata["multiscale_crop"] = True
                                cd.metadata["person_box"] = [px, py, pw, ph]
                                cd.metadata["person_localized"] = True
                                dets.append(cd)
        except Exception:
            pass

    if dets and pseg is not None:
        try:
            unloc = [d for d in dets if not d.metadata.get("person_box")]
            if unloc:
                pseg.elevate_detections_to_persons(frame, unloc, media.width, media.height)
        except Exception:
            pass

    sx = media.width / float(max(1, frame.shape[1]))
    sy = media.height / float(max(1, frame.shape[0]))
    temp_events: list[EventRecord] = []
    win_start = round(max(0.0, actual_pts - 0.18), 3)
    win_end = round(min(media.duration_s, max(actual_pts + 0.35, win_start + 0.25)), 3)

    for idx, d in enumerate(dets):
        if d.box is None:
            continue
        bx, by, bw, bh = d.box
        sbx, sby, sbw, sbh = int(round(bx * sx)), int(round(by * sy)), int(round(bw * sx)), int(round(bh * sy))
        pbox = d.metadata.get("person_box")
        meta: dict[str, Any] = {"single_frame_screen": True, "multiscale_crop": bool(d.metadata.get("multiscale_crop"))}
        if pbox:
            px, py, pw, ph = pbox
            if not d.metadata.get("person_localized") or d.metadata.get("multiscale_crop"):
                px, py, pw, ph = int(round(px * sx)), int(round(py * sy)), int(round(pw * sx)), int(round(ph * sy))
            meta["person_regions"] = [
                {"timestamp_s": actual_pts, "x": px, "y": py, "w": pw, "h": ph, "confidence": d.confidence, "interpolated": False}
            ]
            bbx, bby, bbw, bbh = _body_box_from_person((px, py, pw, ph), media.width, media.height)
            meta["body_regions"] = [
                {"timestamp_s": actual_pts, "x": bbx, "y": bby, "w": bbw, "h": bbh, "confidence": d.confidence, "interpolated": False}
            ]
        temp_events.append(
            EventRecord(
                id=f"sf-{idx}-{int(actual_pts*100)}",
                media_id=media.id,
                run_id="single_frame_screen",
                category=d.category,
                raw_label=d.raw_label,
                start_s=win_start,
                end_s=win_end,
                confidence=d.confidence,
                source_model=NudeNetAdapter.DETECTOR_ID,
                tracked_regions=[
                    TrackedBox(timestamp_s=actual_pts, x=sbx, y=sby, w=sbw, h=sbh, confidence=d.confidence)
                ],
                review_status=ReviewStatus.CONFIRMED,
                metadata=meta,
            )
        )

    man = compile_edit_manifest(media, temp_events, policy)
    result = {
        "timestamp_s": t_clamped,
        "actual_pts_s": actual_pts,
        "flagged": len(man.visual_ops) > 0 or len(man.skip_intervals) > 0,
        "visual_ops": [op.model_dump() for op in man.visual_ops],
        "skip_frame": len(man.skip_intervals) > 0,
        "skip_first_frame": len(man.skip_intervals) > 0,
        "cached": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "scope_note": "Single-frame check only; does not replace continuous video and audio analysis.",
    }
    with _FRAME_SCREEN_LOCK:
        _FRAME_SCREEN_CACHE[cache_key] = result
        while len(_FRAME_SCREEN_CACHE) > _FRAME_SCREEN_MAX:
            _FRAME_SCREEN_CACHE.popitem(last=False)
    return result


# ---------------------------------------------------------------------------
# Asynchronous Lookahead Progressive Analysis Manager
# ---------------------------------------------------------------------------

@dataclass
class LookaheadState:
    media_id: str
    target_start_s: float = 0.0
    target_end_s: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    job_id: str | None = None
    running: bool = False
    last_error: str | None = None
    chunks_completed: int = 0


class ProgressiveLookaheadManager:
    """
    Coordinates prioritized, seek-reprioritized asynchronous lookahead analysis.
    - Analyzes upcoming [t, t + window_s] chunks with 1.0 s overlap for seamless
      cross-chunk person continuity.
    - Cancels obsolete in-flight chunks when the user seeks away.
    - Persists completed chunk intervals directly into `analysis_runs` so lookahead
      results accumulate toward full-video coverage without redundant recomputation.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, LookaheadState] = {}

    def cancel_for_media(self, media_id: str) -> None:
        with self._lock:
            st = self._states.get(media_id)
            if st is not None:
                st.cancel_event.set()
                if st.job_id:
                    job_registry.cancel_job(st.job_id)

    def _run_chunk(
        self,
        db: Database,
        media: MediaItem,
        chunk_start_s: float,
        chunk_end_s: float,
        cancel_event: threading.Event,
        sample_fps: float = 2.0,
        job_id: str | None = None,
    ) -> list[EventRecord]:
        """Run visual + persistent person tracking on [chunk_start_s, chunk_end_s]."""
        if cancel_event.is_set() or chunk_end_s <= chunk_start_s + 0.05:
            return []

        nn = get_visual_detector(NudeNetAdapter.DETECTOR_ID)
        pseg = get_person_segmenter("ssdlite")
        pseg.min_person_conf = min(pseg.min_person_conf, 0.30)
        pseg.ensure_loaded()

        # Left overlap of 1.0s maintains cross-chunk person identity continuity
        read_start = max(0.0, chunk_start_s - 1.0)
        cap = cv2.VideoCapture(media.file_path)
        if not cap.isOpened():
            return []

        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or media.fps or 25.0)
        step = max(1, int(round(vid_fps / max(1.0, sample_fps))))
        start_fi = max(0, int(round(read_start * vid_fps)))
        end_fi = max(start_fi + 1, int(round(chunk_end_s * vid_fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fi)

        frs: list[np.ndarray] = []
        tss: list[float] = []
        fidxs: list[int] = []
        anat_by_f: dict[int, list[RawFrameDetection]] = {}
        est_frames = max(1, (end_fi - start_fi) // step)
        job_registry.update_progress(
            job_id,
            stage=f"Lookahead screening {chunk_start_s:.0f}s–{chunk_end_s:.0f}s",
            processed_frames=0,
            total_frames_est=est_frames,
            indeterminate=False,
        )

        fi = start_fi
        try:
            while fi <= end_fi:
                if cancel_event.is_set():
                    return []
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if (fi - start_fi) % step == 0:
                    h, w = fr.shape[:2]
                    if w > 960:
                        nh = max(2, int(round(h * (960.0 / w))))
                        fr_s = cv2.resize(fr, (960, nh), interpolation=cv2.INTER_AREA)
                    else:
                        fr_s = fr
                    t_cur = round(fi / max(1.0, vid_fps), 3)
                    frs.append(fr_s)
                    tss.append(t_cur)
                    fidxs.append(fi)
                    dets = nn.detect_frame(fr_s, t_cur, fi, min_confidence=0.18)
                    if dets:
                        # Scale detections to media dimensions
                        sx = media.width / float(max(1, fr_s.shape[1]))
                        sy = media.height / float(max(1, fr_s.shape[0]))
                        for d in dets:
                            if d.box is not None:
                                bx, by, bw, bh = d.box
                                d.box = (int(round(bx * sx)), int(round(by * sy)), int(round(bw * sx)), int(round(bh * sy)))
                        anat_by_f[fi] = dets
                    job_registry.update_progress(
                        job_id,
                        processed_frames=len(frs),
                        total_frames_est=est_frames,
                        analyzed_duration_s=round(max(0.0, t_cur - read_start), 2),
                    )
                fi += 1
        finally:
            cap.release()

        if cancel_event.is_set() or not frs:
            return []

        run_id = str(uuid.uuid4())
        new_events: list[EventRecord] = []
        if anat_by_f:
            job_registry.update_progress(job_id, stage="Person tracking (lookahead)")
            tracks = build_persistent_person_tracks(
                frames_bgr=frs,
                timestamps_s=tss,
                frame_indices=fidxs,
                anatomical_by_fidx=anat_by_f,
                person_detector=pseg,
                frame_width=media.width,
                frame_height=media.height,
                scene_boundaries=media.scene_boundaries,
                max_occlusion_s=1.8,
            )
            new_events = synthesize_persistent_person_events(
                person_tracks=tracks,
                media_id=media.id,
                run_id=run_id,
                source_model=NudeNetAdapter.DETECTOR_ID,
                duration_s=media.duration_s,
                frame_width=media.width,
                frame_height=media.height,
                sample_fps=sample_fps,
                min_strong_conf=0.48,
                min_multi_conf=0.32,
                pad_s=0.25,
            )

        # Merge newly analyzed chunk into existing events (preserving manual annotations & outside-chunk events)
        existing_all = db.list_events(media.id)
        kept_outside = [
            e for e in existing_all
            if e.source_model == NudeNetAdapter.DETECTOR_ID
            and (
                e.metadata.get("manual_edited")
                or e.end_s < chunk_start_s - 0.1
                or e.start_s > chunk_end_s + 0.1
            )
        ]
        # Avoid duplicating events that already exist inside kept_outside
        merged_evs = list(kept_outside)
        for ne in new_events:
            if not any(
                k.category == ne.category and ne.start_s <= k.end_s + 0.25 and ne.end_s >= k.start_s - 0.25
                for k in merged_evs
            ):
                merged_evs.append(ne)

        # Persist progressive chunk run & merged analyzed_intervals cleanly in SQLite!
        prev_runs = [r for r in db.list_runs_for_media(media.id) if r.detector_id == NudeNetAdapter.DETECTOR_ID]
        prev_ivs: list[TimeInterval] = []
        for r in prev_runs:
            prev_ivs.extend(r.analyzed_intervals)
        prev_ivs.append(TimeInterval(start_s=round(chunk_start_s, 3), end_s=round(chunk_end_s, 3)))
        combined_ivs = merge_intervals(prev_ivs, eps=0.15)

        run_rec = AnalysisRunRecord(
            id=run_id,
            media_id=media.id,
            fingerprint=media.fingerprint,
            detector_id=NudeNetAdapter.DETECTOR_ID,
            model_version=nn.info().model_version,
            settings_hash=hashlib.sha256(
                f"progressive:{SCENE_DETECT_VERSION}:{TRACKER_VERSION}:{sample_fps}".encode()
            ).hexdigest()[:24],
            settings={
                "analysis_mode": "progressive_lookahead",
                "sample_fps": sample_fps,
                "scene_detect_version": SCENE_DETECT_VERSION,
                "tracker_version": TRACKER_VERSION,
            },
            status="completed",
            cached=False,
            event_count=len(merged_evs),
            duration_ms=0.0,
            frame_count=len(frs),
            analyzed_intervals=combined_ivs,
            created_at=utc_now(),
        )
        db.save_analysis_run(run_rec)
        db.replace_events_for_detector(media.id, NudeNetAdapter.DETECTOR_ID, merged_evs, preserve_manual=True)
        return merged_evs

    def schedule_lookahead(
        self,
        db: Database,
        media: MediaItem,
        position_s: float,
        window_s: float = 25.0,
        continue_background: bool = True,
        sample_fps: float = 2.0,
        wait_first_chunk: bool = False,
    ) -> dict[str, Any]:
        """
        Prioritize lookahead analysis starting at `position_s` covering [position_s, position_s + window_s].
        Cancels obsolete workers if the user jumped to a new unanalyzed region.
        """
        pos = max(0.0, min(media.duration_s, float(position_s)))
        target_end = min(media.duration_s, pos + max(10.0, min(60.0, float(window_s))))

        # Check existing coverage first — skip if already covered!
        runs = db.list_runs_for_media(media.id)
        events = db.list_events(media.id)
        cov = compute_coverage_report(media, runs, events)
        missing_in_win = [
            iv for iv in cov.unanalyzed_intervals
            if iv.end_s > pos + 0.05 and iv.start_s < target_end - 0.05
        ]
        if not missing_in_win:
            return {
                "scheduled": False,
                "already_covered": True,
                "safe_to_play": True,
                "position_s": pos,
                "coverage": cov.model_dump(),
            }

        with self._lock:
            old = self._states.get(media.id)
            if old is not None and old.running:
                # If already processing this exact window, let it continue!
                if old.target_start_s <= pos + 1.0 and old.target_end_s >= target_end - 1.0:
                    return {
                        "scheduled": False,
                        "in_progress": True,
                        "job_id": old.job_id,
                        "safe_to_play": False,
                        "position_s": pos,
                        "coverage": cov.model_dump(),
                    }
                # User sought elsewhere — cancel obsolete work immediately!
                old.cancel_event.set()
                if old.job_id:
                    job_registry.cancel_job(old.job_id)

            cancel_ev = threading.Event()
            job = job_registry.start_job(
                kind="lookahead",
                stage=f"Preparing lookahead ({pos:.0f}s–{target_end:.0f}s)",
                total_duration_s=round(target_end - pos, 2),
                indeterminate=True,
            )
            st = LookaheadState(
                media_id=media.id,
                target_start_s=pos,
                target_end_s=target_end,
                cancel_event=cancel_ev,
                job_id=job.job_id,
                running=True,
            )
            self._states[media.id] = st

        first_chunk_done = threading.Event()

        def _worker() -> None:
            try:
                cur_start = pos
                first = True
                while not cancel_ev.is_set() and cur_start < media.duration_s - 0.05:
                    cur_end = min(media.duration_s, cur_start + window_s)
                    # Check if already covered by prior lookahead chunks
                    c_runs = db.list_runs_for_media(media.id)
                    c_evs = db.list_events(media.id)
                    c_cov = compute_coverage_report(media, c_runs, c_evs)
                    gaps = [
                        iv for iv in c_cov.unanalyzed_intervals
                        if iv.end_s > cur_start + 0.05 and iv.start_s < cur_end - 0.05
                    ]
                    if gaps:
                        g_start = max(cur_start, gaps[0].start_s)
                        g_end = min(cur_end, gaps[-1].end_s)
                        self._run_chunk(db, media, g_start, g_end, cancel_ev, sample_fps=sample_fps, job_id=job.job_id)
                        st.chunks_completed += 1
                    if first:
                        first_chunk_done.set()
                        first = False
                    if not continue_background:
                        break
                    cur_start = cur_end
                job_registry.finish_job(
                    job.job_id,
                    "cancelled" if cancel_ev.is_set() else "completed",
                    cache_status="partial" if cancel_ev.is_set() else "completed",
                )
            except Exception as exc:
                st.last_error = str(exc)
                job_registry.finish_job(job.job_id, "failed", detail=str(exc))
            finally:
                st.running = False
                first_chunk_done.set()

        th = threading.Thread(target=_worker, daemon=True)
        st.thread = th
        th.start()

        if wait_first_chunk:
            first_chunk_done.wait(timeout=30.0)

        fresh_runs = db.list_runs_for_media(media.id)
        fresh_evs = db.list_events(media.id)
        fresh_cov = compute_coverage_report(media, fresh_runs, fresh_evs)
        safe_end = min(media.duration_s, pos + 3.0)
        safe_now = not any(
            iv.end_s > pos + 0.05 and iv.start_s < safe_end - 0.05
            for iv in fresh_cov.unanalyzed_intervals
        )
        return {
            "scheduled": True,
            "job_id": job.job_id,
            "safe_to_play": safe_now,
            "position_s": pos,
            "window_end_s": target_end,
            "coverage": fresh_cov.model_dump(),
        }

    def get_status(self, db: Database, media: MediaItem, position_s: float, buffer_s: float = 4.0) -> dict[str, Any]:
        pos = max(0.0, min(media.duration_s, float(position_s)))
        buf_end = min(media.duration_s, pos + max(0.5, float(buffer_s)))
        runs = db.list_runs_for_media(media.id)
        events = db.list_events(media.id)
        cov = compute_coverage_report(media, runs, events)
        unverified_ahead = any(
            iv.end_s > pos + 0.05 and iv.start_s < buf_end - 0.05
            for iv in cov.unanalyzed_intervals
        )
        with self._lock:
            st = self._states.get(media.id)
            running = bool(st and st.running)
            job_info = job_registry.get_job(st.job_id) if (st and st.job_id) else None
            last_err = st.last_error if st else None
        return {
            "media_id": media.id,
            "position_s": pos,
            "safe_to_play": not unverified_ahead,
            "lookahead_running": running,
            "job": job_info,
            "last_error": last_err,
            "coverage": cov.model_dump(),
        }


progressive_manager = ProgressiveLookaheadManager()
