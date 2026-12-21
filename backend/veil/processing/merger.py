from __future__ import annotations

import uuid
from veil.detectors.base import RawFrameDetection
from veil.models import EventRecord, ReviewStatus
from veil.processing.tracker import (
    build_bytetrack_kalman_tracks,
    smooth_and_interpolate_track,
)


def merge_visual_detections(
    detections: list[RawFrameDetection],
    media_id: str,
    run_id: str,
    source_model: str,
    duration_s: float,
    frame_width: int,
    frame_height: int,
    sample_fps: float = 2.0,
    min_confidence: float = 0.35,
    max_gap_s: float = 1.2,
    pad_s: float = 0.25,
    min_duration_s: float = 0.0,
    region_margin_pct: float = 0.12,
    region_margin_px: int = 8,
    scene_boundaries: list[float] | None = None,
    interpolate_step_s: float = 0.04,
) -> list[EventRecord]:
    """
    Convert raw frame-level detections into persistent spatiotemporal EventRecords using
    ByteTrack two-stage association + 8-state Kalman filter + offline bidirectional RTS smoothing.

    - Never silently discards short genuine detections (min_duration_s defaults to 0.0;
      short flashes are padded conservatively by half a sample period).
    - Recovers low-confidence detections (0.14..min_confidence) on established tracks
      to eliminate flickering and mid-scene disappearances.
    - Applies motion-aware mask expansion and shot-boundary-aware track termination.
    """
    if not detections:
        return []

    sample_period_s = 1.0 / max(0.1, sample_fps)
    effective_pad_s = max(pad_s, sample_period_s * 0.5)
    effective_max_gap_s = max(max_gap_s, sample_period_s * 2.0)

    boundaries = sorted(scene_boundaries or [])
    tracks = build_bytetrack_kalman_tracks(
        detections=detections,
        max_gap_s=effective_max_gap_s,
        high_conf_threshold=min_confidence,
        low_conf_threshold=max(0.12, min_confidence * 0.4),
        scene_boundaries=boundaries,
    )

    events: list[EventRecord] = []
    for track in tracks:
        ts_list = sorted(d.timestamp_s for d in track.detections)
        raw_start = ts_list[0]
        raw_end = ts_list[-1]

        padded_start = max(0.0, raw_start - effective_pad_s)
        padded_end = min(duration_s, max(raw_end + effective_pad_s, raw_start + max(min_duration_s, sample_period_s)))

        # File-boundary clamping: prevent 1-frame edge leaks at start/end of clip
        if raw_start <= sample_period_s + effective_pad_s:
            padded_start = 0.0
        if (duration_s - raw_end) <= sample_period_s + effective_pad_s:
            padded_end = duration_s

        # Strict shot-boundary termination so masks never bleed across camera cuts
        if boundaries:
            prev_cuts = [b for b in boundaries if b <= raw_start + 1e-4]
            next_cuts = [b for b in boundaries if b >= raw_end - 1e-4]
            if prev_cuts:
                padded_start = max(padded_start, prev_cuts[-1])
            if next_cuts:
                padded_end = min(padded_end, next_cuts[0])

        if padded_end <= padded_start:
            padded_end = min(duration_s, padded_start + max(0.04, sample_period_s))

        interpolated = smooth_and_interpolate_track(
            track=track,
            step_s=interpolate_step_s,
            margin_pct=region_margin_pct,
            margin_px=region_margin_px,
            frame_width=frame_width,
            frame_height=frame_height,
            pad_start_s=padded_start,
            pad_end_s=padded_end,
        )

        # Build parallel smoothed whole-person trajectory when PersonSegmenter attached person_box metadata
        person_regions_dicts: list[dict] = []
        person_dets = [d for d in track.detections if d.metadata.get("person_box")]
        if person_dets:
            from veil.processing.tracker import BoxKalmanFilter, Track
            p_raw: list[RawFrameDetection] = []
            for pd in person_dets:
                pb = pd.metadata["person_box"]
                p_raw.append(
                    RawFrameDetection(
                        timestamp_s=pd.timestamp_s,
                        frame_index=pd.frame_index,
                        category=pd.category,
                        raw_label=pd.raw_label,
                        confidence=float(pd.metadata.get("person_confidence", pd.confidence)),
                        box=(int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3])),
                    )
                )
            p_kf = BoxKalmanFilter(p_raw[0].box, p_raw[0].timestamp_s)  # type: ignore[arg-type]
            for pr in p_raw[1:]:
                p_kf.update(pr.box, pr.timestamp_s, confidence=pr.confidence)  # type: ignore[arg-type]
            p_track = Track(category=track.category, raw_label=track.raw_label, track_id=track.track_id, detections=p_raw, kalman=p_kf)
            p_interp = smooth_and_interpolate_track(
                track=p_track,
                step_s=interpolate_step_s,
                margin_pct=0.05,
                margin_px=6,
                frame_width=frame_width,
                frame_height=frame_height,
                pad_start_s=padded_start,
                pad_end_s=padded_end,
            )
            person_regions_dicts = [b.model_dump() for b in p_interp]
            person_localized_ratio = round(
                sum(1 for d in person_dets if d.metadata.get("person_localized")) / float(len(person_dets)),
                3,
            )
        else:
            person_localized_ratio = 0.0

        # Diagnostics: tracking smoothness, velocity jitter & occlusion gaps
        key_boxes = [b for b in interpolated if not b.interpolated]
        jitter_px = 0.0
        max_internal_gap_s = 0.0
        if len(key_boxes) >= 2:
            shifts = []
            gaps = []
            for a, b in zip(key_boxes, key_boxes[1:]):
                cx1, cy1 = a.x + a.w / 2.0, a.y + a.h / 2.0
                cx2, cy2 = b.x + b.w / 2.0, b.y + b.h / 2.0
                shifts.append(((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5)
                gaps.append(max(0.0, b.timestamp_s - a.timestamp_s))
            jitter_px = round(sum(shifts) / len(shifts), 2)
            max_internal_gap_s = round(max(gaps), 3)

        raw_labels = sorted({d.raw_label for d in track.detections})
        max_conf = max(d.confidence for d in track.detections)
        mean_conf = sum(d.confidence for d in track.detections) / len(track.detections)

        # Tracking confidence score in [0, 1] combining detection strength & continuity
        continuity = 1.0 if max_internal_gap_s <= sample_period_s * 1.5 else max(0.4, 1.0 - (max_internal_gap_s / max(1.0, effective_max_gap_s)) * 0.5)
        tracking_conf = round(min(1.0, mean_conf * 0.7 + continuity * 0.3), 4)

        uncertainty_reasons: list[str] = []
        if max_conf < min_confidence:
            uncertainty_reasons.append(f"low_confidence({max_conf:.2f}<{min_confidence:.2f})")
        if len(track.detections) == 1:
            uncertainty_reasons.append("single_frame_detection")
        if max_internal_gap_s > sample_period_s * 1.75:
            uncertainty_reasons.append(f"occlusion_gap({max_internal_gap_s:.2f}s)")
        if jitter_px > max(frame_width, frame_height) * 0.25:
            uncertainty_reasons.append(f"rapid_motion({jitter_px:.0f}px/step)")

        is_uncertain = len(uncertainty_reasons) > 0

        events.append(
            EventRecord(
                id=str(uuid.uuid4()),
                media_id=media_id,
                run_id=run_id,
                category=track.category,
                raw_label=raw_labels[0],
                start_s=round(padded_start, 3),
                end_s=round(padded_end, 3),
                confidence=round(max_conf, 4),
                source_model=source_model,
                tracked_regions=interpolated,
                review_status=ReviewStatus.PENDING,
                uncertain=is_uncertain,
                uncertainty_reason="; ".join(uncertainty_reasons) if uncertainty_reasons else None,
                metadata={
                    "track_id": track.track_id,
                    "person_id": track.person_id,
                    "person_regions": person_regions_dicts,
                    "person_localized_ratio": person_localized_ratio,
                    "tracking_confidence": tracking_conf,
                    "low_conf_recovered": track.low_conf_recovered_count,
                    "raw_labels": raw_labels,
                    "keyframe_count": len(key_boxes),
                    "interpolated_box_count": len(interpolated),
                    "mean_confidence": round(mean_conf, 4),
                    "mean_step_shift_px": jitter_px,
                    "max_internal_gap_s": max_internal_gap_s,
                    "raw_start_s": round(raw_start, 3),
                    "raw_end_s": round(raw_end, 3),
                    "effective_pad_s": round(effective_pad_s, 3),
                },
            )
        )

    return sorted(events, key=lambda e: (e.start_s, e.end_s))
