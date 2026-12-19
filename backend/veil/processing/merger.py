from __future__ import annotations

import uuid
from veil.detectors.base import RawFrameDetection
from veil.models import EventRecord, ReviewStatus, TrackedBox
from veil.processing.tracker import (
    build_iou_tracks,
    expand_tracked_box,
    interpolate_tracked_boxes,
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
    max_gap_s: float = 1.0,
    pad_s: float = 0.25,
    min_duration_s: float = 0.25,
    region_margin_pct: float = 0.12,
    region_margin_px: int = 8,
    scene_boundaries: list[float] | None = None,
    interpolate_step_s: float = 0.05,
) -> list[EventRecord]:
    """
    Convert raw frame-level detections into merged temporal EventRecords with
    tracked & linearly interpolated bounding boxes, safety margins, file-boundary
    clamping, scene-boundary respect, and explicit uncertainty flags.
    """
    if not detections:
        return []

    sample_period_s = 1.0 / max(0.1, sample_fps)
    # Ensure padding is at least half a sample period so missed frames between
    # sampled timestamps are conservatively covered, and ensure max_gap_s is at
    # least 1.5x the sample period so consecutive sampled frames never fragment.
    effective_pad_s = max(pad_s, sample_period_s * 0.5)
    effective_max_gap_s = max(max_gap_s, sample_period_s * 1.5)

    boundaries = sorted(scene_boundaries or [])
    tracks = build_iou_tracks(
        detections=detections,
        max_gap_s=effective_max_gap_s,
        scene_boundaries=boundaries,
    )

    events: list[EventRecord] = []
    for track in tracks:
        ts_list = sorted(d.timestamp_s for d in track.detections)
        raw_start = ts_list[0]
        raw_end = ts_list[-1]

        padded_start = max(0.0, raw_start - effective_pad_s)
        padded_end = min(duration_s, max(raw_end + effective_pad_s, raw_start + min_duration_s))

        # File-boundary clamping: avoid 1-frame leaks at start/end of clip
        if raw_start <= sample_period_s + effective_pad_s:
            padded_start = 0.0
        if (duration_s - raw_end) <= sample_period_s + effective_pad_s:
            padded_end = duration_s

        if boundaries:
            prev_cuts = [b for b in boundaries if b <= raw_start]
            next_cuts = [b for b in boundaries if b >= raw_end]
            if prev_cuts:
                padded_start = max(padded_start, prev_cuts[-1])
            if next_cuts:
                padded_end = min(padded_end, next_cuts[0])

        if padded_end <= padded_start:
            padded_end = min(duration_s, padded_start + min_duration_s)

        key_boxes = [
            expand_tracked_box(
                TrackedBox(
                    timestamp_s=round(d.timestamp_s, 3),
                    x=d.box[0],
                    y=d.box[1],
                    w=d.box[2],
                    h=d.box[3],
                    confidence=d.confidence,
                    interpolated=False,
                ),
                margin_pct=region_margin_pct,
                margin_px=region_margin_px,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            for d in track.detections
            if d.box is not None
        ]

        interpolated = interpolate_tracked_boxes(
            key_boxes,
            step_s=interpolate_step_s,
            frame_width=frame_width,
            frame_height=frame_height,
            pad_start_s=padded_start,
            pad_end_s=padded_end,
        )

        # Diagnostics: tracking jitter & internal occlusion gaps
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

        uncertainty_reasons: list[str] = []
        if max_conf < min_confidence:
            uncertainty_reasons.append(f"low_confidence({max_conf:.2f}<{min_confidence:.2f})")
        if len(track.detections) == 1:
            uncertainty_reasons.append("single_frame_detection")
        if max_internal_gap_s > sample_period_s * 1.75:
            uncertainty_reasons.append(f"occlusion_gap({max_internal_gap_s:.2f}s)")
        if jitter_px > max(frame_width, frame_height) * 0.22:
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
