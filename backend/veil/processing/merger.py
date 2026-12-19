from __future__ import annotations

import uuid
from veil.detectors.base import RawFrameDetection
from veil.models import EventRecord, ReviewStatus, TrackedBox
from veil.processing.tracker import build_iou_tracks, interpolate_tracked_boxes


def merge_visual_detections(
    detections: list[RawFrameDetection],
    media_id: str,
    run_id: str,
    source_model: str,
    duration_s: float,
    frame_width: int,
    frame_height: int,
    max_gap_s: float = 1.0,
    pad_s: float = 0.15,
    min_duration_s: float = 0.2,
    scene_boundaries: list[float] | None = None,
    interpolate_step_s: float = 0.1,
) -> list[EventRecord]:
    """
    Convert raw frame-level detections into merged temporal EventRecords with
    tracked & linearly interpolated bounding boxes, respecting scene boundaries.
    """
    if not detections:
        return []

    boundaries = sorted(scene_boundaries or [])
    tracks = build_iou_tracks(
        detections=detections,
        max_gap_s=max_gap_s,
        scene_boundaries=boundaries,
    )

    events: list[EventRecord] = []
    for track in tracks:
        ts_list = [d.timestamp_s for d in track.detections]
        raw_start = min(ts_list)
        raw_end = max(ts_list)

        # Pad interval while clamping to [0, duration_s] and surrounding scene boundaries
        padded_start = max(0.0, raw_start - pad_s)
        padded_end = min(duration_s, max(raw_end + pad_s, raw_start + min_duration_s))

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
            TrackedBox(
                timestamp_s=round(d.timestamp_s, 3),
                x=d.box[0],
                y=d.box[1],
                w=d.box[2],
                h=d.box[3],
                confidence=d.confidence,
                interpolated=False,
            )
            for d in track.detections
            if d.box is not None
        ]

        interpolated = interpolate_tracked_boxes(
            key_boxes,
            step_s=interpolate_step_s,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        # Measure simple tracking stability (mean normalized center jitter across keyframes)
        jitter_px = 0.0
        if len(key_boxes) >= 2:
            shifts = []
            for a, b in zip(key_boxes, key_boxes[1:]):
                cx1, cy1 = a.x + a.w / 2.0, a.y + a.h / 2.0
                cx2, cy2 = b.x + b.w / 2.0, b.y + b.h / 2.0
                shifts.append(((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5)
            jitter_px = round(sum(shifts) / len(shifts), 2)

        raw_labels = sorted({d.raw_label for d in track.detections})
        max_conf = max(d.confidence for d in track.detections)
        mean_conf = sum(d.confidence for d in track.detections) / len(track.detections)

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
                metadata={
                    "raw_labels": raw_labels,
                    "keyframe_count": len(key_boxes),
                    "interpolated_box_count": len(interpolated),
                    "mean_confidence": round(mean_conf, 4),
                    "mean_step_shift_px": jitter_px,
                    "raw_start_s": round(raw_start, 3),
                    "raw_end_s": round(raw_end, 3),
                },
            )
        )

    return sorted(events, key=lambda e: e.start_s)
