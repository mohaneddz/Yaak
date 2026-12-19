from __future__ import annotations

from dataclasses import dataclass, field

from veil.detectors.base import RawFrameDetection
from veil.models import TrackedBox


def compute_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0.0


@dataclass
class Track:
    category: str
    raw_label: str
    detections: list[RawFrameDetection] = field(default_factory=list)

    @property
    def last_detection(self) -> RawFrameDetection:
        return self.detections[-1]


def build_iou_tracks(
    detections: list[RawFrameDetection],
    max_gap_s: float = 1.0,
    iou_threshold: float = 0.15,
    scene_boundaries: list[float] | None = None,
) -> list[Track]:
    """
    Baseline greedy IoU tracker.
    Links frame-level detections of the same category across sampled frames when
    temporal gap <= max_gap_s, no scene boundary lies between them, and either
    IoU >= iou_threshold or centers are within 1.5x box diagonal (handles fast motion).
    """
    sorted_dets = sorted(detections, key=lambda d: (d.timestamp_s, -d.confidence))
    boundaries = sorted(scene_boundaries or [])

    def crosses_scene(t1: float, t2: float) -> bool:
        for b in boundaries:
            if t1 < b <= t2:
                return True
        return False

    active_tracks: list[Track] = []
    finished_tracks: list[Track] = []

    for det in sorted_dets:
        best_track: Track | None = None
        best_score = -1.0

        still_active: list[Track] = []
        for tr in active_tracks:
            dt = det.timestamp_s - tr.last_detection.timestamp_s
            if dt > max_gap_s or crosses_scene(tr.last_detection.timestamp_s, det.timestamp_s):
                finished_tracks.append(tr)
                continue
            still_active.append(tr)

            if tr.category != det.category:
                continue

            last_box = tr.last_detection.box
            if last_box is not None and det.box is not None:
                iou = compute_iou(last_box, det.box)
                # Also allow center proximity fallback when box moves quickly between sampled frames
                lx, ly, lw, lh = last_box
                dx, dy, dw, dh = det.box
                dist = ((lx + lw / 2 - (dx + dw / 2)) ** 2 + (ly + lh / 2 - (dy + dh / 2)) ** 2) ** 0.5
                diag = max(1.0, ((lw + dw) / 2) ** 2 + ((lh + dh) / 2) ** 2) ** 0.5
                proximity_ok = dist <= diag * 1.5
                if iou >= iou_threshold or proximity_ok:
                    score = iou + (0.05 if proximity_ok else 0.0)
                    if score > best_score:
                        best_score = score
                        best_track = tr
            elif last_box is None and det.box is None:
                if best_track is None:
                    best_track = tr
                    best_score = 1.0

        active_tracks = still_active
        if best_track is not None:
            best_track.detections.append(det)
        else:
            active_tracks.append(Track(category=det.category, raw_label=det.raw_label, detections=[det]))

    finished_tracks.extend(active_tracks)
    return finished_tracks


def interpolate_tracked_boxes(
    boxes: list[TrackedBox],
    step_s: float = 0.1,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> list[TrackedBox]:
    """
    Linearly interpolate bounding boxes between sampled detections so visual
    masking follows moving regions smoothly without gaps.
    """
    if len(boxes) <= 1 or step_s <= 0:
        return boxes

    ordered = sorted(boxes, key=lambda b: b.timestamp_s)
    # Deduplicate same timestamp by taking union box
    deduped: list[TrackedBox] = []
    for b in ordered:
        if deduped and abs(b.timestamp_s - deduped[-1].timestamp_s) < 1e-4:
            prev = deduped[-1]
            x1 = min(prev.x, b.x)
            y1 = min(prev.y, b.y)
            x2 = max(prev.x + prev.w, b.x + b.w)
            y2 = max(prev.y + prev.h, b.y + b.h)
            deduped[-1] = TrackedBox(
                timestamp_s=prev.timestamp_s,
                x=x1,
                y=y1,
                w=x2 - x1,
                h=y2 - y1,
                confidence=max(prev.confidence, b.confidence),
                interpolated=False,
            )
        else:
            deduped.append(b)

    result: list[TrackedBox] = []
    for i in range(len(deduped) - 1):
        a = deduped[i]
        b = deduped[i + 1]
        result.append(a)
        dt = b.timestamp_s - a.timestamp_s
        if dt <= step_s * 1.1:
            continue
        steps = int(dt // step_s)
        for s in range(1, steps):
            alpha = (s * step_s) / dt
            x = int(round(a.x + (b.x - a.x) * alpha))
            y = int(round(a.y + (b.y - a.y) * alpha))
            w = int(round(a.w + (b.w - a.w) * alpha))
            h = int(round(a.h + (b.h - a.h) * alpha))
            if frame_width is not None:
                x = max(0, min(x, frame_width - 1))
                w = max(1, min(w, frame_width - x))
            if frame_height is not None:
                y = max(0, min(y, frame_height - 1))
                h = max(1, min(h, frame_height - y))
            result.append(
                TrackedBox(
                    timestamp_s=round(a.timestamp_s + s * step_s, 3),
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    confidence=round(a.confidence + (b.confidence - a.confidence) * alpha, 4),
                    interpolated=True,
                )
            )
    result.append(deduped[-1])
    return result
