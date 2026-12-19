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


def expand_tracked_box(
    box: TrackedBox,
    margin_pct: float = 0.0,
    margin_px: int = 0,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> TrackedBox:
    """Expand a TrackedBox symmetrically by margin_pct and margin_px, clamped to frame bounds."""
    if margin_pct <= 0 and margin_px <= 0:
        return box
    dx = max(margin_px, int(round(box.w * margin_pct)))
    dy = max(margin_px, int(round(box.h * margin_pct)))
    x1 = box.x - dx
    y1 = box.y - dy
    x2 = box.x + box.w + dx
    y2 = box.y + box.h + dy

    if frame_width is not None:
        x1 = max(0, min(x1, frame_width - 2))
        x2 = max(x1 + 2, min(x2, frame_width))
    else:
        x1 = max(0, x1)
    if frame_height is not None:
        y1 = max(0, min(y1, frame_height - 2))
        y2 = max(y1 + 2, min(y2, frame_height))
    else:
        y1 = max(0, y1)

    return TrackedBox(
        timestamp_s=box.timestamp_s,
        x=int(x1),
        y=int(y1),
        w=int(x2 - x1),
        h=int(y2 - y1),
        confidence=box.confidence,
        interpolated=box.interpolated,
    )


@dataclass
class Track:
    category: str
    raw_label: str
    detections: list[RawFrameDetection] = field(default_factory=list)

    @property
    def last_detection(self) -> RawFrameDetection:
        return self.detections[-1]

    def predict_box(self, target_t: float) -> tuple[int, int, int, int] | None:
        """Constant-velocity box prediction for rapid-motion and occlusion recovery."""
        boxed = [d for d in self.detections if d.box is not None]
        if not boxed:
            return None
        last = boxed[-1]
        assert last.box is not None
        if len(boxed) < 2:
            return last.box
        prev = boxed[-2]
        assert prev.box is not None
        dt_prev = last.timestamp_s - prev.timestamp_s
        dt_next = target_t - last.timestamp_s
        if dt_prev <= 1e-4 or dt_next <= 0 or dt_next > 1.5:
            return last.box
        vx = (last.box[0] - prev.box[0]) / dt_prev
        vy = (last.box[1] - prev.box[1]) / dt_prev
        return (
            int(round(last.box[0] + vx * dt_next)),
            int(round(last.box[1] + vy * dt_next)),
            last.box[2],
            last.box[3],
        )


def build_iou_tracks(
    detections: list[RawFrameDetection],
    max_gap_s: float = 1.0,
    iou_threshold: float = 0.12,
    scene_boundaries: list[float] | None = None,
) -> list[Track]:
    """
    Frame-grouped greedy IoU + velocity-predicted tracker.
    - Preserves multiple simultaneous / overlapping regions as distinct tracks (1-to-1 per frame).
    - Never bridges across scene boundaries.
    - Handles rapid movement and short occlusions via velocity prediction and proximity fallback.
    """
    if not detections:
        return []

    boundaries = sorted(scene_boundaries or [])

    def crosses_scene(t1: float, t2: float) -> bool:
        for b in boundaries:
            if t1 < b <= t2:
                return True
        return False

    # Group detections by timestamp so simultaneous objects on the same frame are matched 1-to-1
    frame_groups: list[tuple[float, list[RawFrameDetection]]] = []
    for det in sorted(detections, key=lambda d: (d.timestamp_s, -d.confidence)):
        if frame_groups and abs(frame_groups[-1][0] - det.timestamp_s) < 1e-4:
            frame_groups[-1][1].append(det)
        else:
            frame_groups.append((det.timestamp_s, [det]))

    active_tracks: list[Track] = []
    finished_tracks: list[Track] = []

    for ts, frame_dets in frame_groups:
        # Retire tracks that timed out or crossed a scene cut
        still_active: list[Track] = []
        for tr in active_tracks:
            dt = ts - tr.last_detection.timestamp_s
            if dt > max_gap_s or crosses_scene(tr.last_detection.timestamp_s, ts):
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

        # Build candidate (score, track_idx, det_idx) pairs
        candidates: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(active_tracks):
            pred_box = tr.predict_box(ts)
            last_box = tr.last_detection.box
            for di, det in enumerate(frame_dets):
                if tr.category != det.category:
                    continue
                if last_box is not None and det.box is not None:
                    iou_last = compute_iou(last_box, det.box)
                    iou_pred = compute_iou(pred_box, det.box) if pred_box is not None else 0.0
                    iou = max(iou_last, iou_pred)

                    ref = pred_box or last_box
                    rx, ry, rw, rh = ref
                    dx, dy, dw, dh = det.box
                    dist = ((rx + rw / 2 - (dx + dw / 2)) ** 2 + (ry + rh / 2 - (dy + dh / 2)) ** 2) ** 0.5
                    diag = max(1.0, ((rw + dw) / 2) ** 2 + ((rh + dh) / 2) ** 2) ** 0.5
                    # Allow larger proximity radius for velocity-predicted fast motion
                    proximity_ok = dist <= diag * 2.0
                    if iou >= iou_threshold or proximity_ok:
                        score = iou + max(0.0, 0.25 * (1.0 - dist / (diag * 2.0)))
                        candidates.append((score, ti, di))
                elif last_box is None and det.box is None:
                    candidates.append((1.0, ti, di))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_tracks: set[int] = set()
        used_dets: set[int] = set()

        for _score, ti, di in candidates:
            if ti in used_tracks or di in used_dets:
                continue
            active_tracks[ti].detections.append(frame_dets[di])
            used_tracks.add(ti)
            used_dets.add(di)

        for di, det in enumerate(frame_dets):
            if di not in used_dets:
                active_tracks.append(
                    Track(category=det.category, raw_label=det.raw_label, detections=[det])
                )

    finished_tracks.extend(active_tracks)
    return finished_tracks


def interpolate_tracked_boxes(
    boxes: list[TrackedBox],
    step_s: float = 0.05,
    frame_width: int | None = None,
    frame_height: int | None = None,
    pad_start_s: float | None = None,
    pad_end_s: float | None = None,
) -> list[TrackedBox]:
    """
    Linearly interpolate bounding boxes between sampled detections and optionally
    extend edge boxes to [pad_start_s, pad_end_s] so padded intervals are covered.
    """
    if not boxes:
        return []

    ordered = sorted(boxes, key=lambda b: b.timestamp_s)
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

    if pad_start_s is not None and pad_start_s < deduped[0].timestamp_s - 1e-3:
        first = deduped[0]
        result.append(
            TrackedBox(
                timestamp_s=round(pad_start_s, 3),
                x=first.x,
                y=first.y,
                w=first.w,
                h=first.h,
                confidence=first.confidence,
                interpolated=True,
            )
        )

    for i in range(len(deduped) - 1):
        a = deduped[i]
        b = deduped[i + 1]
        result.append(a)
        dt = b.timestamp_s - a.timestamp_s
        if step_s <= 0 or dt <= step_s * 1.1:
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

    if pad_end_s is not None and pad_end_s > deduped[-1].timestamp_s + 1e-3:
        last = deduped[-1]
        result.append(
            TrackedBox(
                timestamp_s=round(pad_end_s, 3),
                x=last.x,
                y=last.y,
                w=last.w,
                h=last.h,
                confidence=last.confidence,
                interpolated=True,
            )
        )

    return result
