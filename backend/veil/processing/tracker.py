from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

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


def compute_giou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Generalized IoU in [-1, 1] for associating fast-moving / non-overlapping boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-6, aw * ah + bw * bh - inter)
    iou = inter / union

    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    c_area = max(1e-6, (cx2 - cx1) * (cy2 - cy1))
    return iou - (c_area - union) / c_area


def expand_tracked_box(
    box: TrackedBox,
    margin_pct: float = 0.0,
    margin_px: int = 0,
    frame_width: int | None = None,
    frame_height: int | None = None,
    extra_dx: int = 0,
    extra_dy: int = 0,
) -> TrackedBox:
    """Expand a TrackedBox symmetrically by margin_pct, margin_px, and motion margins."""
    if margin_pct <= 0 and margin_px <= 0 and extra_dx <= 0 and extra_dy <= 0:
        return box
    dx = max(margin_px, int(round(box.w * margin_pct))) + max(0, extra_dx)
    dy = max(margin_px, int(round(box.h * margin_pct))) + max(0, extra_dy)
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


# ---------------------------------------------------------------------------
# 8-State Constant-Velocity Kalman Filter for Variable-dt Video Tracking
# State vector: [cx, cy, w, h, vx, vy, vw, vh]
# ---------------------------------------------------------------------------

class BoxKalmanFilter:
    """Lightweight variable-timestep 8-state Kalman filter with RTS smoothing history."""

    def __init__(self, box: tuple[int, int, int, int], timestamp_s: float) -> None:
        x, y, w, h = box
        cx = x + w / 2.0
        cy = y + h / 2.0
        self.x = np.array([cx, cy, float(w), float(h), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([
            (0.1 * w) ** 2 + 16.0,
            (0.1 * h) ** 2 + 16.0,
            (0.15 * w) ** 2 + 16.0,
            (0.15 * h) ** 2 + 16.0,
            (0.5 * w) ** 2 + 100.0,
            (0.5 * h) ** 2 + 100.0,
            (0.2 * w) ** 2 + 25.0,
            (0.2 * h) ** 2 + 25.0,
        ])
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.last_t = timestamp_s

        # History for offline Rauch-Tung-Striebel (RTS) bidirectional smoothing
        self.hist_t: list[float] = [timestamp_s]
        self.hist_x: list[np.ndarray] = [self.x.copy()]
        self.hist_P: list[np.ndarray] = [self.P.copy()]
        self.hist_x_pred: list[np.ndarray] = [self.x.copy()]
        self.hist_P_pred: list[np.ndarray] = [self.P.copy()]
        self.hist_F: list[np.ndarray] = [np.eye(8)]

    def _transition(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        dt_c = max(0.0, min(dt, 2.0))
        F = np.eye(8, dtype=np.float64)
        # Slight velocity damping (0.92^dt) avoids overshoot during occlusions
        damp = 0.92 ** dt_c
        F[0, 4] = dt_c
        F[1, 5] = dt_c
        F[2, 6] = dt_c * 0.5
        F[3, 7] = dt_c * 0.5
        F[4, 4] = damp
        F[5, 5] = damp
        F[6, 6] = damp * 0.85
        F[7, 7] = damp * 0.85

        scale = max(10.0, 0.5 * (self.x[2] + self.x[3]))
        q_pos = (0.04 * scale * max(0.05, dt_c)) ** 2
        q_vel = (0.28 * scale * max(0.05, dt_c)) ** 2
        q_sz = (0.03 * scale * max(0.05, dt_c)) ** 2
        Q = np.diag([q_pos, q_pos, q_sz, q_sz, q_vel, q_vel, q_sz, q_sz])
        return F, Q

    def predict_at(self, target_t: float) -> tuple[float, float, float, float]:
        dt = max(0.0, target_t - self.last_t)
        F, _ = self._transition(dt)
        xp = F @ self.x
        w = max(4.0, xp[2])
        h = max(4.0, xp[3])
        return (xp[0] - w / 2.0, xp[1] - h / 2.0, w, h)

    def update(self, box: tuple[int, int, int, int], timestamp_s: float, confidence: float = 0.7) -> None:
        dt = max(1e-4, timestamp_s - self.last_t)
        F, Q = self._transition(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        bx, by, bw, bh = box
        z = np.array([bx + bw / 2.0, by + bh / 2.0, float(bw), float(bh)], dtype=np.float64)
        # Higher confidence observations get tighter measurement noise R
        conf_weight = max(0.25, min(1.0, confidence))
        r_scale = (1.0 / conf_weight) ** 1.5
        R = np.diag([
            ((0.045 * bw) ** 2 + 4.0) * r_scale,
            ((0.045 * bh) ** 2 + 4.0) * r_scale,
            ((0.08 * bw) ** 2 + 9.0) * r_scale,
            ((0.08 * bh) ** 2 + 9.0) * r_scale,
        ])

        y = z - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = (np.eye(8) - K @ self.H) @ P_pred
        self.last_t = timestamp_s

        self.hist_t.append(timestamp_s)
        self.hist_x.append(self.x.copy())
        self.hist_P.append(self.P.copy())
        self.hist_x_pred.append(x_pred.copy())
        self.hist_P_pred.append(P_pred.copy())
        self.hist_F.append(F.copy())

    def rts_smooth(self) -> list[tuple[float, tuple[float, float, float, float], tuple[float, float]]]:
        """
        Offline bidirectional Rauch-Tung-Striebel (RTS) smoother.
        Returns smoothed (timestamp_s, (x, y, w, h), (vx, vy)) for every observation.
        """
        n = len(self.hist_x)
        if n == 0:
            return []
        xs = [x.copy() for x in self.hist_x]
        Ps = [p.copy() for p in self.hist_P]

        for k in range(n - 2, -1, -1):
            F_next = self.hist_F[k + 1]
            P_pred_next = self.hist_P_pred[k + 1]
            try:
                C = Ps[k] @ F_next.T @ np.linalg.inv(P_pred_next + np.eye(8) * 1e-6)
            except np.linalg.LinAlgError:
                continue
            xs[k] = xs[k] + C @ (xs[k + 1] - self.hist_x_pred[k + 1])
            Ps[k] = Ps[k] + C @ (Ps[k + 1] - P_pred_next) @ C.T

        out: list[tuple[float, tuple[float, float, float, float], tuple[float, float]]] = []
        for t, s in zip(self.hist_t, xs):
            w = max(4.0, float(s[2]))
            h = max(4.0, float(s[3]))
            out.append((t, (float(s[0] - w / 2.0), float(s[1] - h / 2.0), w, h), (float(s[4]), float(s[5]))))
        return out


@dataclass
class Track:
    category: str
    raw_label: str
    track_id: int = 0
    detections: list[RawFrameDetection] = field(default_factory=list)
    kalman: BoxKalmanFilter | None = None
    low_conf_recovered_count: int = 0
    person_id: int | None = None

    @property
    def last_detection(self) -> RawFrameDetection:
        return self.detections[-1]

    def predict_box(self, target_t: float) -> tuple[float, float, float, float] | None:
        if self.kalman is not None:
            return self.kalman.predict_at(target_t)
        boxed = [d for d in self.detections if d.box is not None]
        if not boxed:
            return None
        last = boxed[-1]
        assert last.box is not None
        return tuple(float(v) for v in last.box)


def _match_stage(
    tracks: list[Track],
    track_indices: list[int],
    dets: list[RawFrameDetection],
    det_indices: list[int],
    ts: float,
    iou_threshold: float,
    max_dist_diag_mult: float = 2.2,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal 1-to-1 Hungarian association using IoU + GIoU + Kalman-predicted center distance."""
    if not track_indices or not det_indices:
        return [], list(track_indices), list(det_indices)

    cost = np.full((len(track_indices), len(det_indices)), 1e6, dtype=np.float64)
    for r, ti in enumerate(track_indices):
        tr = tracks[ti]
        pred_box = tr.predict_box(ts)
        last_box = tr.last_detection.box
        for c, di in enumerate(det_indices):
            det = dets[di]
            if tr.category != det.category:
                continue
            if last_box is None and det.box is None:
                cost[r, c] = 0.0
                continue
            if last_box is None or det.box is None:
                continue

            det_f = tuple(float(v) for v in det.box)
            last_f = tuple(float(v) for v in last_box)
            iou_last = compute_iou(last_box, det.box)
            iou_pred = compute_iou(tuple(int(round(v)) for v in pred_box), det.box) if pred_box else 0.0
            iou = max(iou_last, iou_pred)
            giou = compute_giou(pred_box or last_f, det_f)

            ref = pred_box or last_f
            rx, ry, rw, rh = ref
            dx, dy, dw, dh = det_f
            dist = math.hypot((rx + rw / 2.0) - (dx + dw / 2.0), (ry + rh / 2.0) - (dy + dh / 2.0))
            diag = max(1.0, math.hypot((rw + dw) / 2.0, (rh + dh) / 2.0))

            if iou >= iou_threshold or (dist <= diag * max_dist_diag_mult and giou >= -0.45):
                # Lower cost = better match
                dist_penalty = min(1.0, dist / (diag * max_dist_diag_mult))
                cost[r, c] = (1.0 - iou) * 0.65 + (1.0 - max(0.0, (giou + 1.0) * 0.5)) * 0.20 + dist_penalty * 0.15

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: list[tuple[int, int]] = []
    used_r: set[int] = set()
    used_c: set[int] = set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < 1e5:
            matched.append((track_indices[r], det_indices[c]))
            used_r.add(r)
            used_c.add(c)

    unmatched_t = [track_indices[r] for r in range(len(track_indices)) if r not in used_r]
    unmatched_d = [det_indices[c] for c in range(len(det_indices)) if c not in used_c]
    return matched, unmatched_t, unmatched_d


def build_bytetrack_kalman_tracks(
    detections: list[RawFrameDetection],
    max_gap_s: float = 1.2,
    high_conf_threshold: float = 0.35,
    low_conf_threshold: float = 0.14,
    iou_threshold: float = 0.15,
    scene_boundaries: list[float] | None = None,
) -> list[Track]:
    """
    Persistent ByteTrack + 8-state Kalman Filter tracker with two-stage association:
    - Stage 1: Matches active tracks with high-confidence detections via Hungarian assignment.
    - Stage 2: Associates remaining active tracks with low-confidence detections (0.14..0.35)
      so temporary confidence drops never cause boxes to flicker or disappear.
    - Never bridges across shot/scene boundaries.
    - Assigns persistent track_ids and preserves short genuine high-confidence detections.
    """
    if not detections:
        return []

    boundaries = sorted(scene_boundaries or [])

    def crosses_scene(t1: float, t2: float) -> bool:
        return any(t1 < b <= t2 for b in boundaries)

    frame_groups: list[tuple[float, list[RawFrameDetection]]] = []
    for det in sorted(detections, key=lambda d: (d.timestamp_s, -d.confidence)):
        if det.confidence < low_conf_threshold:
            continue
        if frame_groups and abs(frame_groups[-1][0] - det.timestamp_s) < 1e-4:
            frame_groups[-1][1].append(det)
        else:
            frame_groups.append((det.timestamp_s, [det]))

    active_tracks: list[Track] = []
    finished_tracks: list[Track] = []
    next_track_id = 1

    for ts, frame_dets in frame_groups:
        # Retire tracks that exceeded coasting window or crossed a shot cut
        still_active: list[Track] = []
        for tr in active_tracks:
            dt = ts - tr.last_detection.timestamp_s
            if dt > max_gap_s or crosses_scene(tr.last_detection.timestamp_s, ts):
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

        high_idxs = [i for i, d in enumerate(frame_dets) if d.confidence >= high_conf_threshold]
        low_idxs = [i for i, d in enumerate(frame_dets) if low_conf_threshold <= d.confidence < high_conf_threshold]
        all_track_idxs = list(range(len(active_tracks)))

        # Stage 1: High-confidence Hungarian matching
        m1, rem_tracks, rem_high = _match_stage(
            active_tracks, all_track_idxs, frame_dets, high_idxs, ts, iou_threshold=iou_threshold
        )
        for ti, di in m1:
            det = frame_dets[di]
            tr = active_tracks[ti]
            tr.detections.append(det)
            if det.box is not None:
                if tr.kalman is None:
                    tr.kalman = BoxKalmanFilter(det.box, det.timestamp_s)
                else:
                    tr.kalman.update(det.box, det.timestamp_s, confidence=det.confidence)

        # Stage 2: ByteTrack low-confidence recovery for unmatched active tracks
        if rem_tracks and low_idxs:
            m2, _, _ = _match_stage(
                active_tracks, rem_tracks, frame_dets, low_idxs, ts, iou_threshold=max(0.08, iou_threshold * 0.6)
            )
            for ti, di in m2:
                det = frame_dets[di]
                tr = active_tracks[ti]
                tr.detections.append(det)
                tr.low_conf_recovered_count += 1
                if det.box is not None:
                    if tr.kalman is None:
                        tr.kalman = BoxKalmanFilter(det.box, det.timestamp_s)
                    else:
                        tr.kalman.update(det.box, det.timestamp_s, confidence=det.confidence)

        # Spawn new tracks only from unmatched high-confidence detections
        for di in rem_high:
            det = frame_dets[di]
            kf = BoxKalmanFilter(det.box, det.timestamp_s) if det.box is not None else None
            active_tracks.append(
                Track(
                    category=det.category,
                    raw_label=det.raw_label,
                    track_id=next_track_id,
                    detections=[det],
                    kalman=kf,
                )
            )
            next_track_id += 1

    finished_tracks.extend(active_tracks)

    # Offline bidirectional pass: reconnect fragmented tracks of the same subject within a shot
    # (recovers brief complete occlusions where even low-confidence detections disappeared)
    reconnected = _bidirectional_reconnect(finished_tracks, max_bridge_s=max_gap_s, boundaries=boundaries)
    return reconnected


def _bidirectional_reconnect(
    tracks: list[Track],
    max_bridge_s: float,
    boundaries: list[float],
) -> list[Track]:
    if len(tracks) <= 1:
        return tracks

    def crosses_scene(t1: float, t2: float) -> bool:
        return any(t1 < b <= t2 for b in boundaries)

    ordered = sorted(tracks, key=lambda tr: tr.detections[0].timestamp_s)
    merged: list[Track] = []
    for tr in ordered:
        t_start = tr.detections[0].timestamp_s
        first_box = tr.detections[0].box
        best_prev: Track | None = None
        best_score = -1.0

        for prev in merged:
            if prev.category != tr.category:
                continue
            p_end = prev.detections[-1].timestamp_s
            gap = t_start - p_end
            if gap < -0.05 or gap > max_bridge_s or crosses_scene(p_end, t_start):
                continue
            prev_box = prev.predict_box(t_start)
            if prev_box is None and first_box is None:
                best_prev = prev
                best_score = 1.0
                break
            if prev_box is not None and first_box is not None:
                giou = compute_giou(prev_box, tuple(float(v) for v in first_box))
                px, py, pw, ph = prev_box
                fx, fy, fw, fh = first_box
                dist = math.hypot((px + pw / 2.0) - (fx + fw / 2.0), (py + ph / 2.0) - (fy + fh / 2.0))
                diag = max(1.0, math.hypot((pw + fw) / 2.0, (ph + fh) / 2.0))
                if giou >= -0.35 or dist <= diag * 1.8:
                    score = giou + max(0.0, 1.0 - dist / (diag * 1.8))
                    if score > best_score:
                        best_score = score
                        best_prev = prev

        if best_prev is not None:
            best_prev.detections.extend(tr.detections)
            best_prev.detections.sort(key=lambda d: d.timestamp_s)
            best_prev.low_conf_recovered_count += tr.low_conf_recovered_count
            # Rebuild Kalman filter across reconnected trajectory
            boxed = [d for d in best_prev.detections if d.box is not None]
            if boxed:
                kf = BoxKalmanFilter(boxed[0].box, boxed[0].timestamp_s)  # type: ignore[arg-type]
                for d in boxed[1:]:
                    kf.update(d.box, d.timestamp_s, confidence=d.confidence)  # type: ignore[arg-type]
                best_prev.kalman = kf
        else:
            merged.append(tr)
    return merged


# Legacy baseline alias preserved for A/B tracker comparison benchmarks & backward compatibility
def build_iou_tracks(
    detections: list[RawFrameDetection],
    max_gap_s: float = 1.0,
    iou_threshold: float = 0.12,
    scene_boundaries: list[float] | None = None,
) -> list[Track]:
    """Legacy greedy IoU tracker (retained for A/B benchmarking against ByteTrack-Kalman)."""
    if not detections:
        return []
    boundaries = sorted(scene_boundaries or [])

    def crosses_scene(t1: float, t2: float) -> bool:
        return any(t1 < b <= t2 for b in boundaries)

    frame_groups: list[tuple[float, list[RawFrameDetection]]] = []
    for det in sorted(detections, key=lambda d: (d.timestamp_s, -d.confidence)):
        if frame_groups and abs(frame_groups[-1][0] - det.timestamp_s) < 1e-4:
            frame_groups[-1][1].append(det)
        else:
            frame_groups.append((det.timestamp_s, [det]))

    active_tracks: list[Track] = []
    finished_tracks: list[Track] = []
    next_id = 1

    for ts, frame_dets in frame_groups:
        still_active: list[Track] = []
        for tr in active_tracks:
            if (ts - tr.last_detection.timestamp_s) > max_gap_s or crosses_scene(tr.last_detection.timestamp_s, ts):
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

        candidates: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(active_tracks):
            last_box = tr.last_detection.box
            for di, det in enumerate(frame_dets):
                if tr.category != det.category:
                    continue
                if last_box is not None and det.box is not None:
                    iou = compute_iou(last_box, det.box)
                    if iou >= iou_threshold:
                        candidates.append((iou, ti, di))
                elif last_box is None and det.box is None:
                    candidates.append((1.0, ti, di))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_t: set[int] = set()
        used_d: set[int] = set()
        for _s, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            active_tracks[ti].detections.append(frame_dets[di])
            used_t.add(ti)
            used_d.add(di)
        for di, det in enumerate(frame_dets):
            if di not in used_d:
                active_tracks.append(Track(category=det.category, raw_label=det.raw_label, track_id=next_id, detections=[det]))
                next_id += 1

    finished_tracks.extend(active_tracks)
    return finished_tracks


def smooth_and_interpolate_track(
    track: Track,
    step_s: float = 0.04,
    margin_pct: float = 0.12,
    margin_px: int = 8,
    motion_expand_gain: float = 0.12,
    frame_width: int | None = None,
    frame_height: int | None = None,
    pad_start_s: float | None = None,
    pad_end_s: float | None = None,
) -> list[TrackedBox]:
    """
    Apply offline bidirectional RTS Kalman smoothing, motion-aware mask expansion,
    conservative size envelope across occlusion gaps, and dense interpolation.
    """
    boxed = [d for d in track.detections if d.box is not None]
    if not boxed:
        return []

    # Use RTS smoothed trajectory when Kalman history exists
    smoothed_pts: list[tuple[float, tuple[float, float, float, float], tuple[float, float], float]] = []
    if track.kalman is not None and len(track.kalman.hist_x) >= 2:
        rts = track.kalman.rts_smooth()
        for idx, (t, (sx, sy, sw, sh), (vx, vy)) in enumerate(rts):
            raw_d = boxed[min(idx, len(boxed) - 1)]
            assert raw_d.box is not None
            # Conservative envelope: never shrink smaller than the raw detection box
            rx, ry, rw, rh = raw_d.box
            ux1 = min(sx, float(rx))
            uy1 = min(sy, float(ry))
            ux2 = max(sx + sw, float(rx + rw))
            uy2 = max(sy + sh, float(ry + rh))
            # Motion-aware expansion proportional to velocity
            mdx = int(round(min(sw * 0.45, abs(vx) * motion_expand_gain)))
            mdy = int(round(min(sh * 0.45, abs(vy) * motion_expand_gain)))
            tb = expand_tracked_box(
                TrackedBox(
                    timestamp_s=round(t, 3),
                    x=int(round(ux1)),
                    y=int(round(uy1)),
                    w=int(round(ux2 - ux1)),
                    h=int(round(uy2 - uy1)),
                    confidence=raw_d.confidence,
                    interpolated=False,
                ),
                margin_pct=margin_pct,
                margin_px=margin_px,
                frame_width=frame_width,
                frame_height=frame_height,
                extra_dx=mdx,
                extra_dy=mdy,
            )
            smoothed_pts.append((tb.timestamp_s, (float(tb.x), float(tb.y), float(tb.w), float(tb.h)), (vx, vy), tb.confidence))
    else:
        for d in boxed:
            assert d.box is not None
            tb = expand_tracked_box(
                TrackedBox(
                    timestamp_s=round(d.timestamp_s, 3),
                    x=d.box[0],
                    y=d.box[1],
                    w=d.box[2],
                    h=d.box[3],
                    confidence=d.confidence,
                    interpolated=False,
                ),
                margin_pct=margin_pct,
                margin_px=margin_px,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            smoothed_pts.append((tb.timestamp_s, (float(tb.x), float(tb.y), float(tb.w), float(tb.h)), (0.0, 0.0), tb.confidence))

    key_boxes = [
        TrackedBox(
            timestamp_s=round(t, 3),
            x=int(round(b[0])),
            y=int(round(b[1])),
            w=max(2, int(round(b[2]))),
            h=max(2, int(round(b[3]))),
            confidence=conf,
            interpolated=False,
        )
        for t, b, _, conf in smoothed_pts
    ]

    return interpolate_tracked_boxes(
        key_boxes,
        step_s=step_s,
        frame_width=frame_width,
        frame_height=frame_height,
        pad_start_s=pad_start_s,
        pad_end_s=pad_end_s,
    )


def interpolate_tracked_boxes(
    boxes: list[TrackedBox],
    step_s: float = 0.04,
    frame_width: int | None = None,
    frame_height: int | None = None,
    pad_start_s: float | None = None,
    pad_end_s: float | None = None,
) -> list[TrackedBox]:
    """
    Linearly interpolate bounding boxes between sampled detections (with conservative
    size retention during gaps) and extend edges to [pad_start_s, pad_end_s].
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
        # Pre-onset backward velocity projection recovers entering fast-moving subjects
        px, py = first.x, first.y
        if len(deduped) >= 2:
            nxt = deduped[1]
            dt_vel = nxt.timestamp_s - first.timestamp_s
            dt_back = min(0.5, first.timestamp_s - pad_start_s)
            if dt_vel > 1e-3:
                vx = (nxt.x - first.x) / dt_vel
                vy = (nxt.y - first.y) / dt_vel
                px = int(round(first.x - vx * dt_back * 0.65))
                py = int(round(first.y - vy * dt_back * 0.65))
                if frame_width is not None:
                    px = max(0, min(px, frame_width - first.w))
                if frame_height is not None:
                    py = max(0, min(py, frame_height - first.h))
        result.append(
            TrackedBox(
                timestamp_s=round(pad_start_s, 3),
                x=px,
                y=py,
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
        if dt > step_s * 1.2:
            steps = int(dt / step_s)
            # During occlusion gaps (>0.4s), conservatively keep envelope size >= max(a, b) * 0.95
            gap_expand = 1.08 if dt > 0.4 else 1.0
            for k in range(1, steps):
                alpha = k / float(steps)
                cx = (a.x + a.w / 2.0) * (1.0 - alpha) + (b.x + b.w / 2.0) * alpha
                cy = (a.y + a.h / 2.0) * (1.0 - alpha) + (b.y + b.h / 2.0) * alpha
                w = max(a.w * (1.0 - alpha) + b.w * alpha, min(a.w, b.w) * gap_expand)
                h = max(a.h * (1.0 - alpha) + b.h * alpha, min(a.h, b.h) * gap_expand)
                x = int(round(cx - w / 2.0))
                y = int(round(cy - h / 2.0))
                wi = max(2, int(round(w)))
                hi = max(2, int(round(h)))
                if frame_width is not None:
                    x = max(0, min(x, frame_width - 2))
                    wi = min(wi, frame_width - x)
                if frame_height is not None:
                    y = max(0, min(y, frame_height - 2))
                    hi = min(hi, frame_height - y)
                result.append(
                    TrackedBox(
                        timestamp_s=round(a.timestamp_s + dt * alpha, 3),
                        x=x,
                        y=y,
                        w=wi,
                        h=hi,
                        confidence=round(a.confidence * (1.0 - alpha) + b.confidence * alpha, 4),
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


def apply_asymmetric_mask_smoothing(
    boxes: list[TrackedBox],
    frame_width: int,
    frame_height: int,
    neighbor_union_radius: int = 1,
    shrink_rate_per_s: float = 0.22,
    max_shrink_per_step: float = 0.08,
    motion_pad_scale: float = 0.28,
) -> list[TrackedBox]:
    """
    Stabilize censorship mask geometry with:
    1. Neighboring-frame union (`±neighbor_union_radius` when time delta <= 0.65s) so
       fast motion and brief transitions never slip past mask edges.
    2. Bidirectional asymmetric smoothing:
       - Expansion is IMMEDIATE (zero lag when a region grows or moves).
       - Contraction is SLOW and evidence-driven (capped by `shrink_rate_per_s` and
         `max_shrink_per_step`), eliminating erratic box pulsing/shrinking while avoiding
         permanent global box inflation.
    3. Motion-aware edge padding proportional to center velocity.
    """
    if len(boxes) <= 1:
        return list(boxes)

    ordered = sorted(boxes, key=lambda b: b.timestamp_s)
    n = len(ordered)

    # 1. Local temporal union over close neighboring observations (<= 0.65s apart)
    unioned: list[tuple[float, float, float, float, float, float, bool]] = []
    for i, b in enumerate(ordered):
        x1, y1 = float(b.x), float(b.y)
        x2, y2 = float(b.x + b.w), float(b.y + b.h)
        for j in range(max(0, i - neighbor_union_radius), min(n, i + neighbor_union_radius + 1)):
            if j == i:
                continue
            nb = ordered[j]
            if abs(nb.timestamp_s - b.timestamp_s) <= 0.65:
                # Only union if boxes are plausibly the same moving subject (within 1.5x max diag)
                cx_a, cy_a = b.x + b.w * 0.5, b.y + b.h * 0.5
                cx_b, cy_b = nb.x + nb.w * 0.5, nb.y + nb.h * 0.5
                diag = max(32.0, math.hypot(max(b.w, nb.w), max(b.h, nb.h)))
                if math.hypot(cx_a - cx_b, cy_a - cy_b) <= diag * 1.4:
                    x1 = min(x1, float(nb.x))
                    y1 = min(y1, float(nb.y))
                    x2 = max(x2, float(nb.x + nb.w))
                    y2 = max(y2, float(nb.y + nb.h))
        unioned.append((b.timestamp_s, x1, y1, x2, y2, b.confidence, b.interpolated))

    # 2. Forward asymmetric envelope (immediate expand, slow contract)
    fwd: list[list[float]] = []
    for i, (t, x1, y1, x2, y2, conf, interp) in enumerate(unioned):
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)
        if i == 0:
            fwd.append([t, cx, cy, w, h, conf])
            continue
        pt, pcx, pcy, pw, ph, _ = fwd[-1]
        dt = max(0.01, min(1.0, t - pt))
        # Motion-aware directional padding on fast center shifts
        vx = (cx - pcx) / dt
        vy = (cy - pcy) / dt
        pad_x = min(w * 0.22, abs(vx) * dt * motion_pad_scale)
        pad_y = min(h * 0.22, abs(vy) * dt * motion_pad_scale)
        target_w = w + 2.0 * pad_x
        target_h = h + 2.0 * pad_y

        max_shrink = min(max_shrink_per_step, shrink_rate_per_s * dt)
        # Immediate expand, capped slow shrink
        nw = target_w if target_w >= pw else max(target_w, pw * (1.0 - max_shrink))
        nh = target_h if target_h >= ph else max(target_h, ph * (1.0 - max_shrink))
        # Ensure original raw box [x1..x2, y1..y2] is always 100% enclosed
        nw = max(nw, x2 - x1)
        nh = max(nh, y2 - y1)
        fwd.append([t, cx, cy, nw, nh, conf])

    # 3. Backward asymmetric pass (prevents sudden pre-onset small boxes before expansion)
    bwd = [row[:] for row in fwd]
    for i in range(n - 2, -1, -1):
        t, cx, cy, w, h, conf = bwd[i]
        nt, _, _, nw_next, nh_next, _ = bwd[i + 1]
        dt = max(0.01, min(1.0, nt - t))
        max_shrink = min(max_shrink_per_step, shrink_rate_per_s * dt)
        # Do not allow frame i to be dramatically smaller than frame i+1 right before it
        bwd[i][3] = max(w, nw_next * (1.0 - max_shrink))
        bwd[i][4] = max(h, nh_next * (1.0 - max_shrink))

    out: list[TrackedBox] = []
    for i, (t, cx, cy, w, h, conf) in enumerate(bwd):
        _, rx1, ry1, rx2, ry2, _, interp = unioned[i]
        x1 = min(rx1, cx - w * 0.5)
        y1 = min(ry1, cy - h * 0.5)
        x2 = max(rx2, cx + w * 0.5)
        y2 = max(ry2, cy + h * 0.5)
        ix1 = max(0, min(frame_width - 4, int(round(x1))))
        iy1 = max(0, min(frame_height - 4, int(round(y1))))
        ix2 = max(ix1 + 4, min(frame_width, int(round(x2))))
        iy2 = max(iy1 + 4, min(frame_height, int(round(y2))))
        out.append(
            TrackedBox(
                timestamp_s=round(t, 3),
                x=ix1,
                y=iy1,
                w=ix2 - ix1,
                h=iy2 - iy1,
                confidence=round(conf, 4),
                interpolated=interp,
            )
        )
    return out
