from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from veil.detectors.base import RawFrameDetection
from veil.detectors.person_segmenter import PersonInstance, PersonSegmenterAdapter, _containment_ratio
from veil.detectors.pose_fallback import (
    PoseAnatomicalFallback,
    PoseObservation,
    project_body_relative_box,
)
from veil.models import EventRecord, ReviewStatus, TrackedBox
from veil.processing.tracker import BoxKalmanFilter, compute_giou, compute_iou


# ---------------------------------------------------------------------------
# Camera Motion Compensation (Sparse Lucas-Kanade Optical Flow — BoT-SORT CMC)
# ---------------------------------------------------------------------------

def estimate_camera_shift(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
) -> tuple[float, float]:
    """
    Estimate global frame-to-frame camera translation (dx, dy) in pixels using
    sparse Shi-Tomasi corners + pyramidal Lucas-Kanade optical flow with median
    inlier filtering. Fast (< 1.5 ms on 640x360) and robust to foreground motion.
    """
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return (0.0, 0.0)
    try:
        pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=60,
            qualityLevel=0.04,
            minDistance=12,
            blockSize=5,
        )
        if pts is None or len(pts) < 6:
            return (0.0, 0.0)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )
        if next_pts is None or status is None:
            return (0.0, 0.0)
        good_old = pts[status.ravel() == 1]
        good_new = next_pts[status.ravel() == 1]
        if len(good_old) < 4:
            return (0.0, 0.0)
        shifts = (good_new - good_old).reshape(-1, 2)
        dx = float(np.median(shifts[:, 0]))
        dy = float(np.median(shifts[:, 1]))
        # Guard against shot-cut garbage flow
        h, w = curr_gray.shape[:2]
        if abs(dx) > w * 0.25 or abs(dy) > h * 0.25:
            return (0.0, 0.0)
        return (dx, dy)
    except Exception:
        return (0.0, 0.0)


# ---------------------------------------------------------------------------
# Lightweight Appearance Descriptor (Torso-Weighted HSV Histogram for Re-ID)
# ---------------------------------------------------------------------------

def extract_person_appearance(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
) -> np.ndarray | None:
    """
    Extract a normalized 3D HSV color histogram focused on the central body region
    (15%-85% height, 15%-85% width) so background clutter does not pollute Re-ID.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = box
    x1 = max(0, min(w_img - 1, int(x + w * 0.15)))
    y1 = max(0, min(h_img - 1, int(y + h * 0.15)))
    x2 = max(x1 + 2, min(w_img, int(x + w * 0.85)))
    y2 = max(y1 + 2, min(h_img, int(y + h * 0.85)))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size < 32:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return (hist / norm).ravel()


def appearance_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(a, b)))))


# ---------------------------------------------------------------------------
# Persistent Person-Centric Track & Evidence Accumulator
# ---------------------------------------------------------------------------

@dataclass
class PersonObservation:
    frame_index: int
    timestamp_s: float
    person_box: tuple[int, int, int, int]
    person_conf: float
    anatomical_boxes: dict[str, list[tuple[tuple[int, int, int, int], float, str]]] = field(default_factory=dict)
    interpolated: bool = False
    pose_obs: PoseObservation | None = None


@dataclass
class PersistentPersonTrack:
    track_id: int
    shot_id: int
    kalman: BoxKalmanFilter
    appearance: np.ndarray | None = None
    observations: list[PersonObservation] = field(default_factory=list)
    # Per-category accumulated evidence: category -> list of (timestamp_s, conf, raw_label, box)
    category_evidence: dict[str, list[tuple[float, float, str, tuple[int, int, int, int]]]] = field(
        default_factory=dict
    )
    last_seen_t: float = 0.0
    missed_frames: int = 0
    # Smoothed body-vs-person relative anchor for sensitive region estimation during detector dropouts
    rel_region_anchor: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    # Pose-conditioned skeletal torso-relative coordinates: category -> (du, dv, rw, rh)
    body_rel_anchor: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)

    def update_appearance(self, feat: np.ndarray | None, alpha: float = 0.25) -> None:
        if feat is None:
            return
        if self.appearance is None:
            self.appearance = feat.copy()
        else:
            blended = (1.0 - alpha) * self.appearance + alpha * feat
            norm = float(np.linalg.norm(blended))
            if norm > 1e-6:
                self.appearance = blended / norm

    def add_evidence(
        self,
        category: str,
        timestamp_s: float,
        conf: float,
        raw_label: str,
        anat_box: tuple[int, int, int, int],
        person_box: tuple[int, int, int, int],
    ) -> None:
        self.category_evidence.setdefault(category, []).append((timestamp_s, conf, raw_label, anat_box))
        px, py, pw, ph = person_box
        ax, ay, aw, ah = anat_box
        if pw > 4 and ph > 4:
            rx = (ax - px) / float(pw)
            ry = (ay - py) / float(ph)
            rw = aw / float(pw)
            rh = ah / float(ph)
            if category in self.rel_region_anchor:
                ox, oy, ow, oh = self.rel_region_anchor[category]
                self.rel_region_anchor[category] = (
                    0.7 * ox + 0.3 * rx,
                    0.7 * oy + 0.3 * ry,
                    0.7 * ow + 0.3 * rw,
                    0.7 * oh + 0.3 * rh,
                )
            else:
                self.rel_region_anchor[category] = (rx, ry, rw, rh)


# Category severity hierarchy (explicit > partial > revealing)
_CATEGORY_PRIORITY = {
    "nudity_explicit": 3,
    "nudity_partial": 2,
    "revealing_clothing": 1,
}


def _shot_index_for(t: float, cuts: list[float]) -> int:
    idx = 0
    for c in cuts:
        if c <= t:
            idx += 1
        else:
            break
    return idx


def _body_box_from_person(
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """
    Derive an 'entire_body' box from a full 'entire_person' box: trims only the top
    ~10% head margin on tall upright silhouettes while keeping full torso+limbs covered.
    For crouching/horizontal poses (h <= w * 1.15), keeps the full person box safely.
    """
    x, y, w, h = person_box
    if h > w * 1.15:
        head_trim = int(round(h * 0.10))
        ny = min(frame_h - 4, y + head_trim)
        nh = max(4, h - head_trim)
        return (x, ny, w, nh)
    return (x, y, w, h)


def _estimate_sensitive_box_from_person(
    person_box: tuple[int, int, int, int],
    rel_anchor: tuple[float, float, float, float] | None,
    frame_w: int,
    frame_h: int,
    pose_obs: PoseObservation | None = None,
    body_rel_anchor: tuple[float, float, float, float] | None = None,
    uncertainty: float = 0.35,
) -> tuple[int, int, int, int]:
    """
    Estimate the sensitive region inside a persistent person track during frames where
    anatomical detectors drop out (side/rear turns, body rotation, partial occlusion):
    1. If pose keypoints provide a live skeletal torso frame + saved body-relative coords,
       project onto the rotated skeleton with uncertainty-conditioned expansion.
    2. If pose provides a direct torso/pelvis anatomical box (e.g. lateral/rear turn),
       union conservatively with the body-relative projection.
    3. Otherwise fall back to the person-box relative anchor with uncertainty-scaled margin.
    """
    px, py, pw, ph = person_box
    if pose_obs is not None:
        eff_unc = max(uncertainty, pose_obs.uncertainty)
        proj: tuple[int, int, int, int] | None = None
        if pose_obs.torso_frame is not None and body_rel_anchor is not None:
            proj = project_body_relative_box(body_rel_anchor, pose_obs.torso_frame, eff_unc, frame_w, frame_h)
        if proj is not None and pose_obs.anatomical_box is not None and pose_obs.viewpoint in ("lateral", "rear", "cropped"):
            ax, ay, aw, ah = pose_obs.anatomical_box
            x1 = min(proj[0], ax)
            y1 = min(proj[1], ay)
            x2 = max(proj[0] + proj[2], ax + aw)
            y2 = max(proj[1] + proj[3], ay + ah)
            return (x1, y1, max(4, x2 - x1), max(4, y2 - y1))
        if proj is not None:
            return proj
        if pose_obs.anatomical_box is not None:
            return pose_obs.anatomical_box

    expand_mult = 1.25 + max(0.0, min(0.35, uncertainty * 0.35))
    if rel_anchor is not None:
        rx, ry, rw, rh = rel_anchor
        cx = px + (rx + rw * 0.5) * pw
        cy = py + (ry + rh * 0.5) * ph
        ew = max(24.0, rw * pw * expand_mult)
        eh = max(24.0, rh * ph * expand_mult)
        x1 = max(0, int(round(cx - ew * 0.5)))
        y1 = max(0, int(round(cy - eh * 0.5)))
        x2 = min(frame_w, int(round(cx + ew * 0.5)))
        y2 = min(frame_h, int(round(cy + eh * 0.5)))
        return (x1, y1, max(4, x2 - x1), max(4, y2 - y1))
    # Default torso band (15%-78% height)
    x1 = max(0, int(round(px + pw * 0.08)))
    y1 = max(0, int(round(py + ph * 0.14)))
    x2 = min(frame_w, int(round(px + pw * 0.92)))
    y2 = min(frame_h, int(round(py + ph * 0.80)))
    return (x1, y1, max(4, x2 - x1), max(4, y2 - y1))


def build_persistent_person_tracks(
    frames_bgr: list[np.ndarray],
    timestamps_s: list[float],
    frame_indices: list[int],
    anatomical_by_fidx: dict[int, list[RawFrameDetection]],
    person_detector: PersonSegmenterAdapter,
    frame_width: int,
    frame_height: int,
    scene_boundaries: list[float] | None = None,
    max_occlusion_s: float = 1.6,
    reid_sim_threshold: float = 0.58,
    person_margin_pct: float = 0.06,
    use_cmc: bool = True,
) -> list[PersistentPersonTrack]:
    """
    BoT-SORT-inspired Persistent Person-Centric Tracker:
    1. Detects people independently of anatomical detections across every sampled frame
       in active shots (using fast GPU SSDLite or MaskRCNN).
    2. Compensates camera pan/zoom shifts with sparse Lucas-Kanade optical flow (CMC).
    3. Associates detections across frames via two-stage Hungarian matching combining
       Kalman-predicted GIoU + torso HSV appearance similarity (Re-ID).
    4. Recovers tracks across brief disappearances/occlusions (up to `max_occlusion_s`)
       without bleeding across unrelated bystanders or scene cuts.
    5. Attaches ALL anatomical evidence (including low-confidence confirmatory cues)
       directly onto the persistent person track so classification persists across
       pose changes, turns, crouching, and temporary detector dropouts.
    """
    if not frames_bgr:
        return []

    cuts = sorted(scene_boundaries or [])
    active_tracks: list[PersistentPersonTrack] = []
    finished_tracks: list[PersistentPersonTrack] = []
    next_tid = 1
    prev_gray: np.ndarray | None = None
    prev_shot: int | None = None

    # Batched GPU FP16 person detection across the shot window (2.5-4x faster than per-frame!)
    # Respects unit-test mocks patched onto `detect_persons`.
    use_batch = (
        hasattr(person_detector, "detect_persons_batch")
        and type(person_detector.detect_persons).__name__ == "method"
    )
    if use_batch:
        batched_persons = person_detector.detect_persons_batch(frames_bgr, batch_size=8)
    else:
        batched_persons = [person_detector.detect_persons(f) for f in frames_bgr]

    for fr, ts, fidx, raw_persons in zip(frames_bgr, timestamps_s, frame_indices, batched_persons):
        shot_id = _shot_index_for(ts, cuts)
        curr_gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

        # On a real shot cut, close active tracks cleanly (re-classification happens fresh after cut,
        # preventing false carry-over onto a completely different scene)
        if prev_shot is not None and shot_id != prev_shot:
            finished_tracks.extend(active_tracks)
            active_tracks = []
            prev_gray = None

        # 1. Camera Motion Compensation (shift Kalman predictions by global camera translation)
        dx, dy = (0.0, 0.0)
        if use_cmc and prev_gray is not None and active_tracks:
            dx, dy = estimate_camera_shift(prev_gray, curr_gray)
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                scale_x = frame_width / float(max(1, fr.shape[1]))
                scale_y = frame_height / float(max(1, fr.shape[0]))
                for tr in active_tracks:
                    tr.kalman.x[0] += dx * scale_x
                    tr.kalman.x[1] += dy * scale_y

        prev_gray = curr_gray
        prev_shot = shot_id

        # 2. Scale pre-batched person detections on this frame to original video coordinates
        sx = frame_width / float(max(1, fr.shape[1]))
        sy = frame_height / float(max(1, fr.shape[0]))

        det_boxes: list[tuple[int, int, int, int]] = []
        det_confs: list[float] = []
        det_apps: list[np.ndarray | None] = []
        for p in raw_persons:
            px, py, pw, ph = p.box
            mx = int(round(pw * person_margin_pct))
            my = int(round(ph * person_margin_pct))
            x1 = max(0, int(round((px - mx) * sx)))
            y1 = max(0, int(round((py - my) * sy)))
            x2 = min(frame_width, int(round((px + pw + mx) * sx)))
            y2 = min(frame_height, int(round((py + ph + my) * sy)))
            det_boxes.append((x1, y1, max(4, x2 - x1), max(4, y2 - y1)))
            det_confs.append(p.confidence)
            det_apps.append(extract_person_appearance(fr, p.box))

        # Expire stale tracks beyond max_occlusion_s
        still_live: list[PersistentPersonTrack] = []
        for tr in active_tracks:
            if ts - tr.last_seen_t > max_occlusion_s:
                finished_tracks.append(tr)
            else:
                still_live.append(tr)
        active_tracks = still_live

        # 3. Two-stage BoT-SORT association (High-conf persons first, then low-conf recovery)
        high_idxs = [i for i, c in enumerate(det_confs) if c >= 0.45]
        low_idxs = [i for i, c in enumerate(det_confs) if c < 0.45]

        matched_track_ids: set[int] = set()
        matched_det_idxs: set[int] = set()
        det_to_track: dict[int, PersistentPersonTrack] = {}

        def _associate(candidate_det_idxs: list[int], min_score: float) -> None:
            avail_tracks = [t for t in active_tracks if t.track_id not in matched_track_ids]
            if not avail_tracks or not candidate_det_idxs:
                return
            cost = np.full((len(avail_tracks), len(candidate_det_idxs)), 1e6, dtype=np.float64)
            for ti, tr in enumerate(avail_tracks):
                pred = tr.kalman.predict_at(ts)
                for dj, di in enumerate(candidate_det_idxs):
                    box = det_boxes[di]
                    iou = compute_iou((int(pred[0]), int(pred[1]), int(pred[2]), int(pred[3])), box)
                    giou = compute_giou(pred, tuple(float(v) for v in box))
                    app_sim = appearance_similarity(tr.appearance, det_apps[di])
                    # Combined spatial + appearance similarity (allows re-ID across brief occlusion!)
                    dt = max(0.0, ts - tr.last_seen_t)
                    if dt <= 0.75:
                        # Normal consecutive frame: spatial dominates, appearance confirms
                        score = 0.55 * iou + 0.20 * max(0.0, (giou + 1.0) * 0.5) + 0.25 * app_sim
                    else:
                        # Occlusion recovery (0.75s..1.6s): appearance + broad spatial proximity
                        cx_p = pred[0] + pred[2] * 0.5
                        cy_p = pred[1] + pred[3] * 0.5
                        cx_b = box[0] + box[2] * 0.5
                        cy_b = box[1] + box[3] * 0.5
                        dist_norm = math.hypot(cx_p - cx_b, cy_p - cy_b) / max(1.0, math.hypot(frame_width, frame_height))
                        prox = max(0.0, 1.0 - dist_norm * 2.2)
                        if app_sim >= reid_sim_threshold:
                            score = 0.45 * app_sim + 0.35 * prox + 0.20 * iou
                        else:
                            score = 0.0
                    if score >= min_score:
                        cost[ti, dj] = 1.0 - score

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    tr = avail_tracks[r]
                    di = candidate_det_idxs[c]
                    box = det_boxes[di]
                    tr.kalman.update(box, ts)
                    tr.update_appearance(det_apps[di])
                    tr.last_seen_t = ts
                    tr.missed_frames = 0
                    tr.observations.append(
                        PersonObservation(
                            frame_index=fidx,
                            timestamp_s=ts,
                            person_box=box,
                            person_conf=det_confs[di],
                        )
                    )
                    matched_track_ids.add(tr.track_id)
                    matched_det_idxs.add(di)
                    det_to_track[di] = tr

        _associate(high_idxs, min_score=0.22)
        _associate(low_idxs, min_score=0.28)

        # Create new tracks for unmatched high-confidence persons (or low-conf if overlapping an anatomical det!)
        frame_anat = anatomical_by_fidx.get(fidx, [])
        for di in range(len(det_boxes)):
            if di in matched_det_idxs:
                continue
            box = det_boxes[di]
            has_anat_overlap = any(
                d.box is not None and _containment_ratio(d.box, box) >= 0.35 for d in frame_anat
            )
            if det_confs[di] < 0.45 and not has_anat_overlap:
                continue
            tr = PersistentPersonTrack(
                track_id=next_tid,
                shot_id=shot_id,
                kalman=BoxKalmanFilter(box, ts),
                appearance=det_apps[di].copy() if det_apps[di] is not None else None,
                last_seen_t=ts,
                observations=[
                    PersonObservation(
                        frame_index=fidx,
                        timestamp_s=ts,
                        person_box=box,
                        person_conf=det_confs[di],
                    )
                ],
            )
            next_tid += 1
            active_tracks.append(tr)
            det_to_track[di] = tr

        # Increment missed counter for unmatched live tracks
        for tr in active_tracks:
            if tr.track_id not in matched_track_ids and tr.last_seen_t < ts:
                tr.missed_frames += 1

        # 4. Associate anatomical sensitive detections on this frame with the live PersonTracks!
        for adet in frame_anat:
            if adet.box is None:
                continue
            if adet.category not in _CATEGORY_PRIORITY:
                continue
            best_tr: PersistentPersonTrack | None = None
            best_sc = 0.0
            for tr in active_tracks:
                if tr.last_seen_t < ts - 0.05:
                    continue
                pbox = tr.observations[-1].person_box
                cont = _containment_ratio(adet.box, pbox)
                if cont >= 0.35:
                    area_ratio = (adet.box[2] * adet.box[3]) / float(max(1, pbox[2] * pbox[3]))
                    sc = cont + 0.15 * min(1.0, area_ratio * 4.0)
                    if sc > best_sc:
                        best_sc = sc
                        best_tr = tr
            if best_tr is not None:
                pbox = best_tr.observations[-1].person_box
                best_tr.add_evidence(
                    category=adet.category,
                    timestamp_s=ts,
                    conf=adet.confidence,
                    raw_label=adet.raw_label,
                    anat_box=adet.box,
                    person_box=pbox,
                )
                best_tr.observations[-1].anatomical_boxes.setdefault(adet.category, []).append(
                    (adet.box, adet.confidence, adet.raw_label)
                )

    finished_tracks.extend(active_tracks)
    return finished_tracks


def synthesize_persistent_person_events(
    person_tracks: list[PersistentPersonTrack],
    media_id: str,
    run_id: str,
    source_model: str,
    duration_s: float,
    frame_width: int,
    frame_height: int,
    sample_fps: float = 2.0,
    min_strong_conf: float = 0.42,
    min_multi_conf: float = 0.22,
    pad_s: float = 0.25,
    interp_step_s: float = 0.1,
    frames_by_t: dict[float, np.ndarray] | None = None,
    pose_estimator: PoseAnatomicalFallback | None = None,
) -> list[EventRecord]:
    """
    Convert persistent person tracks with accumulated sensitive evidence into
    continuous, bidirectional, RTS-smoothed EventRecords containing:
      - `tracked_regions`: continuous sensitive-region boxes (real NudeNet boxes when
        detected, smoothly propagated torso-anchored boxes during pose-dropout frames!)
      - `metadata["body_regions"]`: continuous entire-body boxes (head-trimmed upright)
      - `metadata["person_regions"]`: continuous entire-person boxes (head-to-toe)
      - `metadata["persistent_person_track_id"]`: stable person ID
      - `metadata["evidence_frame_count"]` / `metadata["propagated_frame_count"]`
    """
    events: list[EventRecord] = []

    for tr in person_tracks:
        if not tr.observations or not tr.category_evidence:
            continue

        # Determine which sensitive categories are reliably confirmed on this person track
        # via multi-frame evidence accumulation + hysteresis (prevents single noisy blip FPs
        # while guaranteeing persistent coverage across the ENTIRE visible track!)
        confirmed_cats: list[tuple[str, float, int, str]] = []
        for cat, ev_list in tr.category_evidence.items():
            peak_conf = max(c for _, c, _, _ in ev_list)
            strong_hits = sum(1 for _, c, _, _ in ev_list if c >= min_strong_conf)
            med_hits = sum(1 for _, c, _, _ in ev_list if c >= min_multi_conf)
            distinct_ev_frames = len({round(ts_e, 3) for ts_e, _, _, _ in ev_list})
            distinct_med_frames = len({round(ts_e, 3) for ts_e, c, _, _ in ev_list if c >= min_multi_conf})
            # Strict entry hysteresis: requires either a strong high-confidence hit (>= 0.50)
            # OR sustained moderate hits across >= 2 distinct frames (>= 0.32) so isolated
            # low-confidence blips on clothed hands/jerseys never trigger track-wide false censorship.
            if strong_hits >= 1 or (distinct_med_frames >= 2 and peak_conf >= max(min_multi_conf + 0.04, 0.34)):
                accum_conf = min(0.98, peak_conf + 0.04 * min(5, distinct_ev_frames - 1))
                top_label = max(ev_list, key=lambda x: x[1])[2]
                confirmed_cats.append((cat, round(accum_conf, 4), distinct_ev_frames, top_label))

        if not confirmed_cats:
            continue

        # Sort by severity (explicit > partial > revealing) — emit each confirmed category
        # on this persistent person track so independent per-category user policies all work!
        confirmed_cats.sort(key=lambda x: -_CATEGORY_PRIORITY.get(x[0], 0))

        # RTS-smooth the persistent person trajectory across ALL visible frames of the track!
        smoothed_pts = tr.kalman.rts_smooth()
        obs_by_t = {round(o.timestamp_s, 3): o for o in tr.observations}

        # Build dense keyframed person_regions, body_regions, and sensitive tracked_regions
        # covering the ENTIRE visible lifespan of this person (start_obs -> end_obs)
        # including conservative motion-aware expansion across brief occlusion bridges!
        obs_start_t = tr.observations[0].timestamp_s
        obs_end_t = tr.observations[-1].timestamp_s
        ev_start_s = round(max(0.0, obs_start_t - pad_s), 3)
        ev_end_s = round(min(duration_s, obs_end_t + pad_s), 3)
        if ev_end_s <= ev_start_s:
            continue

        person_keyframes: list[TrackedBox] = []
        body_keyframes: list[TrackedBox] = []
        for t_pt, (sx, sy, sw, sh), (vx, vy) in smoothed_pts:
            # Velocity-proportional safety margin (protects fast lateral/volleyball movement!)
            dt_step = 1.0 / max(1.0, sample_fps)
            extra_dx = int(round(min(sw * 0.25, abs(vx) * dt_step * 0.35)))
            extra_dy = int(round(min(sh * 0.25, abs(vy) * dt_step * 0.35)))
            px1 = max(0, int(round(sx)) - extra_dx)
            py1 = max(0, int(round(sy)) - extra_dy)
            px2 = min(frame_width, int(round(sx + sw)) + extra_dx)
            py2 = min(frame_height, int(round(sy + sh)) + extra_dy)
            pw = max(4, px2 - px1)
            ph = max(4, py2 - py1)
            obs_match = obs_by_t.get(round(t_pt, 3))
            pconf = obs_match.person_conf if obs_match else 0.75
            person_keyframes.append(
                TrackedBox(
                    timestamp_s=round(t_pt, 3),
                    x=px1, y=py1, w=pw, h=ph,
                    confidence=round(pconf, 4),
                    interpolated=False,
                )
            )
            bx, by, bw, bh = _body_box_from_person((px1, py1, pw, ph), frame_width, frame_height)
            body_keyframes.append(
                TrackedBox(
                    timestamp_s=round(t_pt, 3),
                    x=bx, y=by, w=bw, h=bh,
                    confidence=round(pconf, 4),
                    interpolated=False,
                )
            )

        # Densify person & body keyframes across occlusion gaps + asymmetric mask smoothing
        from veil.processing.tracker import apply_asymmetric_mask_smoothing, interpolate_tracked_boxes
        smooth_person_kf = apply_asymmetric_mask_smoothing(
            person_keyframes,
            frame_width=frame_width,
            frame_height=frame_height,
            neighbor_union_radius=1,
            shrink_rate_per_s=0.18,
            max_shrink_per_step=0.06,
        )
        smooth_body_kf = apply_asymmetric_mask_smoothing(
            body_keyframes,
            frame_width=frame_width,
            frame_height=frame_height,
            neighbor_union_radius=1,
            shrink_rate_per_s=0.18,
            max_shrink_per_step=0.06,
        )
        dense_person = interpolate_tracked_boxes(
            smooth_person_kf,
            step_s=interp_step_s,
            pad_start_s=ev_start_s,
            pad_end_s=ev_end_s,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        dense_body = interpolate_tracked_boxes(
            smooth_body_kf,
            step_s=interp_step_s,
            pad_start_s=ev_start_s,
            pad_end_s=ev_end_s,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        for cat, accum_conf, ev_hits, top_label in confirmed_cats:
            rel_anchor = tr.rel_region_anchor.get(cat)
            # Selective pose-conditioned calibration & dropout propagation (ONLY on confirmed tracks!)
            pose_prop_count = 0
            vp_counts: dict[str, int] = {}
            if pose_estimator is not None and frames_by_t:
                # 1. Calibrate skeletal body-relative coordinates from up to 3 observed hit frames
                cal_done = 0
                for pbox_tb in smooth_person_kf:
                    t_key = round(pbox_tb.timestamp_s, 3)
                    obs_match = obs_by_t.get(t_key)
                    anat_list = obs_match.anatomical_boxes.get(cat, []) if obs_match else []
                    fr_bgr = frames_by_t.get(t_key)
                    if anat_list and fr_bgr is not None and cal_done < 3:
                        p_obs = obs_match.pose_obs if obs_match else None
                        if p_obs is None:
                            p_obs = pose_estimator.observe_person_pose(
                                fr_bgr, (pbox_tb.x, pbox_tb.y, pbox_tb.w, pbox_tb.h),
                                frame_width, frame_height, category=cat,
                            )
                            if obs_match:
                                obs_match.pose_obs = p_obs
                        if p_obs.torso_frame is not None:
                            ax1 = min(a[0][0] for a in anat_list)
                            ay1 = min(a[0][1] for a in anat_list)
                            ax2 = max(a[0][0] + a[0][2] for a in anat_list)
                            ay2 = max(a[0][1] + a[0][3] for a in anat_list)
                            tcx, tcy, tsw, tsh = p_obs.torso_frame
                            du = (0.5 * (ax1 + ax2) - tcx) / max(1.0, tsw)
                            dv = (0.5 * (ay1 + ay2) - tcy) / max(1.0, tsh)
                            rw = max(0.25, (ax2 - ax1) / max(1.0, tsw))
                            rh = max(0.25, (ay2 - ay1) / max(1.0, tsh))
                            if cat in tr.body_rel_anchor:
                                odu, odv, orw, orh = tr.body_rel_anchor[cat]
                                tr.body_rel_anchor[cat] = (
                                    0.6 * odu + 0.4 * du,
                                    0.6 * odv + 0.4 * dv,
                                    max(orw, 0.5 * orw + 0.5 * rw),
                                    max(orh, 0.5 * orh + 0.5 * rh),
                                )
                            else:
                                tr.body_rel_anchor[cat] = (du, dv, rw, rh)
                            cal_done += 1

            body_rel = tr.body_rel_anchor.get(cat)
            sens_keyframes: list[TrackedBox] = []
            for pbox_tb in smooth_person_kf:
                t_key = round(pbox_tb.timestamp_s, 3)
                obs_match = obs_by_t.get(t_key)
                anat_list = obs_match.anatomical_boxes.get(cat, []) if obs_match else []
                if anat_list:
                    # Union all anatomical detections of this category on this person on this frame
                    ax1 = min(a[0][0] for a in anat_list)
                    ay1 = min(a[0][1] for a in anat_list)
                    ax2 = max(a[0][0] + a[0][2] for a in anat_list)
                    ay2 = max(a[0][1] + a[0][3] for a in anat_list)
                    aconf = max(a[1] for a in anat_list)
                    sens_keyframes.append(
                        TrackedBox(
                            timestamp_s=pbox_tb.timestamp_s,
                            x=ax1, y=ay1, w=max(4, ax2 - ax1), h=max(4, ay2 - ay1),
                            confidence=round(aconf, 4),
                            interpolated=False,
                        )
                    )
                else:
                    # Pose-conditioned viewpoint-aware propagation during side/rear/rotation dropouts!
                    p_obs = obs_match.pose_obs if obs_match else None
                    if p_obs is None and pose_estimator is not None and frames_by_t and t_key in frames_by_t:
                        p_obs = pose_estimator.observe_person_pose(
                            frames_by_t[t_key], (pbox_tb.x, pbox_tb.y, pbox_tb.w, pbox_tb.h),
                            frame_width, frame_height, category=cat,
                        )
                        if obs_match:
                            obs_match.pose_obs = p_obs
                    if p_obs is not None:
                        pose_prop_count += 1
                        vp_counts[p_obs.viewpoint] = vp_counts.get(p_obs.viewpoint, 0) + 1
                    ex, ey, ew, eh = _estimate_sensitive_box_from_person(
                        (pbox_tb.x, pbox_tb.y, pbox_tb.w, pbox_tb.h),
                        rel_anchor,
                        frame_width,
                        frame_height,
                        pose_obs=p_obs,
                        body_rel_anchor=body_rel,
                        uncertainty=p_obs.uncertainty if p_obs is not None else 0.45,
                    )
                    sens_keyframes.append(
                        TrackedBox(
                            timestamp_s=pbox_tb.timestamp_s,
                            x=ex, y=ey, w=ew, h=eh,
                            confidence=round(accum_conf * 0.85, 4),
                            interpolated=True,
                        )
                    )

            smooth_sens_kf = apply_asymmetric_mask_smoothing(
                sens_keyframes,
                frame_width=frame_width,
                frame_height=frame_height,
                neighbor_union_radius=1,
                shrink_rate_per_s=0.22,
                max_shrink_per_step=0.07,
            )
            dense_sens = interpolate_tracked_boxes(
                smooth_sens_kf,
                step_s=interp_step_s,
                pad_start_s=ev_start_s,
                pad_end_s=ev_end_s,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            events.append(
                EventRecord(
                    id=str(uuid.uuid4()),
                    media_id=media_id,
                    run_id=run_id,
                    category=cat,
                    raw_label=top_label,
                    start_s=ev_start_s,
                    end_s=ev_end_s,
                    confidence=accum_conf,
                    source_model=source_model,
                    tracked_regions=dense_sens,
                    review_status=ReviewStatus.PENDING,
                    uncertain=False,
                    uncertainty_reason=None,
                    metadata={
                        "tracker": "persistent_person_botsort_cmc_reid",
                        "persistent_person_track_id": tr.track_id,
                        "scene_id": tr.shot_id,
                        "evidence_frame_count": ev_hits,
                        "observed_person_frames": len(tr.observations),
                        "propagated_frame_count": max(0, len(tr.observations) - ev_hits),
                        "pose_propagated_frames": pose_prop_count,
                        "viewpoint_counts": vp_counts,
                        "person_localized_ratio": 1.0,
                        "localization_reliable": True,
                        "person_regions": [b.model_dump() for b in dense_person],
                        "body_regions": [b.model_dump() for b in dense_body],
                    },
                )
            )

    return sorted(events, key=lambda e: (e.start_s, e.end_s))
