from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np

# COCO 17-keypoint indices:
# 0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear
# 5: left_shoulder, 6: right_shoulder, 11: left_hip, 12: right_hip, 13: left_knee, 14: right_knee
_FACE_INDICES = (0, 1, 2)
_SHOULDER_INDICES = (5, 6)
_HIP_INDICES = (11, 12)
_KNEE_INDICES = (13, 14)


@dataclass
class PoseObservation:
    viewpoint: str  # "frontal" | "lateral" | "rear" | "cropped" | "occluded"
    uncertainty: float  # 0.0 (high confidence frontal) .. 1.0 (occluded/uncertain)
    torso_frame: tuple[float, float, float, float] | None  # (cx, cy, span_w, span_h) in full-frame px
    anatomical_box: tuple[int, int, int, int] | None  # conservative chest+pelvis box in full-frame px
    visible_torso_kps: int = 0


def _classify_viewpoint_and_torso(
    pts_full: np.ndarray,
    kp_scores: np.ndarray,
    person_box: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    category: str = "nudity_explicit",
) -> PoseObservation:
    """
    Classify person viewpoint (frontal / lateral / rear / cropped / occluded) from
    COCO 17 keypoints and derive a body-relative torso coordinate frame + conservative
    anatomical box that remains valid during body rotation and side/rear turns.
    """
    px, py, pw, ph = person_box
    vis = lambda idx: float(pts_full[idx, 2]) > 0.5 and float(kp_scores[idx]) > -1.0

    face_vis = sum(1 for i in _FACE_INDICES if vis(i))
    sh_pts = [(float(pts_full[i, 0]), float(pts_full[i, 1])) for i in _SHOULDER_INDICES if vis(i)]
    hip_pts = [(float(pts_full[i, 0]), float(pts_full[i, 1])) for i in _HIP_INDICES if vis(i)]
    knee_pts = [(float(pts_full[i, 0]), float(pts_full[i, 1])) for i in _KNEE_INDICES if vis(i)]
    torso_kps = len(sh_pts) + len(hip_pts)

    touches_border = (px <= 4 or py <= 4 or (px + pw) >= frame_w - 4 or (py + ph) >= frame_h - 4)

    if torso_kps < 2:
        vp = "cropped" if touches_border else "occluded"
        return PoseObservation(viewpoint=vp, uncertainty=0.85, torso_frame=None, anatomical_box=None, visible_torso_kps=torso_kps)

    # Determine torso reference points
    sh_mid = (float(np.mean([p[0] for p in sh_pts])), float(np.mean([p[1] for p in sh_pts]))) if sh_pts else None
    hip_mid = (float(np.mean([p[0] for p in hip_pts])), float(np.mean([p[1] for p in hip_pts]))) if hip_pts else None

    if sh_mid is not None and hip_mid is not None:
        torso_h = max(24.0, float(np.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1])))
        sh_span = float(np.hypot(sh_pts[0][0] - sh_pts[1][0], sh_pts[0][1] - sh_pts[1][1])) if len(sh_pts) == 2 else 0.0
        hip_span = float(np.hypot(hip_pts[0][0] - hip_pts[1][0], hip_pts[0][1] - hip_pts[1][1])) if len(hip_pts) == 2 else 0.0
        body_span = max(sh_span, hip_span)
        span_ratio = body_span / max(1.0, torso_h)

        if len(sh_pts) < 2 or len(hip_pts) < 2 or span_ratio < 0.34:
            vp = "lateral"
            unc = 0.45
        elif face_vis == 0:
            vp = "rear"
            unc = 0.42
        else:
            vp = "frontal"
            unc = 0.12
        cx = 0.5 * (sh_mid[0] + hip_mid[0])
        cy = 0.5 * (sh_mid[1] + hip_mid[1])
        # Lateral/side profiles have narrow projected shoulder span; ensure anatomical depth width >= 0.48*torso_h
        eff_w = max(body_span, torso_h * (0.56 if vp == "lateral" else 0.45), pw * 0.36)
        eff_h = torso_h
    else:
        # Only shoulders OR only hips visible -> cropped / partially occluded body view
        vp = "cropped" if touches_border else "occluded"
        unc = 0.65
        ref_pts = sh_pts if sh_pts else hip_pts
        cx = float(np.mean([p[0] for p in ref_pts]))
        cy = float(np.mean([p[1] for p in ref_pts])) + (ph * 0.22 if sh_pts else -ph * 0.18)
        eff_w = max(pw * 0.55, 40.0)
        eff_h = max(ph * 0.48, 40.0)

    # Compute conservative anatomical region from skeletal points + viewpoint-conditioned uncertainty margin
    all_pts = list(sh_pts) + list(hip_pts) + (list(knee_pts) if category == "nudity_explicit" and vp != "frontal" else [])
    xs = [p[0] for p in all_pts] + [cx - eff_w * 0.5, cx + eff_w * 0.5]
    ys = [p[1] for p in all_pts] + [cy - eff_h * 0.5, cy + eff_h * 0.5]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    # Viewpoint-conditioned conservative expansion (larger for lateral/rear/cropped/occluded, tight for frontal)
    pad_scale = 0.18 + unc * 0.42  # frontal ~0.23, lateral/rear ~0.37, cropped/occluded ~0.45+
    pad_x = max(14.0, (x2 - x1) * pad_scale)
    pad_y_top = max(10.0, (y2 - y1) * (pad_scale * 0.65))
    pad_y_bot = max(14.0, (y2 - y1) * (pad_scale * 0.95))

    bx1 = max(0, int(round(x1 - pad_x)))
    by1 = max(0, int(round(y1 - pad_y_top)))
    bx2 = min(frame_w, int(round(x2 + pad_x)))
    by2 = min(frame_h, int(round(y2 + pad_y_bot)))
    anat_box = (bx1, by1, max(4, bx2 - bx1), max(4, by2 - by1)) if bx2 > bx1 + 4 and by2 > by1 + 4 else None

    return PoseObservation(
        viewpoint=vp,
        uncertainty=round(unc, 3),
        torso_frame=(cx, cy, eff_w, eff_h),
        anatomical_box=anat_box,
        visible_torso_kps=torso_kps,
    )


def project_body_relative_box(
    rel_body_coords: tuple[float, float, float, float],
    torso_frame: tuple[float, float, float, float],
    uncertainty: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """
    Project saved body-relative anatomical coordinates `(du, dv, rw, rh)` onto a person's
    live skeletal torso frame `(cx, cy, span_w, span_h)` with uncertainty-driven expansion.
    Preserves tight region localization during body rotation and side/rear turns!
    """
    du, dv, rw, rh = rel_body_coords
    cx, cy, sw, sh = torso_frame
    # Conservative expansion grows linearly with viewpoint/localization uncertainty
    scale = 1.0 + max(0.0, min(0.55, uncertainty * 0.85))
    bw = max(28.0, rw * sw * scale)
    bh = max(28.0, rh * sh * scale)
    tx = cx + du * sw
    ty = cy + dv * sh
    x1 = max(0, int(round(tx - bw * 0.5)))
    y1 = max(0, int(round(ty - bh * 0.5)))
    x2 = min(frame_w, int(round(tx + bw * 0.5)))
    y2 = min(frame_h, int(round(ty + bh * 0.5)))
    return (x1, y1, max(4, x2 - x1), max(4, y2 - y1))


class PoseAnatomicalFallback:
    """
    Selective GPU-accelerated COCO 17-keypoint pose estimator (KeypointRCNN ResNet50-FPN)
    providing viewpoint classification (frontal / lateral / rear / cropped / occluded),
    body-relative torso coordinates, and rotation-aware anatomical propagation.
    """

    def __init__(self, device_preference: str = "auto", min_person_conf: float = 0.50) -> None:
        self.device_preference = device_preference
        self.min_person_conf = min_person_conf
        self._model: Any = None
        self._device = "lazy"

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import torchvision.models.detection as d
            return hasattr(d, "keypointrcnn_resnet50_fpn")
        except ImportError:
            return False

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import torchvision.models.detection as det_models

        use_cuda = (self.device_preference in ("auto", "cuda")) and torch.cuda.is_available()
        dev = "cuda" if use_cuda else "cpu"
        weights = det_models.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        model = det_models.keypointrcnn_resnet50_fpn(weights=weights)
        model.eval().to(dev)
        self._model = model
        self._device = f"{dev} ({'fp16-amp' if use_cuda else 'fp32'})"

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            self._device = "lazy"
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def observe_person_pose(
        self,
        frame_bgr: np.ndarray,
        person_box: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        category: str = "nudity_explicit",
    ) -> PoseObservation:
        """
        Crop around `person_box` (fast ROI inference), run keypoint detection, and return
        a PoseObservation with viewpoint class, uncertainty, torso frame, and anatomical box.
        """
        self.ensure_loaded()
        import torch

        h_img, w_img = frame_bgr.shape[:2]
        sx = w_img / float(max(1, frame_w))
        sy = h_img / float(max(1, frame_h))
        px, py, pw, ph = person_box

        cx1 = max(0, int(round((px - pw * 0.18) * sx)))
        cy1 = max(0, int(round((py - ph * 0.18) * sy)))
        cx2 = min(w_img, int(round((px + pw * 1.18) * sx)))
        cy2 = min(h_img, int(round((py + ph * 1.18) * sy)))
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size < 64 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return PoseObservation(viewpoint="occluded", uncertainty=0.9, torso_frame=None, anatomical_box=None)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        dev = next(self._model.parameters()).device
        with torch.no_grad():
            if dev.type == "cuda":
                with torch.amp.autocast("cuda"):
                    out = self._model([tensor.to(dev, non_blocking=True)])[0]
            else:
                out = self._model([tensor.to(dev)])[0]

        scores = out["scores"].detach().cpu().numpy()
        kps = out["keypoints"].detach().cpu().numpy()
        kp_scores = out.get("keypoints_scores")
        kp_scores_np = kp_scores.detach().cpu().numpy() if kp_scores is not None else None

        if len(scores) == 0 or float(scores[0]) < self.min_person_conf:
            touches_border = (px <= 4 or py <= 4 or (px + pw) >= frame_w - 4 or (py + ph) >= frame_h - 4)
            return PoseObservation(
                viewpoint="cropped" if touches_border else "occluded",
                uncertainty=0.85,
                torso_frame=None,
                anatomical_box=None,
            )

        pts = kps[0].copy()
        pts[:, 0] = (pts[:, 0] + cx1) / max(1e-6, sx)
        pts[:, 1] = (pts[:, 1] + cy1) / max(1e-6, sy)
        p_sc = kp_scores_np[0] if kp_scores_np is not None else np.ones(17, dtype=np.float32) * 2.0

        return _classify_viewpoint_and_torso(
            pts_full=pts,
            kp_scores=p_sc,
            person_box=person_box,
            frame_w=frame_w,
            frame_h=frame_h,
            category=category,
        )

    def estimate_anatomical_region_for_person(
        self,
        frame_bgr: np.ndarray,
        person_box: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        category: str = "nudity_explicit",
    ) -> tuple[int, int, int, int] | None:
        return self.observe_person_pose(frame_bgr, person_box, frame_w, frame_h, category).anatomical_box
