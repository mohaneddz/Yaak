from __future__ import annotations

from typing import Any
import cv2
import numpy as np

# COCO 17-keypoint indices:
# 5: left_shoulder, 6: right_shoulder, 11: left_hip, 12: right_hip, 13: left_knee, 14: right_knee
_TORSO_INDICES = (5, 6, 11, 12)
_LOWER_INDICES = (11, 12, 13, 14)


class PoseAnatomicalFallback:
    """
    Selective GPU-accelerated COCO 17-keypoint pose estimator (KeypointRCNN ResNet50-FPN)
    invoked ONLY on difficult dropout / side / rear viewpoint frames inside an already-confirmed
    sensitive person track.

    When NudeNet drops out during a side/rear turn or partial occlusion, torso & hip keypoints
    localize the chest/pelvis region accurately without globally inflating bounding boxes.
    """

    def __init__(self, device_preference: str = "auto", min_person_conf: float = 0.55) -> None:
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
        self._device = dev

    def estimate_anatomical_region_for_person(
        self,
        frame_bgr: np.ndarray,
        person_box: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        category: str = "nudity_explicit",
    ) -> tuple[int, int, int, int] | None:
        """
        Crop around `person_box` (fast ROI inference!), run keypoint detection, and return
        a conservative torso+pelvis box in full-frame coordinates. Returns None if keypoints
        are too weak/unreliable so caller can fall back cleanly.
        """
        self.ensure_loaded()
        import torch

        h_img, w_img = frame_bgr.shape[:2]
        sx = w_img / float(max(1, frame_w))
        sy = h_img / float(max(1, frame_h))
        px, py, pw, ph = person_box

        # Expand crop by 15% around person_box for clean keypoint context
        cx1 = max(0, int(round((px - pw * 0.15) * sx)))
        cy1 = max(0, int(round((py - ph * 0.15) * sy)))
        cx2 = min(w_img, int(round((px + pw * 1.15) * sx)))
        cy2 = min(h_img, int(round((py + ph * 1.15) * sy)))
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size < 64 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        dev = next(self._model.parameters()).device
        with torch.no_grad():
            out = self._model([tensor.to(dev)])[0]

        scores = out["scores"].detach().cpu().numpy()
        kps = out["keypoints"].detach().cpu().numpy()  # (N, 17, 3) -> x, y, visibility
        kp_scores = out.get("keypoints_scores")
        kp_scores_np = kp_scores.detach().cpu().numpy() if kp_scores is not None else None

        if len(scores) == 0 or float(scores[0]) < self.min_person_conf:
            return None

        # Use highest-scoring person in the crop
        pts = kps[0]
        p_sc = kp_scores_np[0] if kp_scores_np is not None else np.ones(17, dtype=np.float32) * 2.0

        # Select torso + hip (+ upper thigh for explicit) keypoints with decent confidence
        target_idxs = _TORSO_INDICES + ((13, 14) if category == "nudity_explicit" else ())
        valid_xy: list[tuple[float, float]] = []
        for idx in target_idxs:
            kx, ky, vis = float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2])
            if vis > 0.5 and float(p_sc[idx]) > -1.0:
                # Map back to full-frame coordinates
                fx = (kx + cx1) / max(1e-6, sx)
                fy = (ky + cy1) / max(1e-6, sy)
                valid_xy.append((fx, fy))

        if len(valid_xy) < 2:
            return None

        xs = [p[0] for p in valid_xy]
        ys = [p[1] for p in valid_xy]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        # Add anatomical width/height padding around skeletal joints (joints sit inside body silhouette)
        span_x = max(pw * 0.28, x2 - x1)
        span_y = max(ph * 0.25, y2 - y1)
        pad_x = max(16.0, span_x * 0.35)
        pad_y_top = max(12.0, span_y * 0.18)
        pad_y_bot = max(16.0, span_y * 0.28)

        bx1 = max(0, int(round(x1 - pad_x)))
        by1 = max(0, int(round(y1 - pad_y_top)))
        bx2 = min(frame_w, int(round(x2 + pad_x)))
        by2 = min(frame_h, int(round(y2 + pad_y_bot)))
        if bx2 <= bx1 + 4 or by2 <= by1 + 4:
            return None
        return (bx1, by1, bx2 - bx1, by2 - by1)
