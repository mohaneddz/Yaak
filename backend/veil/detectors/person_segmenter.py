from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np

from veil.detectors.base import RawFrameDetection
from veil.models import CapabilityStatus, DetectorInfo


@dataclass
class PersonInstance:
    person_id: int
    box: tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    mask_area_ratio: float | None = None


def _containment_ratio(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> float:
    """Fraction of `inner` box area contained inside `outer` box."""
    ix1, iy1, iw, ih = inner
    ox1, oy1, ow, oh = outer
    ix2, iy2 = ix1 + iw, iy1 + ih
    ox2, oy2 = ox1 + ow, oy1 + oh

    x1 = max(ix1, ox1)
    y1 = max(iy1, oy1)
    x2 = min(ix2, ox2)
    y2 = min(iy2, oy2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    inner_area = max(1, iw * ih)
    return inter / float(inner_area)


class PersonSegmenterAdapter:
    """
    BSD-3-Clause person detector / instance segmenter powered by torchvision
    (ssdlite320_mobilenet_v3_large for fast person boxes, or maskrcnn_resnet50_fpn_v2
    for high-accuracy person instance segmentation masks).

    Designed for Veil's fast-and-slow cascade: invoked ONLY on frames that contain
    anatomical sensitive detections so clean frames pay zero overhead, while
    unwanted subjects receive complete whole-person coverage without disturbing
    unrelated people or background scenery.
    """

    DETECTOR_ID = "person_segmenter"

    def __init__(
        self,
        backend: str = "maskrcnn",
        device_preference: str = "auto",
        min_person_conf: float = 0.45,
    ) -> None:
        self.backend = backend  # "ssdlite" | "maskrcnn"
        self.device_preference = device_preference
        self.min_person_conf = min_person_conf
        self._model: Any = None
        self._device: str = "lazy (unloaded)"

    @property
    def model_version(self) -> str:
        return f"torchvision-{self.backend}-coco-person-v1.0"

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
            return True
        except ImportError:
            return False

    def info(self) -> DetectorInfo:
        avail = self.is_available()
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name=f"Person Instance Segmenter ({self.backend})",
            modality="visual",
            model_version=self.model_version,
            license="BSD-3-Clause (PyTorch / torchvision)",
            status=CapabilityStatus.IMPLEMENTED if avail else CapabilityStatus.PLANNED,
            supported_categories=["nudity_explicit", "nudity_partial", "revealing_clothing"],
            raw_classes=["COCO_PERSON"],
            providers=[self._device if avail else "unavailable"],
            notes=(
                "Associates anatomical detections with full visible person instances for "
                "whole-person censorship while preserving unrelated people and scenery."
            ),
        )

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import torchvision.models.detection as det_models

        use_cuda = (
            (self.device_preference in ("auto", "cuda")) and torch.cuda.is_available()
        )
        dev = "cuda" if use_cuda else "cpu"

        if self.backend == "ssdlite":
            weights = det_models.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            model = det_models.ssdlite320_mobilenet_v3_large(weights=weights)
        else:
            weights = det_models.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            model = det_models.maskrcnn_resnet50_fpn_v2(weights=weights)

        model.eval().to(dev)
        self._model = model
        self._device = f"{dev} ({'fp16-amp' if use_cuda else 'fp32'})"

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            self._device = "lazy (unloaded)"
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _parse_single_output(
        self,
        out: dict[str, Any],
        w: int,
        h: int,
    ) -> list[PersonInstance]:
        boxes = out["boxes"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        masks = out.get("masks")
        masks_np = masks.detach().cpu().numpy() if masks is not None else None

        persons: list[PersonInstance] = []
        pid = 1
        for idx in range(len(labels)):
            if int(labels[idx]) != 1 or float(scores[idx]) < self.min_person_conf:
                continue
            x1, y1, x2, y2 = boxes[idx]
            x1i = max(0, int(round(x1)))
            y1i = max(0, int(round(y1)))
            x2i = min(w, int(round(x2)))
            y2i = min(h, int(round(y2)))
            bw = max(2, x2i - x1i)
            bh = max(2, y2i - y1i)

            mask_ratio = None
            if masks_np is not None:
                m = masks_np[idx, 0] >= 0.45
                ys, xs = np.where(m)
                if xs.size > 16:
                    x1i = max(0, min(x1i, int(xs.min())))
                    y1i = max(0, min(y1i, int(ys.min())))
                    x2i = min(w, max(x2i, int(xs.max()) + 1))
                    y2i = min(h, max(y2i, int(ys.max()) + 1))
                    bw = max(2, x2i - x1i)
                    bh = max(2, y2i - y1i)
                    mask_ratio = round(float(xs.size) / float(max(1, bw * bh)), 3)

            persons.append(
                PersonInstance(
                    person_id=pid,
                    box=(x1i, y1i, bw, bh),
                    confidence=round(float(scores[idx]), 4),
                    mask_area_ratio=mask_ratio,
                )
            )
            pid += 1
        return persons

    def detect_persons(self, frame_bgr: np.ndarray) -> list[PersonInstance]:
        return self.detect_persons_batch([frame_bgr], batch_size=1)[0]

    def detect_persons_batch(
        self,
        frames_bgr: list[np.ndarray],
        batch_size: int = 8,
    ) -> list[list[PersonInstance]]:
        if not frames_bgr:
            return []
        self.ensure_loaded()
        import torch

        dev = next(self._model.parameters()).device
        use_amp = dev.type == "cuda"
        all_results: list[list[PersonInstance]] = []

        for start in range(0, len(frames_bgr), max(1, batch_size)):
            chunk = frames_bgr[start : start + max(1, batch_size)]
            tensors = []
            dims = []
            for fr in chunk:
                h, w = fr.shape[:2]
                dims.append((w, h))
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                tensors.append((torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0).to(dev, non_blocking=use_amp))

            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        outs = self._model(tensors)
                else:
                    outs = self._model(tensors)

            for out, (w, h) in zip(outs, dims):
                all_results.append(self._parse_single_output(out, w, h))

        return all_results

    def elevate_detections_to_persons(
        self,
        frame_bgr: np.ndarray,
        anatomical_dets: list[RawFrameDetection],
        frame_width: int,
        frame_height: int,
        person_margin_pct: float = 0.06,
    ) -> list[RawFrameDetection]:
        """
        Associate anatomical sensitive detections with full person instances on the frame.
        - If an anatomical box lies inside a detected person (containment >= 0.45), attach
          the full person box in `metadata["person_box"]` and `metadata["person_id"]` so
          whole-person policies conceal the entire exposed subject without touching bystanders.
        - If no reliable person box contains the detection, mark `metadata["person_localized"] = False`
          so the policy engine applies conservative expanded-box or frame-level fallback.
        """
        if not anatomical_dets:
            return anatomical_dets

        persons = self.detect_persons(frame_bgr)
        sx = frame_width / float(max(1, frame_bgr.shape[1]))
        sy = frame_height / float(max(1, frame_bgr.shape[0]))

        scaled_persons: list[PersonInstance] = []
        for p in persons:
            px, py, pw, ph = p.box
            mx = int(round(pw * person_margin_pct))
            my = int(round(ph * person_margin_pct))
            x1 = max(0, int(round((px - mx) * sx)))
            y1 = max(0, int(round((py - my) * sy)))
            x2 = min(frame_width, int(round((px + pw + mx) * sx)))
            y2 = min(frame_height, int(round((py + ph + my) * sy)))
            scaled_persons.append(
                PersonInstance(
                    person_id=p.person_id,
                    box=(x1, y1, max(2, x2 - x1), max(2, y2 - y1)),
                    confidence=p.confidence,
                    mask_area_ratio=p.mask_area_ratio,
                )
            )

        for det in anatomical_dets:
            if det.box is None:
                continue
            best_p: PersonInstance | None = None
            best_score = 0.0
            for p in scaled_persons:
                cont = _containment_ratio(det.box, p.box)
                if cont >= 0.40:
                    # Prefer highest containment; break ties toward tighter enclosing person (avoid crowd box)
                    area_ratio = (det.box[2] * det.box[3]) / float(max(1, p.box[2] * p.box[3]))
                    score = cont + 0.15 * min(1.0, area_ratio * 4.0)
                    if score > best_score:
                        best_score = score
                        best_p = p

            if best_p is not None:
                det.metadata["person_localized"] = True
                det.metadata["localization_reliable"] = True
                det.metadata["person_id"] = best_p.person_id
                det.metadata["person_box"] = list(best_p.box)
                det.metadata["person_confidence"] = best_p.confidence
                det.metadata["person_mask_area_ratio"] = best_p.mask_area_ratio
                det.metadata["anatomical_box"] = list(det.box)
            else:
                det.metadata["person_localized"] = False
                ax, ay, aw, ah = det.box
                area_frac = (aw * ah) / float(max(1, frame_width * frame_height))
                # Close-up / unusual pose fallback: if anatomical evidence dominates frame, escalate conservatively
                if area_frac >= 0.28:
                    det.metadata["localization_reliable"] = False
                    det.metadata["closeup_fallback"] = True
                    det.metadata["person_box"] = [0, 0, frame_width, frame_height]
                else:
                    det.metadata["localization_reliable"] = False
                    ex = int(round(aw * 0.55))
                    ey = int(round(ah * 0.75))
                    fx1 = max(0, ax - ex)
                    fy1 = max(0, ay - ey)
                    fx2 = min(frame_width, ax + aw + ex)
                    fy2 = min(frame_height, ay + ah + ey)
                    det.metadata["person_box"] = [fx1, fy1, max(2, fx2 - fx1), max(2, fy2 - fy1)]
                det.metadata["anatomical_box"] = list(det.box)

        # Merge multiple sensitive detections belonging to the SAME person_id on this frame
        # so they share a unified, non-fragmented whole-person box
        by_pid: dict[int, list[RawFrameDetection]] = {}
        for det in anatomical_dets:
            pid = det.metadata.get("person_id")
            if pid is not None and det.metadata.get("person_box"):
                by_pid.setdefault(int(pid), []).append(det)
        for pid, grp in by_pid.items():
            if len(grp) > 1:
                x1 = min(d.metadata["person_box"][0] for d in grp)
                y1 = min(d.metadata["person_box"][1] for d in grp)
                x2 = max(d.metadata["person_box"][0] + d.metadata["person_box"][2] for d in grp)
                y2 = max(d.metadata["person_box"][1] + d.metadata["person_box"][3] for d in grp)
                unified = [x1, y1, max(2, x2 - x1), max(2, y2 - y1)]
                for d in grp:
                    d.metadata["person_box"] = unified

        return anatomical_dets
