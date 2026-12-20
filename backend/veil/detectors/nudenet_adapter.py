from __future__ import annotations

import os
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import nudenet

from veil.detectors.base import RawFrameDetection, VisualDetector
from veil.models import CapabilityStatus, DetectorInfo

NUDENET_LABELS: list[str] = [
    "FEMALE_GENITALIA_COVERED",
    "FACE_FEMALE",
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED",
    "FEET_EXPOSED",
    "BELLY_COVERED",
    "FEET_COVERED",
    "ARMPITS_COVERED",
    "ARMPITS_EXPOSED",
    "FACE_MALE",
    "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "ANUS_COVERED",
    "FEMALE_BREAST_COVERED",
    "BUTTOCKS_COVERED",
]

NUDENET_CATEGORY_MAP: dict[str, str] = {
    "FEMALE_GENITALIA_EXPOSED": "nudity_explicit",
    "MALE_GENITALIA_EXPOSED": "nudity_explicit",
    "FEMALE_BREAST_EXPOSED": "nudity_explicit",
    "BUTTOCKS_EXPOSED": "nudity_explicit",
    "ANUS_EXPOSED": "nudity_explicit",
    "MALE_BREAST_EXPOSED": "nudity_partial",
    "FEMALE_BREAST_COVERED": "revealing_clothing",
    "FEMALE_GENITALIA_COVERED": "revealing_clothing",
    "BUTTOCKS_COVERED": "revealing_clothing",
    "ANUS_COVERED": "revealing_clothing",
    "BELLY_EXPOSED": "revealing_clothing",
}


def _select_onnx_providers(preferred: list[str] | None = None) -> list[str]:
    available = ort.get_available_providers()
    order = preferred or [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in order if p in available]
    return selected or ["CPUExecutionProvider"]


class NudeNetAdapter(VisualDetector):
    """
    Modular ONNX Runtime adapter for NudeNet 3.4.2 (320n.onnx, MIT license).
    Supports both single-frame and batched ONNX inference (`detect_batch`) with
    optional coordinate scaling from downscaled analysis frames back to original video resolution.
    """

    DETECTOR_ID = "nudenet_320n"
    MODEL_VERSION = "nudenet-320n-v3.4.2"

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
        input_size: int = 320,
        nms_iou: float = 0.45,
        include_non_sensitive: bool = False,
    ) -> None:
        default_onnx = Path(os.path.dirname(nudenet.__file__)) / "320n.onnx"
        self.model_path = Path(model_path) if model_path else default_onnx
        if not self.model_path.exists():
            raise FileNotFoundError(f"NudeNet ONNX weights not found at {self.model_path}")

        self.input_size = input_size
        self.nms_iou = nms_iou
        self.include_non_sensitive = include_non_sensitive
        requested_providers = _select_onnx_providers(providers)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=requested_providers,
        )
        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name

    def info(self) -> DetectorInfo:
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="NudeNet 320n (ONNX)",
            modality="visual",
            model_version=self.MODEL_VERSION,
            license="MIT (notAI-tech/nudenet 3.4.2)",
            status=CapabilityStatus.IMPLEMENTED,
            supported_categories=["nudity_explicit", "nudity_partial", "revealing_clothing"],
            raw_classes=NUDENET_LABELS,
            providers=self.active_providers,
            notes=(
                "Bundled 320x320 YOLOv8n-based ONNX detector with batched inference. "
                "nudity_explicit/nudity_partial are baseline-supported; "
                "revealing_clothing (covered/belly classes) is experimental."
            ),
        )

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int, int, int, int]:
        cur_h, cur_w = frame_bgr.shape[:2]
        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
            mat_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
        else:
            mat_bgr = frame_bgr

        max_side = max(cur_h, cur_w)
        x_pad = max_side - cur_w
        y_pad = max_side - cur_h
        mat_pad = cv2.copyMakeBorder(mat_bgr, 0, y_pad, 0, x_pad, cv2.BORDER_CONSTANT)

        blob = cv2.dnn.blobFromImage(
            mat_pad,
            1.0 / 255.0,
            (self.input_size, self.input_size),
            (0, 0, 0),
            swapRB=True,
            crop=False,
        )
        return blob, cur_w, cur_h, x_pad, y_pad

    def _postprocess_single(
        self,
        raw_out: np.ndarray,
        cur_w: int,
        cur_h: int,
        x_pad: int,
        y_pad: int,
        timestamp_s: float,
        frame_index: int,
        min_confidence: float,
        target_w: int | None = None,
        target_h: int | None = None,
    ) -> list[RawFrameDetection]:
        preds = np.transpose(raw_out)  # shape: (N, 4 + num_classes)
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        max_scores = class_scores[np.arange(len(preds)), class_ids]

        keep_mask = max_scores >= min_confidence
        if not np.any(keep_mask):
            return []

        filtered_preds = preds[keep_mask]
        filtered_ids = class_ids[keep_mask]
        filtered_scores = max_scores[keep_mask]

        scale_x = (cur_w + x_pad) / float(self.input_size)
        scale_y = (cur_h + y_pad) / float(self.input_size)
        out_sx = (target_w / float(cur_w)) if (target_w and target_w > 0) else 1.0
        out_sy = (target_h / float(cur_h)) if (target_h and target_h > 0) else 1.0
        max_w = float(target_w or cur_w)
        max_h = float(target_h or cur_h)

        boxes: list[list[int]] = []
        scores: list[float] = []
        ids: list[int] = []

        for row, cid, score in zip(filtered_preds, filtered_ids, filtered_scores):
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x = max(0.0, min((cx - bw / 2.0) * scale_x * out_sx, max_w))
            y = max(0.0, min((cy - bh / 2.0) * scale_y * out_sy, max_h))
            w = min(bw * scale_x * out_sx, max_w - x)
            h = min(bh * scale_y * out_sy, max_h - y)
            if w < 2 or h < 2:
                continue
            boxes.append([int(round(x)), int(round(y)), int(round(w)), int(round(h))])
            scores.append(float(score))
            ids.append(int(cid))

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, scores, float(min_confidence), self.nms_iou)
        if len(indices) == 0:
            return []

        results: list[RawFrameDetection] = []
        for idx in np.array(indices).flatten():
            raw_label = NUDENET_LABELS[ids[idx]]
            category = NUDENET_CATEGORY_MAP.get(raw_label)
            if category is None:
                if not self.include_non_sensitive:
                    continue
                category = f"other_{raw_label.lower()}"

            # Prevent low-confidence skin-tone/hand hallucinations on explicit nudity
            if category == "nudity_explicit" and scores[idx] < max(min_confidence, 0.48):
                continue

            x, y, w, h = boxes[idx]
            results.append(
                RawFrameDetection(
                    timestamp_s=timestamp_s,
                    frame_index=frame_index,
                    category=category,
                    raw_label=raw_label,
                    confidence=round(scores[idx], 4),
                    box=(x, y, w, h),
                    metadata={"provider": self.active_providers[0]},
                )
            )
        return results

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        frame_index: int,
        min_confidence: float = 0.35,
    ) -> list[RawFrameDetection]:
        blob, cur_w, cur_h, x_pad, y_pad = self._preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        return self._postprocess_single(
            outputs[0][0], cur_w, cur_h, x_pad, y_pad, timestamp_s, frame_index, min_confidence
        )

    def detect_batch(
        self,
        frames_bgr: list[np.ndarray],
        timestamps_s: list[float],
        frame_indices: list[int],
        min_confidence: float = 0.35,
        target_w: int | None = None,
        target_h: int | None = None,
    ) -> list[RawFrameDetection]:
        if not frames_bgr:
            return []
        blobs: list[np.ndarray] = []
        metas: list[tuple[int, int, int, int]] = []
        for fr in frames_bgr:
            blob, cur_w, cur_h, x_pad, y_pad = self._preprocess(fr)
            blobs.append(blob)
            metas.append((cur_w, cur_h, x_pad, y_pad))

        batch_input = np.vstack(blobs)
        outputs = self.session.run(None, {self.input_name: batch_input})[0]

        all_dets: list[RawFrameDetection] = []
        for i, (cur_w, cur_h, x_pad, y_pad) in enumerate(metas):
            all_dets.extend(
                self._postprocess_single(
                    outputs[i],
                    cur_w,
                    cur_h,
                    x_pad,
                    y_pad,
                    timestamps_s[i],
                    frame_indices[i],
                    min_confidence,
                    target_w=target_w,
                    target_h=target_h,
                )
            )
        return all_dets
