from __future__ import annotations

import cv2
import numpy as np

from veil.detectors.base import RawFrameDetection, VisualDetector
from veil.models import CapabilityStatus, DetectorInfo


class SyntheticMarkerDetector(VisualDetector):
    """
    Deterministic visual detector for lawful, non-explicit synthetic test fixtures.

    Detects high-saturation magenta (#FF00FF) marker rectangles injected into
    synthetic verification videos. Used strictly to validate tracking, temporal
    merging, visual masking, and export correctness without using explicit media.
    """

    DETECTOR_ID = "synthetic_marker"
    MODEL_VERSION = "synthetic-hsv-marker-v1.0"

    def __init__(self, min_area_px: int = 400) -> None:
        self.min_area_px = min_area_px

    def info(self) -> DetectorInfo:
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Synthetic Magenta Marker (Verification Only)",
            modality="visual",
            model_version=self.MODEL_VERSION,
            license="Internal / MIT",
            status=CapabilityStatus.VERIFICATION,
            supported_categories=["test_marker"],
            raw_classes=["SYNTHETIC_MAGENTA_MARKER"],
            providers=["CPU (OpenCV HSV)"],
            notes=(
                "For lawful synthetic pipeline testing only. "
                "Detects #FF00FF test blocks to verify tracking, blurring, and skipping."
            ),
        )

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        frame_index: int,
        min_confidence: float = 0.35,
    ) -> list[RawFrameDetection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Magenta in OpenCV HSV (H in 0..179): ~145..165, high S and V
        lower = np.array([140, 150, 150], dtype=np.uint8)
        upper = np.array([168, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[RawFrameDetection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            fill_ratio = float(area) / max(1.0, float(w * h))
            confidence = round(min(0.99, max(0.5, fill_ratio)), 4)
            if confidence < min_confidence:
                continue
            detections.append(
                RawFrameDetection(
                    timestamp_s=timestamp_s,
                    frame_index=frame_index,
                    category="test_marker",
                    raw_label="SYNTHETIC_MAGENTA_MARKER",
                    confidence=confidence,
                    box=(int(x), int(y), int(w), int(h)),
                    metadata={"synthetic": True, "area_px": int(area)},
                )
            )
        return detections
