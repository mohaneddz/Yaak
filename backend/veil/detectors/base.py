from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import numpy as np

from veil.models import DetectorInfo


@dataclass
class RawFrameDetection:
    timestamp_s: float
    frame_index: int
    category: str
    raw_label: str
    confidence: float
    box: tuple[int, int, int, int] | None = None  # (x, y, w, h) in original frame pixels
    metadata: dict[str, Any] = field(default_factory=dict)


class VisualDetector(ABC):
    @abstractmethod
    def info(self) -> DetectorInfo:
        raise NotImplementedError

    @abstractmethod
    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        frame_index: int,
        min_confidence: float = 0.35,
    ) -> list[RawFrameDetection]:
        raise NotImplementedError
