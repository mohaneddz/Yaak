from __future__ import annotations

from functools import lru_cache

from veil.detectors.base import VisualDetector
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.synthetic_adapter import SyntheticMarkerDetector
from veil.models import CapabilityStatus, DetectorInfo


@lru_cache(maxsize=1)
def get_nudenet_detector() -> NudeNetAdapter:
    return NudeNetAdapter()


@lru_cache(maxsize=1)
def get_synthetic_detector() -> SyntheticMarkerDetector:
    return SyntheticMarkerDetector()


@lru_cache(maxsize=1)
def get_subtitle_profanity_detector() -> SubtitleProfanityDetector:
    return SubtitleProfanityDetector()


def get_visual_detector(detector_id: str) -> VisualDetector:
    if detector_id == NudeNetAdapter.DETECTOR_ID:
        return get_nudenet_detector()
    if detector_id == SyntheticMarkerDetector.DETECTOR_ID:
        return get_synthetic_detector()
    raise KeyError(f"Unknown visual detector: {detector_id}")


def list_all_detectors() -> list[DetectorInfo]:
    """Return honest capability metadata for implemented, verification, and planned detectors."""
    detectors: list[DetectorInfo] = [
        get_nudenet_detector().info(),
        get_subtitle_profanity_detector().info(),
        get_synthetic_detector().info(),
        DetectorInfo(
            id="whisper_profanity",
            name="Faster-Whisper ASR Profanity (Planned/Optional)",
            modality="audio",
            model_version="planned",
            license="MIT (faster-whisper)",
            status=CapabilityStatus.PLANNED,
            supported_categories=["profanity"],
            notes="Speech-to-text word-timestamp profanity detection when subtitles are unavailable.",
        ),
        DetectorInfo(
            id="violence_detector",
            name="Graphic Violence Detector (Planned)",
            modality="visual",
            model_version="planned",
            license="TBD",
            status=CapabilityStatus.PLANNED,
            supported_categories=["graphic_violence"],
            notes="Not yet implemented or validated.",
        ),
        DetectorInfo(
            id="kissing_detector",
            name="Kissing / Sexual Context Detector (Planned)",
            modality="visual",
            model_version="planned",
            license="TBD",
            status=CapabilityStatus.PLANNED,
            supported_categories=["kissing", "sexual_content"],
            notes="Not yet implemented; requires temporal action/interaction model.",
        ),
    ]
    return detectors
