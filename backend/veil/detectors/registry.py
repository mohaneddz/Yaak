from __future__ import annotations

from functools import lru_cache

from veil.detectors.base import VisualDetector
from veil.detectors.clap_ipa_kws import ClapIpaKwsAdapter
from veil.detectors.clip_context_adapter import ClipContextAdapter
from veil.detectors.nonverbal_audio import NonVerbalAudioAdapter
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.person_segmenter import PersonSegmenterAdapter
from veil.detectors.semantic_temporal import SemanticTemporalAdapter
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.synthetic_adapter import SyntheticMarkerDetector
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.models import CapabilityStatus, DetectorInfo


@lru_cache(maxsize=1)
def get_nudenet_detector() -> NudeNetAdapter:
    return NudeNetAdapter()


@lru_cache(maxsize=1)
def get_clip_context_detector() -> ClipContextAdapter:
    return ClipContextAdapter()


@lru_cache(maxsize=1)
def get_synthetic_detector() -> SyntheticMarkerDetector:
    return SyntheticMarkerDetector()


@lru_cache(maxsize=1)
def get_subtitle_profanity_detector() -> SubtitleProfanityDetector:
    return SubtitleProfanityDetector()


@lru_cache(maxsize=4)
def get_whisper_profanity_detector(model_size: str = "base") -> WhisperProfanityDetector:
    return WhisperProfanityDetector(model_size=model_size)


@lru_cache(maxsize=2)
def get_clap_ipa_kws_detector(variant: str = "tiny") -> ClapIpaKwsAdapter:
    return ClapIpaKwsAdapter(variant=variant)


@lru_cache(maxsize=2)
def get_semantic_temporal_detector(model_name: str = "MobileCLIP2-S0") -> SemanticTemporalAdapter:
    return SemanticTemporalAdapter(model_name=model_name)


@lru_cache(maxsize=2)
def get_person_segmenter(backend: str = "ssdlite") -> PersonSegmenterAdapter:
    return PersonSegmenterAdapter(backend=backend)


@lru_cache(maxsize=1)
def get_nonverbal_audio_detector() -> NonVerbalAudioAdapter:
    return NonVerbalAudioAdapter()


@lru_cache(maxsize=1)
def get_pose_fallback() -> "PoseAnatomicalFallback | None":
    from veil.detectors.pose_fallback import PoseAnatomicalFallback
    if not PoseAnatomicalFallback.is_available():
        return None
    return PoseAnatomicalFallback()


def release_heavy_vram(unload_models: bool = False) -> dict[str, object]:
    """
    Free unused CUDA allocator memory (and optionally unload heavy PyTorch models when idle)
    so Yaak sits at minimal RAM/VRAM during ordinary playback.
    """
    unloaded: list[str] = []
    if unload_models:
        try:
            pseg = get_person_segmenter("ssdlite")
            if getattr(pseg, "_model", None) is not None:
                pseg.unload()
                unloaded.append("ssdlite")
        except Exception:
            pass
        try:
            pose = get_pose_fallback()
            if pose is not None and getattr(pose, "_model", None) is not None:
                pose.unload()
                unloaded.append("keypointrcnn")
        except Exception:
            pass
        try:
            sem = get_semantic_temporal_detector()
            if getattr(sem, "_model", None) is not None:
                sem._model = None
                sem._group_embeddings = None
                sem._device = "lazy (unloaded)"
                unloaded.append("mobileclip2")
        except Exception:
            pass
        try:
            nv = get_nonverbal_audio_detector()
            if getattr(nv, "_model", None) is not None:
                nv._model = None
                nv._extractor = None
                nv._device = "lazy (unloaded)"
                unloaded.append("nonverbal_ast")
        except Exception:
            pass

    vram_after_mb = 0.0
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            vram_after_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass
    return {"unloaded": unloaded, "vram_allocated_mb": vram_after_mb}


def get_visual_detector(detector_id: str) -> VisualDetector:
    if detector_id == NudeNetAdapter.DETECTOR_ID:
        return get_nudenet_detector()
    if detector_id == ClipContextAdapter.DETECTOR_ID:
        return get_clip_context_detector()
    if detector_id == SemanticTemporalAdapter.DETECTOR_ID:
        return get_semantic_temporal_detector()
    if detector_id == SyntheticMarkerDetector.DETECTOR_ID:
        return get_synthetic_detector()
    raise KeyError(f"Unknown visual detector: {detector_id}")


def list_all_detectors() -> list[DetectorInfo]:
    """Return honest capability metadata for implemented, verification, and planned detectors."""
    detectors: list[DetectorInfo] = [
        get_nudenet_detector().info(),
        get_semantic_temporal_detector().info(),
        get_clip_context_detector().info(),
        get_subtitle_profanity_detector().info(),
        get_whisper_profanity_detector().info(),
        get_nonverbal_audio_detector().info(),
        get_clap_ipa_kws_detector().info(),
        get_synthetic_detector().info(),
        DetectorInfo(
            id="violence_detector",
            name="Graphic Violence Detector (Experimental / Unvalidated)",
            modality="visual",
            model_version="feasibility-only",
            license="TBD",
            status=CapabilityStatus.PLANNED,
            supported_categories=["graphic_violence"],
            notes="Evaluated for feasibility via CLIP zero-shot; not enabled by default until dedicated validated detector is proven reliable.",
        ),
    ]
    return detectors
