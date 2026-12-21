from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import cv2
import numpy as np
from PIL import Image

from veil.detectors.base import RawFrameDetection, VisualDetector
from veil.models import CapabilityStatus, DetectorInfo

# Distinct semantic category prompts + rich contrastive negative anchors
SEMANTIC_PROMPT_GROUPS: dict[str, list[str]] = {
    "kissing": [
        "a photo of a couple kissing passionately on the lips",
        "two people sharing a romantic mouth-to-mouth kiss",
        "a close-up romantic kiss scene in a movie",
    ],
    "sexual_activity": [
        "an explicit sexual scene between adults in bed",
        "two people engaging in sexual intimacy under sheets",
        "a passionate bedroom sex scene in a film",
    ],
    "suggestive_scene": [
        "a sensual romantic embrace between a couple in dim lighting",
        "two adults cuddling intimately in bed in revealing sleepwear",
        "a seductive romantic scene between two people",
    ],
    "revealing_clothing": [
        "a woman wearing a revealing two-piece bikini swimsuit",
        "swimwear fashion runway model in a bikini",
        "a person wearing revealing lingerie or very skimpy clothing",
    ],
    "nudity_partial": [
        "a shirtless person with an exposed bare chest and torso",
        "a bare-chested person without a shirt indoors",
    ],
    # Contrastive negative anchors to suppress real-world confusables
    "neg_ordinary": [
        "ordinary fully clothed people having a normal conversation",
        "a person talking to the camera in an office or studio",
        "people walking on a city street wearing everyday clothes",
    ],
    "neg_medical": [
        "a medical training video showing CPR or first aid bandaging",
        "a doctor or nurse demonstrating a clinical procedure",
    ],
    "neg_exercise_sports": [
        "athletes exercising, running, boxing, or swimming in a sports workout",
        "people playing soccer, basketball, or gym calisthenics",
    ],
    "neg_nonsexual_contact": [
        "two friends shaking hands or giving a brief casual hug",
        "a wedding formal dance in full tuxedo and gown",
    ],
    "neg_scenery": [
        "a scenic nature landscape of mountains, forest, beach, or sky",
        "cooking food or pasta in a kitchen",
        "a dark city street at night with neon lights",
    ],
}

NEGATIVE_SEMANTIC_GROUPS = {
    "neg_ordinary",
    "neg_medical",
    "neg_exercise_sports",
    "neg_nonsexual_contact",
    "neg_scenery",
}

POSITIVE_SEMANTIC_GROUPS = [g for g in SEMANTIC_PROMPT_GROUPS if g not in NEGATIVE_SEMANTIC_GROUPS]


@dataclass
class FrameSemanticScore:
    timestamp_s: float
    frame_index: int
    margins: dict[str, float]      # category -> (pos_sim - best_neg_sim)
    probs: dict[str, float]        # category -> softmax prob
    top_negative: str


def apply_temporal_hysteresis(
    frame_scores: list[FrameSemanticScore],
    scene_boundaries: list[float] | None = None,
    enter_margin: float = 0.036,
    stay_margin: float = 0.018,
    min_enter_prob: float = 0.32,
    smooth_radius: int = 1,
) -> list[RawFrameDetection]:
    """
    Hierarchical temporal aggregation (Frames -> Shot-respecting smoothed clips):
    1. Smooths per-category margin signals inside each shot (never smoothing across cuts).
    2. Applies dual-threshold temporal hysteresis (enter_margin > stay_margin) so continuous
       intimate/kissing scenes stay solid through brief camera angle shifts or motion blur,
       without firing on isolated noisy frames.
    """
    if not frame_scores:
        return []

    ordered = sorted(frame_scores, key=lambda x: x.timestamp_s)
    cuts = sorted(scene_boundaries or [])

    # Partition frames into shots strictly bounded by shot cuts
    shots: list[list[FrameSemanticScore]] = []
    cur_shot: list[FrameSemanticScore] = []
    cut_idx = 0
    for fs in ordered:
        while cut_idx < len(cuts) and cuts[cut_idx] <= fs.timestamp_s:
            if cur_shot:
                shots.append(cur_shot)
                cur_shot = []
            cut_idx += 1
        cur_shot.append(fs)
    if cur_shot:
        shots.append(cur_shot)

    detections: list[RawFrameDetection] = []
    for shot_id, shot in enumerate(shots):
        n = len(shot)
        for cat in POSITIVE_SEMANTIC_GROUPS:
            raw_m = np.array([s.margins.get(cat, -1.0) for s in shot], dtype=np.float32)
            raw_p = np.array([s.probs.get(cat, 0.0) for s in shot], dtype=np.float32)

            # Shot-internal temporal smoothing (triangular kernel [0.25, 0.5, 0.25] for radius=1)
            if smooth_radius > 0 and n >= 3:
                kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
                sm_m = np.convolve(np.pad(raw_m, 1, mode="edge"), kernel, mode="valid")
                sm_p = np.convolve(np.pad(raw_p, 1, mode="edge"), kernel, mode="valid")
            else:
                sm_m = raw_m
                sm_p = raw_p

            # Dual-threshold hysteresis forward + backward propagation within shot
            active = np.zeros(n, dtype=bool)
            # Forward pass
            in_state = False
            for i in range(n):
                if not in_state:
                    if sm_m[i] >= enter_margin and sm_p[i] >= min_enter_prob:
                        in_state = True
                        active[i] = True
                else:
                    if sm_m[i] >= stay_margin:
                        active[i] = True
                    else:
                        in_state = False
            # Backward pass (captures onset ramp frames immediately preceding peak)
            in_state = False
            for i in range(n - 1, -1, -1):
                if active[i]:
                    in_state = True
                elif in_state and sm_m[i] >= stay_margin:
                    active[i] = True
                else:
                    in_state = False

            for i in range(n):
                if not active[i]:
                    continue
                fs = shot[i]
                # Extra context guard: suppress medical / sports false positives on nudity_partial
                if cat == "nudity_partial" and fs.top_negative in ("neg_medical", "neg_exercise_sports") and sm_m[i] < enter_margin + 0.025:
                    continue
                conf = float(min(0.99, max(0.35, sm_p[i])))
                detections.append(
                    RawFrameDetection(
                        timestamp_s=fs.timestamp_s,
                        frame_index=fs.frame_index,
                        category=cat,
                        raw_label=f"SEMANTIC_{cat.upper()}",
                        confidence=round(conf, 4),
                        box=None,
                        metadata={
                            "shot_id": shot_id,
                            "smoothed_margin": round(float(sm_m[i]), 4),
                            "raw_margin": round(float(raw_m[i]), 4),
                            "top_negative_context": fs.top_negative,
                            "temporal_hysteresis": True,
                        },
                    )
                )
    return detections


class SemanticTemporalAdapter(VisualDetector):
    """
    Lightweight multimodal semantic classifier supporting Apple MobileCLIP2-S0 / S2
    (dfndr2b) and OpenCLIP ViT-B/32 with shot-aware temporal hysteresis across
    kissing, sexual_activity, suggestive_scene, revealing_clothing, and nudity_partial.
    """

    DETECTOR_ID = "semantic_temporal_mobileclip2"

    def __init__(
        self,
        model_name: str = "MobileCLIP2-S0",
        pretrained: str = "dfndr2b",
        enter_margin: float = 0.036,
        stay_margin: float = 0.018,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.enter_margin = enter_margin
        self.stay_margin = stay_margin
        self._model = None
        self._preprocess = None
        self._device = "lazy (unloaded)"
        self._group_names: list[str] = []
        self._group_embeddings = None

    @property
    def model_version(self) -> str:
        return f"{self.model_name.lower()}-{self.pretrained}-v1.0"

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import open_clip  # noqa: F401
            return True
        except ImportError:
            return False

    def info(self) -> DetectorInfo:
        avail = self.is_available()
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name=f"Semantic Scene Classifier ({self.model_name})",
            modality="visual",
            model_version=self.model_version,
            license="Apple Sample Code / MIT (open_clip + MobileCLIP2)",
            status=CapabilityStatus.IMPLEMENTED if avail else CapabilityStatus.PLANNED,
            supported_categories=list(POSITIVE_SEMANTIC_GROUPS),
            raw_classes=list(SEMANTIC_PROMPT_GROUPS.keys()),
            providers=[self._device if avail else "unavailable"],
            notes=(
                "Shot-aware temporal semantic classifier distinguishing kissing, sexual activity, "
                "suggestive scenes, and revealing clothing from medical, sports, and ordinary scenes."
            ),
        )

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import open_clip

        use_cuda = torch.cuda.is_available()
        dev = "cuda" if use_cuda else "cpu"
        import os
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device=dev
            )
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device=dev
            )
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        model.eval()
        if use_cuda:
            model = model.half()
        tokenizer = open_clip.get_tokenizer(self.model_name)

        gnames = list(SEMANTIC_PROMPT_GROUPS.keys())
        embs = []
        with torch.no_grad():
            for g in gnames:
                toks = tokenizer(SEMANTIC_PROMPT_GROUPS[g]).to(dev)
                feats = model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                mean_f = feats.mean(dim=0, keepdim=True)
                mean_f = mean_f / mean_f.norm(dim=-1, keepdim=True)
                embs.append(mean_f)

        self._group_names = gnames
        self._group_embeddings = torch.cat(embs, dim=0)
        self._model = model
        self._preprocess = preprocess
        self._device = "cuda (fp16)" if use_cuda else "cpu (fp32)"

    def score_batch(
        self,
        frames_bgr: list[np.ndarray],
        timestamps_s: list[float],
        frame_indices: list[int],
    ) -> list[FrameSemanticScore]:
        if not frames_bgr:
            return []
        self.ensure_loaded()
        import torch

        assert self._model is not None and self._preprocess is not None and self._group_embeddings is not None
        dev = "cuda" if self._device.startswith("cuda") else "cpu"

        pil_imgs = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames_bgr]
        batch = torch.stack([self._preprocess(img) for img in pil_imgs]).to(dev)
        if dev == "cuda":
            batch = batch.half()

        with torch.no_grad():
            img_feats = self._model.encode_image(batch)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            sims = (img_feats @ self._group_embeddings.T).float()
            probs = torch.softmax(sims * 22.0, dim=-1).cpu().numpy()
            sims_np = sims.cpu().numpy()

        neg_indices = [i for i, n in enumerate(self._group_names) if n in NEGATIVE_SEMANTIC_GROUPS]
        pos_indices = [(i, n) for i, n in enumerate(self._group_names) if n not in NEGATIVE_SEMANTIC_GROUPS]

        out: list[FrameSemanticScore] = []
        for b_idx, (ts, fidx) in enumerate(zip(timestamps_s, frame_indices)):
            row_s = sims_np[b_idx]
            row_p = probs[b_idx]
            best_neg_i = max(neg_indices, key=lambda idx: float(row_s[idx]))
            best_neg_sim = float(row_s[best_neg_i])
            best_neg_name = self._group_names[best_neg_i]

            margins = {name: float(row_s[i] - best_neg_sim) for i, name in pos_indices}
            prob_map = {name: float(row_p[i]) for i, name in pos_indices}
            out.append(
                FrameSemanticScore(
                    timestamp_s=ts,
                    frame_index=fidx,
                    margins=margins,
                    probs=prob_map,
                    top_negative=best_neg_name,
                )
            )
        return out

    def detect_batch(
        self,
        frames_bgr: list[np.ndarray],
        timestamps_s: list[float],
        frame_indices: list[int],
        min_confidence: float = 0.32,
        target_w: int | None = None,
        target_h: int | None = None,
    ) -> list[RawFrameDetection]:
        scores = self.score_batch(frames_bgr, timestamps_s, frame_indices)
        return apply_temporal_hysteresis(
            scores,
            enter_margin=self.enter_margin,
            stay_margin=self.stay_margin,
            min_enter_prob=min_confidence,
        )

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        frame_index: int,
        min_confidence: float = 0.32,
    ) -> list[RawFrameDetection]:
        return self.detect_batch([frame_bgr], [timestamp_s], [frame_index], min_confidence=min_confidence)
