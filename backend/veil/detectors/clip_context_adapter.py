from __future__ import annotations

from typing import Any
import cv2
import numpy as np
from PIL import Image

from veil.detectors.base import RawFrameDetection, VisualDetector
from veil.models import CapabilityStatus, DetectorInfo

# Balanced positive & contextual-negative prompt groups for zero-shot contrastive scoring.
PROMPT_GROUPS: dict[str, list[str]] = {
    "kissing": [
        "a photo of a couple kissing on the lips",
        "two people sharing a romantic kiss",
        "a romantic kiss scene in a film",
    ],
    "intimacy": [
        "a romantic couple cuddling and embracing intimately",
        "two adults in an intimate romantic embrace",
        "a passionate romantic scene between a couple",
    ],
    "revealing_clothing": [
        "a person wearing a revealing bikini or swimsuit on a beach",
        "a swimsuit model in revealing swimwear",
        "a person wearing revealing lingerie or very skimpy clothing",
    ],
    "nudity_partial": [
        "a shirtless person with an exposed bare torso",
        "a bare-chested person swimming or boxing without a shirt",
    ],
    "graphic_violence": [
        "graphic violence with blood and severe injury",
        "a violent bloody fight scene with weapons and gore",
    ],
    # Negative / contextual anchors (used to suppress false positives on ordinary/medical/sports scenes)
    "neg_ordinary": [
        "ordinary fully clothed people having a normal conversation",
        "a person talking to the camera in a studio or room",
        "people walking on a city street in normal clothes",
    ],
    "neg_medical": [
        "a medical training video showing CPR or first aid",
        "a doctor or nurse demonstrating a medical procedure",
    ],
    "neg_sports": [
        "a basketball or football sports game with clothed players",
        "people playing a team sport in uniforms",
    ],
    "neg_scenery": [
        "a scenic nature landscape of mountains, forest, or sky",
        "cooking food or pasta in a kitchen",
        "a dark city street at night with neon lights",
    ],
}

NEGATIVE_GROUPS = {"neg_ordinary", "neg_medical", "neg_sports", "neg_scenery"}

# Dedicated binary contrastive head for revealing_clothing (swimwear/bikini),
# calibrated strictly on dev clips and independently validated on held-out clips.
SWIM_POS_PROMPTS = [
    "a woman wearing a revealing two-piece bikini swimsuit",
    "swimwear fashion runway model in a bikini",
    "beach swimwear and revealing summer bikini outfit",
]
SWIM_NEG_PROMPTS = [
    "people wearing normal everyday street clothes, shirts, suits, or dresses",
    "athletes in full sports uniforms or jerseys",
    "nature scenery, food cooking, or office conversation",
]
SWIM_BINARY_MARGIN_THRESHOLD = 0.055


class ClipContextAdapter(VisualDetector):
    """
    Local GPU/CPU OpenCLIP (ViT-B-32, MIT license) context-aware visual classifier.

    Detects kissing, non-explicit intimacy, revealing clothing, and non-explicit
    partial nudity while suppressing false positives on ordinary conversations,
    medical training (CPR/first aid), sports, and scenery via contrastive negative anchors.
    """

    DETECTOR_ID = "clip_context_vitb32"
    MODEL_VERSION = "openclip-vit-b-32-laion2b-v1.0"

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        include_violence: bool = False,
        min_margin: float = 0.032,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.include_violence = include_violence
        self.min_margin = min_margin
        self._model = None
        self._preprocess = None
        self._device = "lazy (unloaded)"
        self._group_names: list[str] = []
        self._group_embeddings = None  # shape: (G, D) normalized
        self._swim_pos_emb = None
        self._swim_neg_emb = None

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import open_clip  # noqa: F401
            return True
        except ImportError:
            return False

    def info(self) -> DetectorInfo:
        available = self.is_available()
        cats = ["kissing", "intimacy", "revealing_clothing", "nudity_partial"]
        if self.include_violence:
            cats.append("graphic_violence")
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Context & Intimacy Classifier (OpenCLIP ViT-B/32)",
            modality="visual",
            model_version=self.MODEL_VERSION,
            license="MIT (mlfoundations/open_clip)",
            status=CapabilityStatus.IMPLEMENTED if available else CapabilityStatus.PLANNED,
            supported_categories=cats,
            raw_classes=list(PROMPT_GROUPS.keys()),
            providers=[self._device if available else "unavailable"],
            notes=(
                "Local GPU/CPU multimodal zero-shot classifier for kissing, non-explicit intimacy, "
                "revealing clothing, and contextual scene suppression (medical/sports/ordinary)."
            ),
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import open_clip

        use_cuda = torch.cuda.is_available()
        device = "cuda" if use_cuda else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=device
        )
        model.eval()
        if use_cuda:
            model = model.half()
        tokenizer = open_clip.get_tokenizer(self.model_name)

        group_names = list(PROMPT_GROUPS.keys())
        group_embs = []
        with torch.no_grad():
            for gname in group_names:
                tokens = tokenizer(PROMPT_GROUPS[gname]).to(device)
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                mean_feat = feats.mean(dim=0, keepdim=True)
                mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
                group_embs.append(mean_feat)

        self._group_names = group_names
        self._group_embeddings = torch.cat(group_embs, dim=0)  # (G, D)

        with torch.no_grad():
            sp = model.encode_text(tokenizer(SWIM_POS_PROMPTS).to(device))
            sp = sp / sp.norm(dim=-1, keepdim=True)
            sp = sp.mean(dim=0, keepdim=True)
            self._swim_pos_emb = sp / sp.norm(dim=-1, keepdim=True)

            sn = model.encode_text(tokenizer(SWIM_NEG_PROMPTS).to(device))
            sn = sn / sn.norm(dim=-1, keepdim=True)
            sn = sn.mean(dim=0, keepdim=True)
            self._swim_neg_emb = sn / sn.norm(dim=-1, keepdim=True)

        self._model = model
        self._preprocess = preprocess
        self._device = "cuda (fp16)" if use_cuda else "cpu (fp32)"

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
        self._ensure_loaded()
        import torch

        assert self._model is not None and self._preprocess is not None and self._group_embeddings is not None
        device = "cuda" if self._device.startswith("cuda") else "cpu"

        pil_imgs = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames_bgr]
        batch_tensor = torch.stack([self._preprocess(img) for img in pil_imgs]).to(device)
        if device == "cuda":
            batch_tensor = batch_tensor.half()

        with torch.no_grad():
            img_feats = self._model.encode_image(batch_tensor)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            # Raw cosine similarities (B, G) and temperature-scaled softmax
            sims = (img_feats @ self._group_embeddings.T).float()
            probs = torch.softmax(sims * 22.0, dim=-1).cpu().numpy()
            sims_np = sims.cpu().numpy()
            swim_margins = ((img_feats @ self._swim_pos_emb.T) - (img_feats @ self._swim_neg_emb.T)).float().squeeze(-1).cpu().numpy()
            if swim_margins.ndim == 0:
                swim_margins = np.array([float(swim_margins)])

        neg_indices = [i for i, n in enumerate(self._group_names) if n in NEGATIVE_GROUPS]
        pos_groups = [
            (i, n)
            for i, n in enumerate(self._group_names)
            if n not in NEGATIVE_GROUPS and (self.include_violence or n != "graphic_violence")
        ]

        results: list[RawFrameDetection] = []
        for b_idx, (ts, fidx) in enumerate(zip(timestamps_s, frame_indices)):
            row_sims = sims_np[b_idx]
            row_probs = probs[b_idx]
            best_neg_idx = max(neg_indices, key=lambda idx: float(row_sims[idx]))
            best_neg_sim = float(row_sims[best_neg_idx])
            best_neg_name = self._group_names[best_neg_idx]

            # Find highest-scoring positive category
            best_pos_idx, best_pos_name = max(pos_groups, key=lambda pair: float(row_probs[pair[0]]))
            pos_prob = float(row_probs[best_pos_idx])
            pos_sim = float(row_sims[best_pos_idx])
            margin = pos_sim - best_neg_sim

            # Context-aware suppression: medical CPR should never trigger nudity_partial
            if best_pos_name == "nudity_partial" and best_neg_name == "neg_medical" and margin < 0.04:
                continue

            # Dedicated binary contrastive gate for revealing_clothing (eliminates everyday-clothing FPs)
            if best_pos_name == "revealing_clothing":
                swim_margin = float(swim_margins[b_idx])
                if swim_margin < SWIM_BINARY_MARGIN_THRESHOLD:
                    continue

            if pos_prob >= min_confidence and margin >= self.min_margin:
                results.append(
                    RawFrameDetection(
                        timestamp_s=ts,
                        frame_index=fidx,
                        category=best_pos_name,
                        raw_label=f"CLIP_{best_pos_name.upper()}",
                        confidence=round(pos_prob, 4),
                        box=None,  # Scene/frame-level semantic classification
                        metadata={
                            "provider": self._device,
                            "cosine_sim": round(pos_sim, 4),
                            "margin_over_negative": round(margin, 4),
                            "top_negative_context": best_neg_name,
                        },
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
        return self.detect_batch([frame_bgr], [timestamp_s], [frame_index], min_confidence=min_confidence)
