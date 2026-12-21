from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
try:
    import torch
except ImportError:  # Core-only install without optional PyTorch
    torch = None  # type: ignore[assignment]

from veil.detectors.clap_ipa_kws import load_audio_16k_mono
from veil.models import CapabilityStatus, DetectorInfo, EventRecord, ReviewStatus

# AudioSet 527-class mapping separating non-verbal vocalizations from confusable contexts
TARGET_VOCAL_LABELS = {
    "Groan",
    "Grunt",
    "Pant",
    "Gasp",
    "Wail, moan",
    "Breathing",
    "Wheeze",
    "Snort",
}

CONFUSABLE_AUDIO_LABELS = {
    "Singing",
    "Music",
    "Choir",
    "Crying, sobbing",
    "Laughter",
    "Giggle",
    "Chuckle, chortle",
    "Cough",
    "Throat clearing",
    "Sneeze",
    "Applause",
    "Cheering",
    "Crowd",
    "Screaming",
    "Speech",
    "Narration, monologue",
}


@dataclass
class AudioWindowScore:
    start_s: float
    end_s: float
    target_prob: float
    target_label: str
    confusable_prob: float
    confusable_label: str
    net_score: float
    rms: float


class NonVerbalAudioAdapter:
    """
    Lightweight pretrained acoustic classifier for non-verbal vocalizations
    (inappropriate_audio), built on AudioSet-527 Audio Spectrogram Transformer
    (`MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3-Clause) with overlapping short
    windows, contrastive confusable suppression (singing, crying, exercise breathing,
    laughter, coughing, speech), and optional audio-visual context fusion.
    """

    DETECTOR_ID = "nonverbal_audio_ast"
    MODEL_REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
    MODEL_VERSION = "ast-audioset-527-v1.0"

    def __init__(
        self,
        device_preference: str = "auto",
        window_s: float = 2.0,
        stride_s: float = 0.5,
        batch_size: int = 8,
        score_threshold: float = 0.18,
        confusable_weight: float = 0.55,
        min_rms: float = 0.002,
    ) -> None:
        self.device_preference = device_preference
        self.window_s = window_s
        self.stride_s = stride_s
        self.batch_size = batch_size
        self.score_threshold = score_threshold
        self.confusable_weight = confusable_weight
        self.min_rms = min_rms
        self._model: Any = None
        self._extractor: Any = None
        self._device: str = "lazy (unloaded)"
        self._target_ids: list[tuple[int, str]] = []
        self._confusable_ids: list[tuple[int, str]] = []

    @staticmethod
    def is_available() -> bool:
        try:
            import transformers  # noqa: F401
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def info(self) -> DetectorInfo:
        avail = self.is_available()
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Non-Verbal Audio Classifier (AudioSet AST)",
            modality="audio",
            model_version=self.MODEL_VERSION,
            license="BSD-3-Clause (MIT AST / AudioSet)",
            status=CapabilityStatus.IMPLEMENTED if avail else CapabilityStatus.PLANNED,
            supported_categories=["inappropriate_audio"],
            raw_classes=sorted(TARGET_VOCAL_LABELS),
            providers=[self._device if avail else "unavailable"],
            notes=(
                "Overlapping-window non-verbal vocalization detector distinguishing panting, "
                "groaning, and gasping from singing, crying, laughter, speech, and sports noise, "
                "with optional audio-visual context disambiguation."
            ),
        )

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        use_cuda = (
            self.device_preference in ("auto", "cuda") and torch.cuda.is_available()
        )
        dev = "cuda" if use_cuda else "cpu"
        try:
            self._extractor = ASTFeatureExtractor.from_pretrained(self.MODEL_REPO, local_files_only=True)
            self._model = ASTForAudioClassification.from_pretrained(self.MODEL_REPO, local_files_only=True)
        except Exception:
            self._extractor = ASTFeatureExtractor.from_pretrained(self.MODEL_REPO)
            self._model = ASTForAudioClassification.from_pretrained(self.MODEL_REPO)
        self._model.eval().to(dev)
        if use_cuda:
            self._model = self._model.half()
        self._device = f"{dev} ({'fp16' if use_cuda else 'fp32'})"

        id2label = self._model.config.id2label
        self._target_ids = [(int(i), lbl) for i, lbl in id2label.items() if lbl in TARGET_VOCAL_LABELS]
        self._confusable_ids = [(int(i), lbl) for i, lbl in id2label.items() if lbl in CONFUSABLE_AUDIO_LABELS]

    def score_audio_array(
        self,
        audio_16k: np.ndarray,
        cancel_event: Any = None,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[AudioWindowScore]:
        if audio_16k.size < 4000:
            return []
        self.ensure_loaded()
        assert self._model is not None and self._extractor is not None

        sr = 16000
        win_n = int(self.window_s * sr)
        stride_n = max(1600, int(self.stride_s * sr))
        dev = next(self._model.parameters()).device
        is_fp16 = next(self._model.parameters()).dtype == torch.float16

        windows: list[tuple[float, float, np.ndarray, float]] = []
        pos = 0
        total_s = len(audio_16k) / float(sr)
        while pos < len(audio_16k):
            seg = audio_16k[pos : pos + win_n]
            if seg.size < 4000:
                break
            rms = float(np.sqrt(np.mean(seg ** 2)))
            t0 = pos / float(sr)
            t1 = min(total_s, (pos + len(seg)) / float(sr))
            if rms >= self.min_rms:
                if len(seg) < win_n:
                    seg = np.pad(seg, (0, win_n - len(seg)))
                windows.append((t0, t1, seg, rms))
            if pos + win_n >= len(audio_16k):
                break
            pos += stride_n

        scores: list[AudioWindowScore] = []
        for b0 in range(0, len(windows), self.batch_size):
            if cancel_event is not None and cancel_event.is_set():
                break
            batch = windows[b0 : b0 + self.batch_size]
            inputs = self._extractor(
                [w[2] for w in batch],
                sampling_rate=sr,
                return_tensors="pt",
            )["input_values"].to(dev)
            if is_fp16:
                inputs = inputs.half()

            with torch.no_grad():
                logits = self._model(input_values=inputs).logits.float()
                probs = torch.sigmoid(logits).cpu().numpy()

            for i, (t0, t1, _seg, rms) in enumerate(batch):
                p = probs[i]
                best_t_idx, best_t_lbl = max(self._target_ids, key=lambda pair: float(p[pair[0]]))
                best_c_idx, best_c_lbl = max(self._confusable_ids, key=lambda pair: float(p[pair[0]]))
                tp = float(p[best_t_idx])
                cp = float(p[best_c_idx])
                net = tp - self.confusable_weight * cp
                scores.append(
                    AudioWindowScore(
                        start_s=round(t0, 3),
                        end_s=round(t1, 3),
                        target_prob=round(tp, 4),
                        target_label=best_t_lbl,
                        confusable_prob=round(cp, 4),
                        confusable_label=best_c_lbl,
                        net_score=round(net, 4),
                        rms=round(rms, 4),
                    )
                )

            if progress_cb is not None:
                progress_cb(min(1.0, (b0 + len(batch)) / max(1, len(windows))))
        return scores

    def detect_media(
        self,
        media_path: str,
        media_id: str,
        run_id: str,
        visual_events: list[EventRecord] | None = None,
        cancel_event: Any = None,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[EventRecord]:
        audio = load_audio_16k_mono(media_path)
        win_scores = self.score_audio_array(audio, cancel_event=cancel_event, progress_cb=progress_cb)
        return self.aggregate_events(win_scores, media_id=media_id, run_id=run_id, visual_events=visual_events)

    def aggregate_events(
        self,
        win_scores: list[AudioWindowScore],
        media_id: str,
        run_id: str,
        visual_events: list[EventRecord] | None = None,
    ) -> list[EventRecord]:
        """
        Apply audio-visual context fusion (boosting when overlapping visual intimate/nudity
        evidence exists, while preserving audio-only detections above threshold) and merge
        adjacent windows with temporal hysteresis.
        """
        vis_sensitive = [
            e for e in (visual_events or [])
            if e.category in ("nudity_explicit", "sexual_activity", "suggestive_scene", "kissing")
        ]

        active: list[tuple[AudioWindowScore, float, bool]] = []
        for ws in win_scores:
            has_vis_support = any(ws.start_s <= v.end_s + 1.0 and ws.end_s >= v.start_s - 1.0 for v in vis_sensitive)
            fused_score = ws.net_score + (0.12 if has_vis_support else 0.0)
            if fused_score >= self.score_threshold and ws.target_prob >= 0.20:
                active.append((ws, fused_score, has_vis_support))

        if not active:
            return []

        # Merge contiguous / overlapping active windows
        merged: list[list[tuple[AudioWindowScore, float, bool]]] = [[active[0]]]
        for item in active[1:]:
            if item[0].start_s <= merged[-1][-1][0].end_s + 0.6:
                merged[-1].append(item)
            else:
                merged.append([item])

        events: list[EventRecord] = []
        for grp in merged:
            s_t = grp[0][0].start_s
            e_t = grp[-1][0].end_s
            peak = max(grp, key=lambda x: x[1])
            best_ws, best_fused, vis_sup = peak
            conf = round(min(0.98, max(0.45, best_ws.target_prob)), 4)
            uncertain = (not vis_sup) and best_ws.confusable_prob > 0.25
            events.append(
                EventRecord(
                    id=str(uuid.uuid4()),
                    media_id=media_id,
                    run_id=run_id,
                    category="inappropriate_audio",
                    raw_label=f"AUDIO_{best_ws.target_label.upper()}",
                    start_s=round(s_t, 3),
                    end_s=round(e_t, 3),
                    confidence=conf,
                    source_model=self.DETECTOR_ID,
                    tracked_regions=[],
                    review_status=ReviewStatus.PENDING,
                    uncertain=uncertain,
                    uncertainty_reason=f"confusable_context({best_ws.confusable_label})" if uncertain else None,
                    metadata={
                        "target_label": best_ws.target_label,
                        "target_prob": best_ws.target_prob,
                        "confusable_label": best_ws.confusable_label,
                        "confusable_prob": best_ws.confusable_prob,
                        "fused_score": round(best_fused, 4),
                        "audio_visual_supported": vis_sup,
                        "provider": self._device,
                    },
                )
            )
        return events
