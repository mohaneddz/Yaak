from __future__ import annotations

import hashlib
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _NN_BASE = nn.Module
except ImportError:  # Core-only install without optional PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _NN_BASE = object

from veil.detectors.profanity_lexicon import (
    CONFUSABLE_INNOCENT_IPA,
    KeywordEntry,
    build_keyword_entries,
)
from veil.models import CapabilityStatus, DetectorInfo, EventRecord, ReviewStatus


# ---------------------------------------------------------------------------
# CLAP-IPA Encoder Architectures (compatible with anyspeech/clap-ipa-*-* HF weights)
# ---------------------------------------------------------------------------

def _mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is not None:
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return (hidden_states * mask).sum(dim=1) / denom
    return hidden_states.mean(dim=1)


class ClapIpaPhoneEncoder(_NN_BASE):
    """Lightweight BERT-based IPA phoneme encoder matching anyspeech/clap-ipa-*-phone."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        from transformers import BertModel

        self.config = config
        self.bert = BertModel(config, add_pooling_layer=False)
        proj_size = getattr(config, "proj_size", getattr(config, "projection_size", 512))
        self.projector = nn.Linear(config.hidden_size, proj_size)
        t_prime = float(getattr(config, "t_prime", 2.7))
        b = float(getattr(config, "b", -10.0))
        self.t_prime = nn.Parameter(torch.tensor(t_prime, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(b, dtype=torch.float32))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.projector(out.last_hidden_state)
        return _mean_pool(seq, attention_mask)

    @classmethod
    def from_pretrained_hf(cls, repo_id: str, device: str = "cpu") -> "ClapIpaPhoneEncoder":
        from huggingface_hub import hf_hub_download
        from transformers import BertConfig

        cfg = BertConfig.from_pretrained(repo_id)
        model = cls(cfg)
        state = _load_hf_state_dict(repo_id)
        model.load_state_dict(state, strict=False)
        model.eval().to(device)
        return model


class ClapIpaSpeechEncoder(_NN_BASE):
    """Whisper-encoder-based acoustic feature extractor matching anyspeech/clap-ipa-*-speech."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        from transformers.models.whisper.modeling_whisper import WhisperEncoder

        self.config = config
        self.encoder = WhisperEncoder(config)
        proj_size = getattr(config, "proj_size", getattr(config, "projection_size", 512))
        self.projector = nn.Linear(config.d_model, proj_size)

    def forward_frames(self, input_features: torch.Tensor) -> torch.Tensor:
        """
        Return projected frame-level embeddings of shape (B, T_frames, proj_size)
        at 50 Hz (20 ms per frame).
        """
        enc_out = self.encoder(input_features=input_features)
        return self.projector(enc_out.last_hidden_state)

    @classmethod
    def from_pretrained_hf(cls, repo_id: str, device: str = "cpu") -> "ClapIpaSpeechEncoder":
        from transformers import WhisperConfig

        cfg = WhisperConfig.from_pretrained(repo_id)
        model = cls(cfg)
        state = _load_hf_state_dict(repo_id)
        model.load_state_dict(state, strict=False)
        model.eval().to(device)
        return model


def _load_hf_state_dict(repo_id: str) -> dict[str, torch.Tensor]:
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    except Exception:
        path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
        return torch.load(path, map_location="cpu", weights_only=True)


# ---------------------------------------------------------------------------
# Audio loading helper (FFmpeg -> 16 kHz mono float32)
# ---------------------------------------------------------------------------

def load_audio_16k_mono(media_path: str | Path) -> np.ndarray:
    """Decode any audio/video container to 16 kHz mono float32 PCM via FFmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    raw = proc.stdout
    if not raw or len(raw) < 4:
        return np.zeros(0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 4)
    return np.frombuffer(raw[:usable], dtype=np.float32).copy()


# ---------------------------------------------------------------------------
# Cached Keyword Bank & Continuous-Audio KWS Engine
# ---------------------------------------------------------------------------

@dataclass
class _KeywordBank:
    cache_key: str
    variant_embs: torch.Tensor          # (V, D) normalized
    variant_terms: list[str]
    variant_langs: list[str]
    variant_ipas: list[str]
    confusable_embs: torch.Tensor       # (C, D) normalized
    t_scale: float
    bias: float


class ClapIpaKwsAdapter:
    """
    Multilingual Open-Vocabulary Keyword Spotting (KWS) adapter powered by
    CLAP-IPA (anyspeech/clap-ipa-tiny or base).

    Architecture:
    - Precomputes & caches L2-normalized IPA keyword embeddings once per lexicon.
    - Extracts shared 50 Hz acoustic embeddings once per audio chunk (batched GPU FP16 / CPU FP32).
    - Runs multi-scale sliding-window average pooling + batched cosine similarity
      against ALL keywords simultaneously.
    - Applies energy VAD gating, contrastive confusable-word suppression, and
      cross-chunk non-maximum suppression (NMS).
    """

    DETECTOR_ID = "clap_ipa_kws"

    def __init__(
        self,
        variant: str = "tiny",
        device_preference: str = "auto",
        use_fp16: bool = True,
        chunk_s: float = 20.0,
        overlap_s: float = 2.0,
        batch_size: int = 8,
        window_frames: tuple[int, ...] = (12, 18, 26, 36),
        stride_frames: int = 2,
        sim_threshold: float = 0.42,
        confusable_margin: float = 0.025,
        energy_rms_min: float = 0.01,
    ) -> None:
        self.variant = variant
        self.speech_repo = f"anyspeech/clap-ipa-{variant}-speech"
        self.phone_repo = f"anyspeech/clap-ipa-{variant}-phone"
        self.device_preference = device_preference
        self.use_fp16 = use_fp16
        self.chunk_s = chunk_s
        self.overlap_s = overlap_s
        self.batch_size = batch_size
        self.window_frames = window_frames
        self.stride_frames = stride_frames
        self.sim_threshold = sim_threshold
        self.confusable_margin = confusable_margin
        self.energy_rms_min = energy_rms_min

        self._speech_model: ClapIpaSpeechEncoder | None = None
        self._phone_model: ClapIpaPhoneEncoder | None = None
        self._feature_extractor: Any = None
        self._ipa_tokenizer: Any = None
        self._device: str = "lazy (unloaded)"
        self._kw_bank: _KeywordBank | None = None

    @property
    def model_version(self) -> str:
        return f"clap-ipa-{self.variant}-v1.0"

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
            name=f"Multilingual Keyword Spotter (CLAP-IPA {self.variant.title()})",
            modality="audio",
            model_version=self.model_version,
            license="MIT / Apache-2.0 (lingjzhu/clap-ipa)",
            status=CapabilityStatus.IMPLEMENTED if avail else CapabilityStatus.PLANNED,
            supported_categories=["profanity"],
            raw_classes=["KWS_PHONETIC_MATCH"],
            providers=[self._device if avail else "unavailable"],
            notes=(
                "Lightweight open-vocabulary multilingual spoken profanity detector "
                "(EN, FR, MSA Arabic, Algerian Darija, and custom words) using shared "
                "phonetic embeddings without full speech transcription."
            ),
        )

    def _resolve_device(self) -> str:
        if self.device_preference == "cpu":
            return "cpu"
        if self.device_preference == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def ensure_loaded(self) -> None:
        if self._speech_model is not None:
            return
        from transformers import AutoFeatureExtractor, DebertaV2Tokenizer

        dev = self._resolve_device()
        self._feature_extractor = AutoFeatureExtractor.from_pretrained("openai/whisper-tiny")
        self._ipa_tokenizer = DebertaV2Tokenizer.from_pretrained("charsiu/IPATokenizer")
        self._speech_model = ClapIpaSpeechEncoder.from_pretrained_hf(self.speech_repo, device=dev)
        self._phone_model = ClapIpaPhoneEncoder.from_pretrained_hf(self.phone_repo, device=dev)
        if dev == "cuda" and self.use_fp16:
            self._speech_model = self._speech_model.half()
        self._device = f"{dev} ({'fp16' if dev == 'cuda' and self.use_fp16 else 'fp32'})"

    def _encode_ipa_strings(self, ipas: list[str], batch_size: int = 128) -> torch.Tensor:
        assert self._phone_model is not None and self._ipa_tokenizer is not None
        dev = next(self._phone_model.parameters()).device
        all_embs: list[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, len(ipas), batch_size):
                batch = ipas[i : i + batch_size]
                toks = self._ipa_tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                input_ids = toks["input_ids"].to(dev)
                attn = toks["attention_mask"].to(dev)
                emb = self._phone_model(input_ids=input_ids, attention_mask=attn).float()
                emb = F.normalize(emb, p=2, dim=-1)
                all_embs.append(emb)
        return torch.cat(all_embs, dim=0) if all_embs else torch.zeros((0, 512), device=dev)

    def get_or_build_keyword_bank(
        self,
        languages: list[str] | None = None,
        custom_terms: list[str] | None = None,
        extra_entries: list[KeywordEntry] | None = None,
    ) -> _KeywordBank:
        self.ensure_loaded()
        assert self._phone_model is not None

        entries = extra_entries if extra_entries is not None else build_keyword_entries(languages, custom_terms)
        sig_payload = "|".join(f"{e.term}:{e.language}:{','.join(e.ipa_variants)}" for e in entries)
        cache_key = hashlib.sha1(f"{self.model_version}|{sig_payload}".encode("utf-8")).hexdigest()
        if self._kw_bank is not None and self._kw_bank.cache_key == cache_key:
            return self._kw_bank

        v_terms: list[str] = []
        v_langs: list[str] = []
        v_ipas: list[str] = []
        for entry in entries:
            for ipa in entry.ipa_variants:
                v_terms.append(entry.term)
                v_langs.append(entry.language)
                v_ipas.append(ipa)

        variant_embs = self._encode_ipa_strings(v_ipas)
        confusable_embs = self._encode_ipa_strings(CONFUSABLE_INNOCENT_IPA)
        t_scale = float(torch.exp(self._phone_model.t_prime).item())
        bias = float(self._phone_model.b.item())

        self._kw_bank = _KeywordBank(
            cache_key=cache_key,
            variant_embs=variant_embs,
            variant_terms=v_terms,
            variant_langs=v_langs,
            variant_ipas=v_ipas,
            confusable_embs=confusable_embs,
            t_scale=t_scale,
            bias=bias,
        )
        return self._kw_bank

    def detect_audio_array(
        self,
        audio_16k: np.ndarray,
        media_id: str,
        run_id: str = "kws_run",
        languages: list[str] | None = None,
        custom_terms: list[str] | None = None,
        extra_entries: list[KeywordEntry] | None = None,
        sim_threshold: float | None = None,
        confusable_margin: float | None = None,
        cancel_event: Any = None,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[EventRecord]:
        if audio_16k.size < 1600:
            return []

        bank = self.get_or_build_keyword_bank(
            languages=languages, custom_terms=custom_terms, extra_entries=extra_entries
        )
        if bank.variant_embs.shape[0] == 0:
            return []

        assert self._speech_model is not None and self._feature_extractor is not None
        dev = next(self._speech_model.parameters()).device
        is_fp16 = next(self._speech_model.parameters()).dtype == torch.float16

        thresh = self.sim_threshold if sim_threshold is None else sim_threshold
        c_margin = self.confusable_margin if confusable_margin is None else confusable_margin

        sr = 16000
        total_s = len(audio_16k) / sr
        chunk_samples = int(min(30.0, self.chunk_s) * sr)
        stride_samples = max(sr, int((min(30.0, self.chunk_s) - self.overlap_s) * sr))

        chunks: list[tuple[float, np.ndarray, int]] = []
        pos = 0
        while pos < len(audio_16k):
            seg = audio_16k[pos : pos + chunk_samples]
            if seg.size < 1600:
                break
            chunks.append((pos / sr, seg, seg.size))
            if pos + chunk_samples >= len(audio_16k):
                break
            pos += stride_samples

        raw_hits: list[dict[str, Any]] = []
        kw_T = bank.variant_embs.T.to(dev)           # (D, V)
        conf_T = bank.confusable_embs.T.to(dev)      # (D, C)

        for b_start in range(0, len(chunks), self.batch_size):
            if cancel_event is not None and cancel_event.is_set():
                break
            batch_items = chunks[b_start : b_start + self.batch_size]
            batch_waves = [it[1] for it in batch_items]

            feats = self._feature_extractor(
                batch_waves,
                sampling_rate=sr,
                return_tensors="pt",
            )["input_features"].to(dev)
            if is_fp16:
                feats = feats.half()

            with torch.no_grad():
                frame_embs = self._speech_model.forward_frames(feats).float()  # (B, 1500, D)

            for idx, (chunk_t0, wave, n_samp) in enumerate(batch_items):
                valid_frames = min(frame_embs.shape[1], max(1, int(round((n_samp / sr) * 50.0))))
                H = frame_embs[idx, :valid_frames, :]  # (T, D)

                # Compute 50 Hz frame RMS energy for VAD gating
                n_energy_frames = valid_frames
                hop = 320  # 20 ms at 16 kHz
                padded_w = np.pad(wave, (0, max(0, n_energy_frames * hop - len(wave))))
                frame_rms = np.sqrt(
                    np.mean(padded_w[: n_energy_frames * hop].reshape(n_energy_frames, hop) ** 2, axis=1)
                )

                # Multi-scale sliding-window pooling via 1D avg_pool + batched matmul
                H_t = H.T.unsqueeze(0)  # (1, D, T)
                for win_f in self.window_frames:
                    if valid_frames < win_f:
                        continue
                    pooled = F.avg_pool1d(H_t, kernel_size=win_f, stride=self.stride_frames)  # (1, D, M)
                    pooled = pooled.squeeze(0).T  # (M, D)
                    pooled = F.normalize(pooled, p=2, dim=-1)

                    sims = pooled @ kw_T  # (M, V)
                    best_sim, best_v = sims.max(dim=-1)  # (M,)

                    cand_mask = best_sim >= thresh
                    cand_indices = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
                    if cand_indices.numel() == 0:
                        continue

                    # Confusable-word suppression only on candidates (fast!)
                    cand_pooled = pooled[cand_indices]  # (Nc, D)
                    conf_sims = (cand_pooled @ conf_T).max(dim=-1).values if conf_T.shape[1] > 0 else torch.full((cand_indices.numel(),), -1.0, device=dev)

                    for ci_idx in range(cand_indices.numel()):
                        m_idx = int(cand_indices[ci_idx].item())
                        sim_val = float(best_sim[m_idx].item())
                        conf_val = float(conf_sims[ci_idx].item())
                        margin = sim_val - conf_val
                        if margin < c_margin:
                            continue

                        f0 = m_idx * self.stride_frames
                        f1 = min(valid_frames, f0 + win_f)
                        win_rms = float(frame_rms[f0:f1].mean()) if f1 > f0 else 0.0
                        if win_rms < self.energy_rms_min:
                            continue

                        v_idx = int(best_v[m_idx].item())
                        start_s = round(chunk_t0 + f0 * 0.02, 3)
                        end_s = round(min(total_s, chunk_t0 + f1 * 0.02), 3)
                        prob = float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, sim_val * bank.t_scale + bank.bias)))))

                        raw_hits.append(
                            {
                                "start_s": start_s,
                                "end_s": end_s,
                                "sim": sim_val,
                                "prob": prob,
                                "margin": margin,
                                "term": bank.variant_terms[v_idx],
                                "language": bank.variant_langs[v_idx],
                                "ipa": bank.variant_ipas[v_idx],
                                "rms": win_rms,
                            }
                        )

            if progress_cb is not None:
                progress_cb(min(1.0, (b_start + len(batch_items)) / max(1, len(chunks))))

        # Cross-chunk & multi-scale Non-Maximum Suppression (NMS)
        suppressed = _nms_keyword_hits(raw_hits, iou_merge_gap_s=0.18)

        events: list[EventRecord] = []
        for h in suppressed:
            # Map cosine similarity [thresh..0.85] smoothly into calibrated confidence [0.55..0.99]
            conf = round(min(0.99, max(0.50, 0.55 + (h["sim"] - thresh) * 1.4)), 4)
            uncertain = h["margin"] < (c_margin + 0.03) or h["sim"] < (thresh + 0.04)
            events.append(
                EventRecord(
                    id=str(uuid.uuid4()),
                    media_id=media_id,
                    run_id=run_id,
                    category="profanity",
                    start_s=h["start_s"],
                    end_s=h["end_s"],
                    confidence=conf,
                    source_model=f"{self.DETECTOR_ID}:{self.model_version}",
                    raw_label="KWS_PHONETIC_MATCH",
                    tracked_regions=[],
                    review_status=ReviewStatus.PENDING,
                    uncertain=uncertain,
                    uncertainty_reason="low_phonetic_margin" if uncertain else None,
                    metadata={
                        "detected_word": h["term"],
                        "language": h["language"],
                        "ipa": h["ipa"],
                        "cosine_sim": round(h["sim"], 4),
                        "confusable_margin": round(h["margin"], 4),
                        "calibrated_prob": round(h["prob"], 4),
                        "provider": self._device,
                    },
                )
            )
        return events

    def detect_media(
        self,
        media_path: str | Path,
        media_id: str,
        run_id: str = "kws_run",
        languages: list[str] | None = None,
        custom_terms: list[str] | None = None,
        cancel_event: Any = None,
        progress_cb: Callable[[float], None] | None = None,
    ) -> list[EventRecord]:
        audio = load_audio_16k_mono(media_path)
        return self.detect_audio_array(
            audio_16k=audio,
            media_id=media_id,
            run_id=run_id,
            languages=languages,
            custom_terms=custom_terms,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )


def _nms_keyword_hits(hits: list[dict[str, Any]], iou_merge_gap_s: float = 0.18) -> list[dict[str, Any]]:
    """Keep highest-similarity detection among temporally overlapping / duplicate chunk hits."""
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: h["sim"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        overlap = False
        for k in kept:
            if cand["start_s"] <= k["end_s"] + iou_merge_gap_s and cand["end_s"] >= k["start_s"] - iou_merge_gap_s:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    kept.sort(key=lambda h: h["start_s"])
    return kept
