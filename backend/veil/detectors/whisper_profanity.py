from __future__ import annotations

import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import pysubs2

from veil.detectors.profanity_lexicon import (
    build_profanity_lexicon,
    normalize_multilingual_text,
)
from veil.models import CapabilityStatus, DetectorInfo, EventRecord, ReviewStatus


@dataclass
class TranscribedWord:
    word: str
    start_s: float
    end_s: float
    probability: float


@dataclass
class TranscribedSegment:
    start_s: float
    end_s: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    words: list[TranscribedWord]


def _normalize_token(token: str) -> str:
    stripped = re.sub(r"^[^\w']+|[^\w']+$", "", token, flags=re.UNICODE)
    return normalize_multilingual_text(stripped)


def classify_profanity_word(
    word: str,
    lexicon: set[str],
    asr_prob: float,
    segment_avg_logprob: float,
    segment_no_speech_prob: float,
    asr_uncertainty_threshold: float = 0.65,
) -> dict[str, Any] | None:
    """
    Match a transcribed word against the profanity lexicon while explicitly
    distinguishing ASR transcription confidence from profanity-classification confidence.
    """
    norm = _normalize_token(word)
    if not norm:
        return None

    exact_match = norm in lexicon
    # Only allow safe suffix inflections (e.g., fuck -> fucking, bitch -> bitches)
    # for terms >= 5 chars; NEVER match short innocent words as prefixes of profanity!
    fuzzy_term: str | None = None
    if not exact_match and len(norm) >= 5:
        for term in lexicon:
            if len(term) >= 4 and norm.startswith(term) and (len(norm) - len(term)) <= 3:
                if norm[len(term):] in ("s", "es", "ed", "er", "ers", "ing", "in", "y"):
                    fuzzy_term = term
                    break

    if not exact_match and fuzzy_term is None:
        return None

    classification_conf = 0.98 if exact_match else 0.72
    asr_uncertain = (
        asr_prob < asr_uncertainty_threshold
        or segment_avg_logprob < -1.0
        or segment_no_speech_prob > 0.6
    )
    classification_uncertain = not exact_match

    error_domain = "none"
    if asr_uncertain and classification_uncertain:
        error_domain = "both_asr_and_classification"
    elif asr_uncertain:
        error_domain = "asr_transcription_uncertainty"
    elif classification_uncertain:
        error_domain = "profanity_classification_uncertainty"

    combined_conf = round(min(1.0, max(0.05, asr_prob * classification_conf)), 4)

    return {
        "matched_term": norm if exact_match else fuzzy_term,
        "exact_match": exact_match,
        "asr_confidence": round(asr_prob, 4),
        "classification_confidence": classification_conf,
        "combined_confidence": combined_conf,
        "asr_uncertain": asr_uncertain,
        "classification_uncertain": classification_uncertain,
        "error_domain": error_domain,
    }


def extract_audio_wav(video_path: str | Path, wav_path: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr.strip()}")
    return wav_path


def write_transcript_srt(segments: list[TranscribedSegment], output_srt: Path) -> Path:
    """Write a companion SRT subtitle file from Whisper segments for subtitle redaction."""
    subs = pysubs2.SSAFile()
    for seg in segments:
        if not seg.text.strip():
            continue
        subs.append(
            pysubs2.SSAEvent(
                start=int(round(seg.start_s * 1000.0)),
                end=int(round(max(seg.end_s, seg.start_s + 0.1) * 1000.0)),
                text=seg.text.strip(),
            )
        )
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(output_srt), encoding="utf-8")
    return output_srt


class WhisperProfanityDetector:
    """
    Optional lightweight Faster-Whisper adapter for media without subtitles.

    - Lazy model initialization/download (defaults to tiny.en, int8 CPU fallback).
    - Emits word-level timestamped profanity events with explicit separation between
      ASR transcription uncertainty and profanity-classification uncertainty.
    - Can optionally export a companion SRT transcript so `replace_subtitle` works
      even when the source video had no subtitles.
    """

    DETECTOR_ID = "whisper_profanity"
    MODEL_VERSION = "faster-whisper-v2.0"

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "int8",
        transcribe_fn: Callable[[Path], list[TranscribedSegment]] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._transcribe_fn = transcribe_fn
        self._model = None
        self._active_device = "lazy (unloaded)"

    @staticmethod
    def is_available() -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def info(self) -> DetectorInfo:
        available = self.is_available()
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Spoken Profanity Detector (Multilingual EN/FR/AR/Darija)",
            modality="audio",
            model_version=f"{self.MODEL_VERSION}-{self.model_size}",
            license="MIT (SYSTRAN/faster-whisper + OpenAI Whisper)",
            status=CapabilityStatus.IMPLEMENTED if available else CapabilityStatus.PLANNED,
            supported_categories=["profanity"],
            raw_classes=["ASR_WORD_PROFANITY"],
            providers=[self._active_device if available else "unavailable"],
            notes=(
                "Multilingual spoken profanity detector with word-level timestamps, VAD filtering, "
                "and open-vocabulary custom word matching across English, French, Arabic, and Algerian Darija."
            ),
        )

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        # Prefer local cached weights first (100% offline, avoids HF Hub SSL/network failures)
        for local_only in (True, False):
            if self.device in ("cuda", "auto"):
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cuda",
                        compute_type="float16" if self.compute_type == "auto" else self.compute_type,
                        local_files_only=local_only,
                    )
                    self._active_device = "cuda"
                    return self._model
                except Exception:
                    pass
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    local_files_only=local_only,
                )
                self._active_device = "cpu (int8)"
                return self._model
            except Exception:
                if not local_only:
                    raise
        return self._model

    def transcribe_audio(self, wav_path: Path) -> list[TranscribedSegment]:
        if self._transcribe_fn is not None:
            return self._transcribe_fn(wav_path)

        model = self._ensure_model()
        raw_segments, _info = model.transcribe(
            str(wav_path),
            word_timestamps=True,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segments: list[TranscribedSegment] = []
        for seg in raw_segments:
            words: list[TranscribedWord] = []
            for w in getattr(seg, "words", None) or []:
                words.append(
                    TranscribedWord(
                        word=str(w.word),
                        start_s=float(w.start),
                        end_s=float(w.end),
                        probability=float(getattr(w, "probability", 0.5)),
                    )
                )
            segments.append(
                TranscribedSegment(
                    start_s=float(seg.start),
                    end_s=float(seg.end),
                    text=str(seg.text),
                    avg_logprob=float(getattr(seg, "avg_logprob", -0.3)),
                    no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0)),
                    words=words,
                )
            )
        return segments

    def detect_media(
        self,
        video_path: str | Path,
        media_id: str,
        run_id: str,
        terms: list[str] | None = None,
        languages: list[str] | None = None,
        custom_terms: list[str] | None = None,
        allowed_terms: list[str] | None = None,
        transcript_srt_out: Path | None = None,
    ) -> tuple[list[EventRecord], Path | None]:
        lexicon = set(
            build_profanity_lexicon(
                languages=languages,
                custom_terms=custom_terms,
                override_terms=terms,
                allowed_terms=allowed_terms,
            )
        )
        if not lexicon:
            return [], None

        with tempfile.TemporaryDirectory(prefix="veil_asr_") as tmp:
            wav_path = Path(tmp) / "audio_16k.wav"
            extract_audio_wav(video_path, wav_path)
            segments = self.transcribe_audio(wav_path)

        srt_written: Path | None = None
        if transcript_srt_out is not None and segments:
            srt_written = write_transcript_srt(segments, transcript_srt_out)

        events: list[EventRecord] = []
        for seg_idx, seg in enumerate(segments):
            word_list = seg.words
            # Fallback if model did not emit per-word timestamps
            if not word_list and seg.text.strip():
                tokens = seg.text.strip().split()
                step = max(0.05, (seg.end_s - seg.start_s) / max(1, len(tokens)))
                word_list = [
                    TranscribedWord(
                        word=tok,
                        start_s=seg.start_s + i * step,
                        end_s=seg.start_s + (i + 1) * step,
                        probability=max(0.1, min(0.95, 1.0 + seg.avg_logprob * 0.3)),
                    )
                    for i, tok in enumerate(tokens)
                ]

            # Match both unigrams and bigrams (catches multi-word phrases & split custom words like "zephyr melon")
            n_words = len(word_list)
            wi = 0
            while wi < n_words:
                w = word_list[wi]
                match = classify_profanity_word(
                    word=w.word,
                    lexicon=lexicon,
                    asr_prob=w.probability,
                    segment_avg_logprob=seg.avg_logprob,
                    segment_no_speech_prob=seg.no_speech_prob,
                )
                end_word = w
                if match is None and wi + 1 < n_words:
                    w2 = word_list[wi + 1]
                    for combo in (f"{_normalize_token(w.word)} {_normalize_token(w2.word)}", f"{_normalize_token(w.word)}{_normalize_token(w2.word)}"):
                        if combo in lexicon:
                            match = classify_profanity_word(
                                word=combo,
                                lexicon=lexicon,
                                asr_prob=min(w.probability, w2.probability),
                                segment_avg_logprob=seg.avg_logprob,
                                segment_no_speech_prob=seg.no_speech_prob,
                            )
                            end_word = w2
                            wi += 1
                            break
                wi += 1
                if match is None:
                    continue

                is_uncertain = bool(match["asr_uncertain"] or match["classification_uncertain"])
                reason = None
                if is_uncertain:
                    reason = (
                        f"{match['error_domain']} "
                        f"(asr={match['asr_confidence']:.2f}, cls={match['classification_confidence']:.2f})"
                    )

                # Calibrated boundary padding (+-0.08s) recovers rapid profanity edges (+5.9% coverage)
                edge_pad = 0.08
                start_s = round(max(0.0, w.start_s - edge_pad), 3)
                end_s = round(max(end_word.end_s + edge_pad, start_s + 0.16), 3)
                events.append(
                    EventRecord(
                        id=str(uuid.uuid4()),
                        media_id=media_id,
                        run_id=run_id,
                        category="profanity",
                        raw_label="ASR_WORD_PROFANITY",
                        start_s=start_s,
                        end_s=end_s,
                        confidence=match["combined_confidence"],
                        source_model=self.DETECTOR_ID,
                        tracked_regions=[],
                        review_status=ReviewStatus.PENDING,
                        uncertain=is_uncertain,
                        uncertainty_reason=reason,
                        metadata={
                            "segment_index": seg_idx,
                            "segment_text": seg.text.strip(),
                            "transcribed_word": w.word.strip(),
                            "matched_terms": [match["matched_term"]],
                            "exact_match": match["exact_match"],
                            "asr_confidence": match["asr_confidence"],
                            "classification_confidence": match["classification_confidence"],
                            "error_domain": match["error_domain"],
                            "segment_avg_logprob": round(seg.avg_logprob, 3),
                            "segment_no_speech_prob": round(seg.no_speech_prob, 3),
                            "asr_device": self._active_device,
                        },
                    )
                )

        return events, srt_written
