from __future__ import annotations

import re
import uuid
from pathlib import Path
import pysubs2

from veil.models import CapabilityStatus, DetectorInfo, EventRecord, ReviewStatus

# Default English profanity lexicon (user-configurable per analysis run).
# Kept focused and non-exhaustive; users can override/extend via AnalysisRequest.profanity_terms.
DEFAULT_PROFANITY_TERMS: list[str] = [
    "fuck",
    "fucking",
    "fucked",
    "fucker",
    "motherfucker",
    "shit",
    "shitting",
    "bullshit",
    "bitch",
    "bitches",
    "bastard",
    "asshole",
    "dickhead",
    "cunt",
    "damn",
    "goddamn",
    "hell",
    "crap",
    "pissed",
    "slut",
    "whore",
    # Lawful synthetic test tokens so tests can use harmless placeholder words too
    "fudgecracker",
    "bleepword",
]

_TAG_RE = re.compile(r"\{[^}]*\}|<[^>]+>")


def _clean_subtitle_text(raw: str) -> str:
    text = raw.replace("\\N", " ").replace("\\n", " ")
    text = _TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SubtitleProfanityDetector:
    """
    Subtitle-based timestamped profanity detector supporting SRT, VTT, ASS, and SSA
    via pysubs2. Emits structured profanity events without hard-coding redaction policy.
    """

    DETECTOR_ID = "subtitle_profanity"
    MODEL_VERSION = "pysubs2-lexicon-v1.0"

    def info(self) -> DetectorInfo:
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Subtitle Profanity Matcher (pysubs2)",
            modality="subtitle",
            model_version=self.MODEL_VERSION,
            license="MIT (pysubs2)",
            status=CapabilityStatus.IMPLEMENTED,
            supported_categories=["profanity"],
            raw_classes=["PROFANITY_LEXICON_MATCH"],
            providers=["CPU (Regex/pysubs2)"],
            notes=(
                "Parses SRT/VTT/ASS/SSA subtitle files and emits timestamped profanity events "
                "using a configurable word-boundary lexicon. Faster-Whisper ASR is planned/optional "
                "for media without subtitles."
            ),
        )

    def detect_file(
        self,
        subtitle_path: str | Path,
        media_id: str,
        run_id: str,
        terms: list[str] | None = None,
    ) -> list[EventRecord]:
        path = Path(subtitle_path)
        if not path.exists():
            raise FileNotFoundError(f"Subtitle file not found: {path}")

        subs = pysubs2.load(str(path), encoding="utf-8")
        lexicon = [t.strip().lower() for t in (terms or DEFAULT_PROFANITY_TERMS) if t.strip()]
        if not lexicon:
            return []

        pattern = re.compile(
            r"\b(" + "|".join(re.escape(term) for term in sorted(set(lexicon), key=len, reverse=True)) + r")\b",
            flags=re.IGNORECASE,
        )

        events: list[EventRecord] = []
        for idx, line in enumerate(subs):
            clean = _clean_subtitle_text(line.text)
            if not clean:
                continue
            matches = pattern.findall(clean)
            if not matches:
                continue

            start_s = round(line.start / 1000.0, 3)
            end_s = round(max(line.end / 1000.0, start_s + 0.1), 3)
            unique_terms = sorted({m.lower() for m in matches})
            events.append(
                EventRecord(
                    id=str(uuid.uuid4()),
                    media_id=media_id,
                    run_id=run_id,
                    category="profanity",
                    raw_label="PROFANITY_LEXICON_MATCH",
                    start_s=start_s,
                    end_s=end_s,
                    confidence=0.95,
                    source_model=self.DETECTOR_ID,
                    tracked_regions=[],
                    review_status=ReviewStatus.PENDING,
                    metadata={
                        "cue_index": idx,
                        "cue_text": clean,
                        "matched_terms": unique_terms,
                        "match_count": len(matches),
                    },
                )
            )
        return events
