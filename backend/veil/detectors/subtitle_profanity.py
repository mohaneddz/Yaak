from __future__ import annotations

import re
import uuid
from pathlib import Path
import pysubs2

from veil.detectors.profanity_lexicon import (
    PROFANITY_LEXICONS,
    build_profanity_lexicon,
    compile_profanity_regex,
    normalize_multilingual_text,
)
from veil.models import CapabilityStatus, DetectorInfo, EventRecord, ReviewStatus

# Backwards-compatible export for tests/importers
DEFAULT_PROFANITY_TERMS: list[str] = PROFANITY_LEXICONS["en"]

_TAG_RE = re.compile(r"\{[^}]*\}|<[^>]+>")


def _clean_subtitle_text(raw: str) -> str:
    text = raw.replace("\\N", " ").replace("\\n", " ")
    text = _TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SubtitleProfanityDetector:
    """
    Multilingual (EN/FR/AR) subtitle-based timestamped profanity detector supporting
    SRT, VTT, ASS, and SSA via pysubs2 with accent/Arabic normalization and custom dictionaries.
    """

    DETECTOR_ID = "subtitle_profanity"
    MODEL_VERSION = "pysubs2-multilang-v2.0"

    def info(self) -> DetectorInfo:
        return DetectorInfo(
            id=self.DETECTOR_ID,
            name="Subtitle Profanity Matcher (EN / FR / AR)",
            modality="subtitle",
            model_version=self.MODEL_VERSION,
            license="MIT (pysubs2)",
            status=CapabilityStatus.IMPLEMENTED,
            supported_categories=["profanity"],
            raw_classes=["PROFANITY_LEXICON_MATCH"],
            providers=["CPU (Regex/pysubs2, EN/FR/AR)"],
            notes=(
                "Parses SRT/VTT/ASS/SSA subtitle files (including auto-extracted MKV tracks) "
                "and matches configurable English, French, Arabic, and custom profanity dictionaries."
            ),
        )

    def detect_file(
        self,
        subtitle_path: str | Path,
        media_id: str,
        run_id: str,
        terms: list[str] | None = None,
        languages: list[str] | None = None,
        custom_terms: list[str] | None = None,
        allowed_terms: list[str] | None = None,
    ) -> list[EventRecord]:
        path = Path(subtitle_path)
        if not path.exists():
            raise FileNotFoundError(f"Subtitle file not found: {path}")

        subs = pysubs2.load(str(path), encoding="utf-8")
        lexicon = build_profanity_lexicon(
            languages=languages,
            custom_terms=custom_terms,
            override_terms=terms,
            allowed_terms=allowed_terms,
        )
        pattern = compile_profanity_regex(lexicon)
        if pattern is None:
            return []

        events: list[EventRecord] = []
        for idx, line in enumerate(subs):
            clean = _clean_subtitle_text(line.text)
            if not clean:
                continue
            norm_clean = normalize_multilingual_text(clean)
            matches = pattern.findall(norm_clean)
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
                        "languages": languages or ["en", "fr", "ar"],
                    },
                )
            )
        return events
