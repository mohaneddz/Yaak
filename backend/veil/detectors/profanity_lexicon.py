from __future__ import annotations

import re
import unicodedata

# Curated multilingual profanity lexicons (user-editable via Settings / API).
PROFANITY_LEXICONS: dict[str, list[str]] = {
    "en": [
        "fuck", "fucking", "fucked", "fucker", "motherfucker", "motherfucking",
        "shit", "shitting", "shitty", "bullshit",
        "bitch", "bitches", "bitching", "son of a bitch",
        "bastard", "bastards", "asshole", "assholes", "dickhead", "dick",
        "cunt", "cock", "pussy", "whore", "slut", "pissed", "piss off",
        "damn", "goddamn", "goddamnit", "hell", "crap", "wtf", "stfu",
        # Lawful synthetic verification tokens
        "fudgecracker", "bleepword",
    ],
    "fr": [
        "putain", "merde", "bordel", "connard", "connasse", "salope", "salopard",
        "encule", "enculer", "enculee", "batard", "batarde", "foutre", "fous",
        "nique", "niquer", "ta gueule", "ferme ta gueule", "couille", "couilles",
        "bite", "chatte", "cul", "enfoire", "enfoiree", "petasse", "abruti",
        "casse-couilles", "chiant", "chier",
    ],
    "ar": [
        # Normalized Arabic forms (alef/taa/yaa normalized, no tashkeel)
        "كس", "كسمك", "كس امك", "زب", "زبي", "شرموط", "شرموطه", "قحبه",
        "منيوك", "متناك", "خول", "عرص", "ابن الكلب", "ابن الشرموطه",
        "يلعن", "يلعن ابوك", "طيز", "نيك", "ينيك", "انيك", "كل زق",
        "زق", "تفو", "حيوان", "وسخ", "قذر", "لعنه",
        # Common Arabizi / Franco-Arabic transliterations
        "zebi", "zbi", "nik", "kahba", "sharmouta", "kosomak", "koss",
    ],
}

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def normalize_multilingual_text(text: str) -> str:
    """
    Normalize English, French (strip diacritics/accents), and Arabic (strip tashkeel/tatweel,
    unify alef/taa marbuta/alef maksura) for reliable profanity matching.
    """
    # Strip Arabic diacritics & tatweel
    out = _ARABIC_DIACRITICS_RE.sub("", text)
    out = (
        out.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    # Strip Latin combining accents (é -> e, â -> a, ç -> c) while keeping Arabic letters intact
    decomposed = unicodedata.normalize("NFD", out)
    out = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return out.lower()


def build_profanity_lexicon(
    languages: list[str] | None = None,
    custom_terms: list[str] | None = None,
    override_terms: list[str] | None = None,
) -> list[str]:
    if override_terms is not None:
        raw = override_terms
    else:
        langs = languages or ["en", "fr", "ar"]
        raw = []
        for lang in langs:
            raw.extend(PROFANITY_LEXICONS.get(lang.lower(), []))
        if custom_terms:
            raw.extend(custom_terms)

    normalized = {normalize_multilingual_text(t.strip()) for t in raw if t and t.strip()}
    return sorted(normalized, key=len, reverse=True)


def compile_profanity_regex(lexicon: list[str]) -> re.Pattern[str] | None:
    if not lexicon:
        return None
    # Use Unicode-aware word boundaries (?<!\w) ... (?!\w) so Arabic & Latin phrases both match cleanly
    escaped = [re.escape(term) for term in lexicon]
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", flags=re.IGNORECASE | re.UNICODE)
