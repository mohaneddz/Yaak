from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Curated multilingual profanity lexicons (user-editable via Settings / API).
# Covers English, French, Modern Standard Arabic (MSA), and Algerian Darija
# (informed by DziriOFN & Algerian colloquial Arabic/Arabizi/French code-switching).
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
        "casse-couilles", "chiant", "chier", "fils de pute", "pute", "con", "conne",
    ],
    "ar": [
        # Normalized Modern Standard Arabic forms (alef/taa/yaa normalized, no tashkeel)
        "كس", "كسمك", "كس امك", "زب", "زبي", "شرموط", "شرموطه", "قحبه",
        "منيوك", "متناك", "خول", "عرص", "ابن الكلب", "ابن الشرموطه",
        "يلعن", "يلعن ابوك", "طيز", "نيك", "ينيك", "انيك", "كل زق",
        "زق", "تفو", "وسخ", "قذر", "لعنه", "عاهر", "عاهره", "سافل", "حقير",
    ],
    "darija": [
        # Algerian Darija (Arabic script & Arabizi / Franco-Arabic code-switched forms)
        "زبي", "زب", "زك", "زكي", "نيك", "نيكمك", "نيك امك", "نكح",
        "قحبه", "ولد القحبه", "شرموطه", "عطاي", "مقود", "مقوده", "تقود", "روح تقود",
        "ينعل بوك", "نعل بوك", "ينعل جدك", "نعل دين", "ينعل دين",
        "خرا", "خريه", "سوه", "ترمه", "نقش", "كسمك", "طيز", "طحان",
        "zebi", "zbi", "zek", "nik", "nikmok", "nik omek", "kahba", "9a7ba",
        "weld lkahba", "sharmouta", "chermouta", "atay", "3atay", "attay",
        "m9awed", "mkawed", "t9awed", "tkawed", "na3el bouk", "yn3al bouk",
        "khra", "terma", "souwa", "na9ch", "tahan", "ta7an", "kosomak", "koss",
    ],
}

# Curated IPA pronunciations for core multilingual keywords (multiple variants per word
# to handle accents, rapid speech, and dialectal realizations).
CURATED_IPA_VARIANTS: dict[str, list[str]] = {
    # English
    "fuck": ["fʌk", "fɐk", "fʊk"],
    "fucking": ["fʌkɪŋ", "fʌkɪn", "fɐkɪŋ"],
    "fucked": ["fʌkt", "fɐkt"],
    "fucker": ["fʌkɚ", "fʌkə"],
    "motherfucker": ["mʌðɚfʌkɚ", "mʌðəfʌkə"],
    "shit": ["ʃɪt", "ʃiːt"],
    "bullshit": ["bʊlʃɪt", "bʊlʃɪʔ"],
    "bitch": ["bɪtʃ", "biːtʃ"],
    "bastard": ["bæstɚd", "bɑːstəd"],
    "asshole": ["æshoʊl", "ɑːshəʊl"],
    "dickhead": ["dɪkhɛd"],
    "dick": ["dɪk"],
    "cunt": ["kʌnt", "kɐnt"],
    "cock": ["kɑːk", "kɒk"],
    "pussy": ["pʊsi"],
    "whore": ["hɔːr", "hɔː"],
    "slut": ["slʌt"],
    "damn": ["dæm"],
    "goddamn": ["ɡɑːddæm", "ɡɒddæm"],
    "crap": ["kræp"],
    "hell": ["hɛl"],
    # French
    "putain": ["pytɛ̃", "pytɛ", "ptɛ̃"],
    "pute": ["pyt"],
    "fils de pute": ["fisdəpyt", "fidpyt"],
    "merde": ["mɛʁd", "mɛɾd"],
    "bordel": ["bɔʁdɛl", "bɔɾdɛl"],
    "connard": ["kɔnaʁ", "kɔnaɾ"],
    "connasse": ["kɔnas"],
    "salope": ["salɔp"],
    "encule": ["ɑ̃kyle", "ɑ̃kyl"],
    "batard": ["bataʁ", "bɑtaʁ"],
    "foutre": ["futʁ", "fut"],
    "nique": ["nik"],
    "niquer": ["nike"],
    "ta gueule": ["taɡœl", "tɡœl"],
    "couille": ["kuj"],
    "bite": ["bit"],
    "chatte": ["ʃat"],
    "enfoire": ["ɑ̃fwaʁe"],
    "petasse": ["petas"],
    "chiant": ["ʃjɑ̃"],
    "chier": ["ʃje"],
    # Modern Standard Arabic
    "كس": ["kʊs", "kus"],
    "كسمك": ["kusummak", "kusomak"],
    "شرموطه": ["ʃarmuːtˤa", "ʃarmuta"],
    "قحبه": ["qaħba", "ɡaħba", "kaħba"],
    "منيوك": ["manjuːk"],
    "عرص": ["ʕarsˤ", "ʕars"],
    "يلعن": ["jalʕan", "jɪlʕan"],
    "طيز": ["tˤiːz", "tiːz"],
    "نيك": ["niːk", "nik"],
    "زق": ["zaqq", "zɑq"],
    "عاهره": ["ʕaːhira"],
    # Algerian Darija
    "زبي": ["zəbbi", "zbi", "zibbi"],
    "زك": ["zəkk", "zək"],
    "عطاي": ["ʕatˤtˤaːj", "ʕattaj"],
    "مقود": ["mqawwəd", "mɡawwəd", "mkawəd"],
    "تقود": ["tqawwəd", "tɡawwəd"],
    "ينعل بوك": ["janʕalbuːk", "jənʕalbuk"],
    "نعل بوك": ["naʕalbuːk", "nʕalbuk"],
    "خرا": ["xra", "xara"],
    "ترمه": ["tərma", "tarma"],
    "طحان": ["tˤaħħaːn", "taħan"],
    "zebi": ["zəbbi", "zbi"],
    "zbi": ["zbi", "zəbbi"],
    "nik": ["niːk", "nik"],
    "kahba": ["qaħba", "kaħba", "ɡaħba"],
    "m9awed": ["mqawwəd", "mɡawwəd"],
    "t9awed": ["tqawwəd", "tɡawwəd"],
    "na3el bouk": ["naʕalbuːk", "nʕalbuk"],
    "khra": ["xra", "xara"],
}

# Acoustically confusable innocent words used for contrastive false-positive suppression
# (e.g., "duck"/"truck" vs "fuck", "sheet"/"shift" vs "shit", "قهوة" vs "قحبة").
CONFUSABLE_INNOCENT_IPA: list[str] = [
    # English confusables
    "dʌk", "lʌk", "trʌk", "bʌk", "stʌk", "fɔːk", "fɔːks",
    "ʃiːt", "ʃɪft", "sɪt", "fɪt", "hɪt", "ʃɪp",
    "biːtʃ", "pɪtʃ", "wɪtʃ", "rɪtʃ", "dɪtʃ",
    "kɑːk", "klɑːk", "lɑːk", "rɑːk", "tɑːk",
    "pæs", "klæs", "ɡræs", "ɡlæs", "mæs",
    "hɛloʊ", "hɛlp", "ʃɛl", "tɛl", "wɛl",
    "kræft", "kræʃ", "ɡreɪp", "skræp",
    # French confusables
    "puʁtɑ̃", "mɛʁ", "mɛʁsi", "bɔʁ", "kɔnɛtʁ", "salad", "bataj", "fudʁ", "niʃ", "ʃa", "ʃato", "kyltyʁ", "ʃjɛ̃",
    # Arabic / Darija confusables (coffee, oil, butter, yes, house, good, near)
    "qahwa", "ɡahwa", "zajt", "ziːt", "zubda", "naʕam", "daːr", "mliːħ", "qariːb", "kaʔs", "xariʒ",
]

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

_ARABIC_CHAR_IPA: dict[str, str] = {
    "ا": "aː", "ب": "b", "ت": "t", "ث": "θ", "ج": "ʒ", "ح": "ħ", "خ": "x",
    "د": "d", "ذ": "ð", "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "sˤ",
    "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ", "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q",
    "ك": "k", "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "uː", "ي": "iː",
    "چ": "tʃ", "ڤ": "v", "ڨ": "ɡ",
}

_ARABIZI_DIGITS: dict[str, str] = {
    "3": "ʕ", "7": "ħ", "9": "q", "5": "x", "8": "ɣ", "2": "ʔ", "6": "tˤ",
}


def normalize_multilingual_text(text: str) -> str:
    """
    Normalize English, French (strip diacritics/accents), and Arabic/Darija
    (strip tashkeel/tatweel, unify alef/taa marbuta/alef maksura) for reliable matching.
    """
    out = _ARABIC_DIACRITICS_RE.sub("", text)
    out = (
        out.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    decomposed = unicodedata.normalize("NFD", out)
    out = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return out.lower()


def text_to_ipa_variants(term: str) -> list[str]:
    """
    Zero-retrain open-vocabulary G2P (Grapheme-to-Phoneme) converter producing IPA
    pronunciation variants for English, French, Arabic, Darija, Arabizi, or custom terms.
    """
    norm = normalize_multilingual_text(term.strip())
    if not norm:
        return []
    if norm in CURATED_IPA_VARIANTS:
        return list(CURATED_IPA_VARIANTS[norm])

    # Check if Arabic script
    if any("\u0600" <= ch <= "\u06FF" for ch in norm):
        ipa = "".join(_ARABIC_CHAR_IPA.get(ch, "") for ch in norm)
        ipa = ipa or norm
        variants = [ipa]
        # Dialectal Darija realization (q -> ɡ)
        if "q" in ipa:
            variants.append(ipa.replace("q", "ɡ"))
        return list(dict.fromkeys(variants))

    # Latin / Arabizi / EN / FR rule-based fallback G2P
    s = norm
    for dig, ph in _ARABIZI_DIGITS.items():
        s = s.replace(dig, ph)
    replacements = [
        ("tion", "ʃən"), ("sh", "ʃ"), ("ch", "ʃ"), ("th", "θ"), ("ph", "f"),
        ("kh", "x"), ("gh", "ɣ"), ("ou", "u"), ("oo", "uː"), ("ee", "iː"),
        ("ck", "k"), ("qu", "k"), ("ain", "ɛ̃"), ("en", "ɑ̃"), ("an", "ɑ̃"),
        ("ng", "ŋ"), ("j", "ʒ"), ("y", "j"), ("c", "k"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = re.sub(r"[^a-zɑɛɪɔʊʌəʃʒθðħʕɣxɾʁŋˤː̃ʔɡ]", "", s)
    return [s] if s else [norm]


@dataclass(frozen=True)
class KeywordEntry:
    term: str
    language: str
    ipa_variants: tuple[str, ...]


def build_keyword_entries(
    languages: list[str] | None = None,
    custom_terms: list[str] | None = None,
) -> list[KeywordEntry]:
    """Build structured multilingual keyword entries with IPA variants for KWS."""
    langs = [l.lower() for l in (languages or ["en", "fr", "ar", "darija"])]
    seen: set[str] = set()
    entries: list[KeywordEntry] = []

    for lang in langs:
        for raw in PROFANITY_LEXICONS.get(lang, []):
            norm = normalize_multilingual_text(raw.strip())
            if not norm or norm in seen:
                continue
            seen.add(norm)
            ipas = text_to_ipa_variants(norm)
            if ipas:
                entries.append(KeywordEntry(term=norm, language=lang, ipa_variants=tuple(ipas)))

    for raw in custom_terms or []:
        norm = normalize_multilingual_text(raw.strip())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        ipas = text_to_ipa_variants(norm)
        if ipas:
            entries.append(KeywordEntry(term=norm, language="custom", ipa_variants=tuple(ipas)))

    return entries


def build_profanity_lexicon(
    languages: list[str] | None = None,
    custom_terms: list[str] | None = None,
    override_terms: list[str] | None = None,
) -> list[str]:
    if override_terms is not None:
        raw = override_terms
    else:
        langs = languages or ["en", "fr", "ar", "darija"]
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
    escaped = [re.escape(term) for term in lexicon]
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", flags=re.IGNORECASE | re.UNICODE)
