from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Curated multilingual profanity lexicons (user-editable via Settings / API).
# Covers English, French, Modern Standard Arabic (MSA), and Algerian Darija
# (informed by DziriOFN & Algerian colloquial Arabic/Arabizi/French code-switching).
PROFANITY_LEXICONS: dict[str, list[str]] = {
    "en": [
        "fuck", "fucking", "fucked", "fucker", "fuckers", "fuckin", "fucks",
        "motherfucker", "motherfucking", "motherfuckers", "dumbass", "jackass", "smartass",
        "shit", "shitting", "shitty", "shits", "bullshit", "horseshit", "dipshit", "shithead",
        "bitch", "bitches", "bitching", "bitchy", "son of a bitch",
        "bastard", "bastards", "asshole", "assholes", "arsehole", "dickhead", "dickheads", "dick", "dicks",
        "cunt", "cunts", "cock", "cocks", "cocksucker", "pussy", "pussies",
        "whore", "whores", "slut", "sluts", "skank", "twat", "wanker", "prick", "douchebag",
        "pissed", "piss off", "damn", "goddamn", "goddamnit", "crap", "wtf", "stfu",
        # Lawful synthetic verification tokens
        "fudgecracker", "bleepword",
    ],
    "fr": [
        "putain", "pute", "putes", "fils de pute", "fdp",
        "merde", "merdes", "merdique", "emmerder", "emmerde",
        "bordel", "connard", "connards", "connasse", "connasses",
        "salope", "salopes", "salopard", "salopards",
        "encule", "enculer", "enculee", "encules", "enculeur",
        "batard", "batarde", "batards", "foutre", "fous", "va te faire foutre",
        "nique", "niquer", "nique ta mere", "ntm", "va te faire enculer",
        "ta gueule", "ferme ta gueule", "tg", "couille", "couilles", "casse-couilles",
        "bite", "bites", "chatte", "cul", "trou du cul", "trouduc",
        "enfoire", "enfoiree", "enfoires", "petasse", "petasses",
        "pouffiasse", "grognasse", "garce", "branleur", "branleuse", "branler",
        "chiant", "chiante", "chier", "faire chier", "con", "conne", "connards",
    ],
    "ar": [
        # Normalized Modern Standard Arabic forms (alef/taa/yaa normalized, no tashkeel)
        "كس", "كسمك", "كس امك", "كس اختك", "كس ابوك",
        "زب", "زبي", "زبك", "زبه", "شرموط", "شرموطه", "شراميط",
        "قحبه", "قحاب", "قحيب", "منيوك", "منيوكه", "متناك", "متناكه",
        "خول", "خولات", "عرص", "معرص", "ديوث", "قواد", "قواده",
        "ابن الكلب", "ابن الشرموطه", "ابن القحبه", "ابن العرص", "ابن الحرام", "ولاد الحرام",
        "يلعن", "يلعن ابوك", "يلعن امك", "يلعن دينك", "يلعن ربك", "يلعن شرفك",
        "طيز", "طيزك", "طيزي", "نيك", "ينيك", "انيك", "تنيك", "نيكني", "تناك", "متناكين",
        "كل زق", "زق", "خرا", "خراي", "تفو", "عاهر", "عاهره", "عاهرات", "داعر", "داعره",
        "مخنث", "لوطي", "سافل", "حقير", "لعنه",
    ],
    "darija": [
        # Algerian Darija — Arabic script (with ق/ڨ, regional Algiers/Oran/Constantine/East/West forms)
        "زبي", "زب", "زبك", "زبه", "زبيك", "زك", "زكي", "زكك", "زكه", "زكوك",
        "نيك", "ننيك", "ينيك", "تنيك", "نيكمك", "نيك مك", "نيك امك", "نيك يماك", "نيك ختك", "نيك اختك",
        "نيك باباك", "نيك جدك", "نيك دينك", "نيك ربك", "مناك", "منيوك", "متناك", "نكح", "ينكح",
        "قحبه", "قحاب", "ڨحبه", "كحبه", "ولد القحبه", "بنت القحبه", "ولاد القحاب", "يا القحبه",
        "شرموطه", "شرموط", "شراميط", "قواد", "قواده", "ڨواد", "مقود", "مقوده", "مڨود", "مڨوده",
        "قود", "تقود", "تڨود", "روح تقود", "روح تڨود", "سير تقود", "يتقود", "تتقود",
        "عطاي", "عطايه", "عطايين", "العطاي", "يا العطاي", "نقش", "نقشه", "نقوشه", "نڨش",
        "طحان", "طحانه", "طحانين", "الطحان", "يا الطحان", "ديوث", "ميبون", "بيدالي", "زامل", "زوامل",
        "ينعل بوك", "نعل بوك", "ينعل باباك", "نعل باباك", "ينعل يماك", "نعل يماك",
        "ينعل جدك", "نعل جدك", "ينعل دين", "نعل دين", "ينعل دينك", "نعل دينك", "ينعل ربك", "نعل ربك",
        "يلعن بوك", "يلعن يماك", "يلعن جدك", "يلعن دينك", "ديرها في زكك",
        "خرا", "خريه", "خرايه", "خراي", "يخرا", "تخرا", "سوه", "سوتك", "سوتي", "سوته",
        "ترمه", "ترمتك", "ترمتي", "طيز", "طيزك", "كسمك", "كس امك", "بزول", "بزازل",
        "حاشون", "حشون", "حشون يماك", "حشون مك", "طبون", "طبون مك", "طبون يماك", "قلوه", "قلاوي", "ڨلاوي",
        "رخيس", "رخيص", "موسخ", "ولد الحرام", "بنت الحرام", "ولاد الحرام",
        # Algerian Darija — Arabizi / Latin & Franco-Algerian code-switched forms
        "zebi", "zbi", "zebbi", "zeb", "zebek", "zek", "zekek", "zeki", "zok", "zokok",
        "nik", "nique", "nikmok", "nik mok", "nik omek", "nik yemak", "nik yemmak", "nik khtek", "nik babak", "nik dinek",
        "menyouk", "manyouk", "metnak",
        "kahba", "9ahba", "9a7ba", "ka7ba", "gahba", "9hab", "khab",
        "weld lkahba", "weld l9ahba", "weld l9a7ba", "bent lkahba", "bent l9a7ba", "wled l9hab",
        "sharmouta", "chermouta", "charmouta", "chramit",
        "atay", "3atay", "attay", "3attay", "3ataya", "ataya", "3atayin",
        "m9awed", "mkawed", "mgawed", "m9awda", "mkawda", "9awed", "t9awed", "tkawed", "tgawed", "roh t9awed", "rouh t9awed", "rouh tkawed",
        "9awad", "kawad", "gawad", "9awada",
        "na3el bouk", "n3al bouk", "yn3al bouk", "yen3al bouk", "na3el babak", "yn3al babak",
        "na3el yemak", "yn3al yemak", "na3el jedek", "yn3al jedek", "na3el din", "yn3al din", "na3el dinek", "yn3al dinek", "na3el rabek", "yn3al rabek",
        "khra", "kharya", "khraya", "khray", "yekhra",
        "terma", "termtek", "souwa", "sowa", "sowtek", "na9ch", "nakch", "n9oucha",
        "tahan", "ta7an", "ta7ana", "tahana", "zamel", "zwamel",
        "hachoun", "7achoun", "7achoun yemak", "taboun", "taboun mok", "taboun yemak",
        "9alwa", "9lawi", "klawi", "glawi", "kosomak", "koss", "weld lahram", "weld l7ram", "wled l7ram",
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
    "زك": ["zəkk", "zək", "zʊk"],
    "عطاي": ["ʕatˤtˤaːj", "ʕattaj"],
    "مقود": ["mqawwəd", "mɡawwəd", "mkawəd"],
    "تقود": ["tqawwəd", "tɡawwəd"],
    "قواد": ["qawwaːd", "ɡawwaːd"],
    "ينعل بوك": ["janʕalbuːk", "jənʕalbuk"],
    "نعل بوك": ["naʕalbuːk", "nʕalbuk"],
    "ينعل يماك": ["janʕaljəmmaːk", "jənʕaljemak"],
    "ينعل دينك": ["janʕaldiːnək", "jənʕaldinək"],
    "خرا": ["xra", "xara"],
    "ترمه": ["tərma", "tarma"],
    "سوه": ["suːwa", "səwwa"],
    "نقش": ["naqʃ", "nəqʃ", "naɡʃ"],
    "طحان": ["tˤaħħaːn", "taħan"],
    "حشون": ["ħaʃuːn", "ħaʃʃuːn"],
    "طبون": ["tˤabbuːn", "tabuːn"],
    "قلاوي": ["qlaːwi", "ɡlaːwi"],
    "زامل": ["zaːməl", "zamil"],
    "zebi": ["zəbbi", "zbi"],
    "zbi": ["zbi", "zəbbi"],
    "nik": ["niːk", "nik"],
    "nikmok": ["nikmʊk", "nikmɔk"],
    "kahba": ["qaħba", "kaħba", "ɡaħba"],
    "m9awed": ["mqawwəd", "mɡawwəd"],
    "t9awed": ["tqawwəd", "tɡawwəd"],
    "na3el bouk": ["naʕalbuːk", "nʕalbuk"],
    "khra": ["xra", "xara"],
    "7achoun": ["ħaʃuːn", "ħaʃʃuːn"],
    "taboun": ["tˤabbuːn", "tabuːn"],
    "9lawi": ["qlaːwi", "ɡlaːwi"],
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
    allowed_terms: list[str] | None = None,
) -> list[KeywordEntry]:
    """Build structured multilingual keyword entries with IPA variants for KWS."""
    langs = [l.lower() for l in (languages or ["en", "fr", "ar", "darija"])]
    allowed_norm = {normalize_multilingual_text(t.strip()) for t in (allowed_terms or []) if t and t.strip()}
    seen: set[str] = set()
    entries: list[KeywordEntry] = []

    for lang in langs:
        for raw in PROFANITY_LEXICONS.get(lang, []):
            norm = normalize_multilingual_text(raw.strip())
            if not norm or norm in seen or norm in allowed_norm:
                continue
            seen.add(norm)
            ipas = text_to_ipa_variants(norm)
            if ipas:
                entries.append(KeywordEntry(term=norm, language=lang, ipa_variants=tuple(ipas)))

    for raw in custom_terms or []:
        norm = normalize_multilingual_text(raw.strip())
        if not norm or norm in seen or norm in allowed_norm:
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
    allowed_terms: list[str] | None = None,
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

    allowed_norm = {normalize_multilingual_text(t.strip()) for t in (allowed_terms or []) if t and t.strip()}
    normalized = {
        normalize_multilingual_text(t.strip())
        for t in raw
        if t and t.strip()
    } - allowed_norm
    return sorted(normalized, key=len, reverse=True)


def compile_profanity_regex(lexicon: list[str]) -> re.Pattern[str] | None:
    if not lexicon:
        return None
    escaped = [re.escape(term) for term in lexicon]
    return re.compile(r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)", flags=re.IGNORECASE | re.UNICODE)
