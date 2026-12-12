"""Language detection and translation to and from English.

Detection order (when the user picks "auto"):
  1. Text in a non-Latin Indian script: ask Sarvam text-lid, fall back to a Unicode-script heuristic.
  2. Latin-script text that clearly reads as English: treat as English without an API call.
  3. Other Latin-script text (possibly romanised Hindi etc.): ask Sarvam text-lid,
     fall back to English when Sarvam is unavailable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from intelliroute.languages import (
    ENGLISH,
    TRANSLATE_CHAR_LIMITS,
    is_supported,
    language_name,
    pick_translation_model,
)
from intelliroute.services.sarvam import SarvamClient, SarvamError, SarvamNotConfiguredError

# Unicode block -> most likely language. Devanagari is shared by Hindi, Marathi, Nepali, etc.;
# the heuristic picks Hindi, and Sarvam text-lid refines it when available.
_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "hi-IN"),  # Devanagari
    (0x0980, 0x09FF, "bn-IN"),  # Bengali / Assamese
    (0x0A00, 0x0A7F, "pa-IN"),  # Gurmukhi
    (0x0A80, 0x0AFF, "gu-IN"),  # Gujarati
    (0x0B00, 0x0B7F, "od-IN"),  # Odia
    (0x0B80, 0x0BFF, "ta-IN"),  # Tamil
    (0x0C00, 0x0C7F, "te-IN"),  # Telugu
    (0x0C80, 0x0CFF, "kn-IN"),  # Kannada
    (0x0D00, 0x0D7F, "ml-IN"),  # Malayalam
    (0x0600, 0x06FF, "ur-IN"),  # Arabic script (Urdu, Kashmiri, Sindhi)
    (0x1C50, 0x1C7F, "sat-IN"),  # Ol Chiki (Santali)
    (0xABC0, 0xABFF, "mni-IN"),  # Meetei Mayek (Manipuri)
]

_ENGLISH_MARKERS = frozenset(
    """a an the is are was were be been am do does did have has had i you he she it we they me my
    your our their this that these those what which who whom whose when where why how can could
    should would will shall may might must of in on at to for from with by about as into and or but
    not no if then than so please tell give write explain list show find make me us all any some
    there here between difference""".split()
)

# Frequent words in romanised Hindi/Kannada/Tamil etc. If present, do not assume English.
_ROMANISED_INDIC_MARKERS = frozenset(
    """hai hain kya kaise kaisa kyun kyon mujhe mera meri tum aap hum nahi nahin kar karo karna
    batao bata samjhao chahiye kaun kahan aur bhi yeh woh ye wo hota hoti tha thi raha rahe
    enu yenu hegide maadi illa ide nanna ninna eppadi enna illai naan ungal""".split()
)

_WORD = re.compile(r"[A-Za-z']+")


def script_language(text: str) -> str | None:
    """Return the language suggested by the dominant non-Latin Indian script, or None if Latin only."""
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for start, end, code in _SCRIPT_RANGES:
            if start <= cp <= end:
                counts[code] = counts.get(code, 0) + 1
                break
    if not counts:
        return None
    return max(counts, key=counts.get)


def looks_english(text: str) -> bool:
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return True  # digits/symbols only: nothing to translate
    if any(w in _ROMANISED_INDIC_MARKERS for w in words):
        return False
    hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    return hits / len(words) >= 0.15 or (len(words) <= 4 and hits >= 1)


def chunk_text(text: str, limit: int) -> list[str]:
    """Split text into chunks of at most `limit` characters, preferring sentence boundaries."""
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?।॥\n])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > limit:  # a single very long sentence: split on whitespace
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= limit:
            current = candidate
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return [c for c in chunks if c]


@dataclass
class Detection:
    language_code: str
    method: str  # user | sarvam-lid | script-heuristic | english-heuristic | default
    script_code: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Translation:
    text: str
    source_language: str
    target_language: str
    translated: bool
    model: str | None = None
    chunks: int = 0


class LanguageService:
    def __init__(self, client: SarvamClient):
        self.client = client

    def detect(self, text: str, hint: str = "auto") -> Detection:
        if hint and hint != "auto":
            if not is_supported(hint):
                raise ValueError(f"Unsupported language code: {hint}")
            return Detection(hint, "user")

        script_guess = script_language(text)
        if script_guess is None and looks_english(text):
            return Detection(ENGLISH, "english-heuristic")

        if self.client.configured:
            try:
                code, script = self.client.identify_language(text)
                if code and is_supported(code):
                    return Detection(code, "sarvam-lid", script_code=script)
            except SarvamError as exc:
                fallback = script_guess or ENGLISH
                return Detection(fallback, "script-heuristic" if script_guess else "default",
                                 warnings=[f"Language identification failed, assumed "
                                           f"{language_name(fallback)}: {exc}"])

        if script_guess:
            return Detection(script_guess, "script-heuristic")
        return Detection(ENGLISH, "default",
                         warnings=["Could not confirm the language without a Sarvam key; treated as English."])

    def _translate(self, text: str, source: str, target: str) -> Translation:
        model = pick_translation_model(source, target)
        pieces = chunk_text(text, TRANSLATE_CHAR_LIMITS[model])
        translated = [self.client.translate(p, source=source, target=target, model=model)[0] for p in pieces]
        return Translation(text=" ".join(translated).strip(), source_language=source, target_language=target,
                           translated=True, model=model, chunks=len(pieces))

    def to_english(self, text: str, source: str) -> Translation:
        if source == ENGLISH:
            return Translation(text=text, source_language=source, target_language=ENGLISH, translated=False)
        if not self.client.configured:
            raise SarvamNotConfiguredError(
                f"The prompt looks like {language_name(source)}, but SARVAM_API_KEY is not set, "
                "so it cannot be translated to English."
            )
        return self._translate(text, source, ENGLISH)

    def from_english(self, text: str, target: str) -> Translation:
        if not is_supported(target):
            raise ValueError(f"Unsupported language code: {target}")
        if target == ENGLISH:
            return Translation(text=text, source_language=ENGLISH, target_language=target, translated=False)
        return self._translate(text, ENGLISH, target)
