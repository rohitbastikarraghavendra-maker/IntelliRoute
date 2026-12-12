"""Language codes supported by Sarvam AI and helpers for choosing a translation model.

Codes are BCP-47 as used by the Sarvam API (English plus 22 scheduled Indian languages).
"""

from __future__ import annotations

ENGLISH = "en-IN"

LANGUAGES: dict[str, str] = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "od-IN": "Odia",
    "pa-IN": "Punjabi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "as-IN": "Assamese",
    "brx-IN": "Bodo",
    "doi-IN": "Dogri",
    "kok-IN": "Konkani",
    "ks-IN": "Kashmiri",
    "mai-IN": "Maithili",
    "mni-IN": "Manipuri",
    "ne-IN": "Nepali",
    "sa-IN": "Sanskrit",
    "sat-IN": "Santali",
    "sd-IN": "Sindhi",
    "ur-IN": "Urdu",
}

# mayura:v1 covers these languages and supports more translation modes.
# sarvam-translate:v1 covers all 22 scheduled languages (formal mode only).
MAYURA_LANGUAGES = frozenset(
    {"en-IN", "hi-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}
)

MAYURA_MODEL = "mayura:v1"
SARVAM_TRANSLATE_MODEL = "sarvam-translate:v1"

# Maximum characters per translate request, per model.
TRANSLATE_CHAR_LIMITS = {MAYURA_MODEL: 1000, SARVAM_TRANSLATE_MODEL: 2000}


def language_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    return LANGUAGES.get(code, code)


def is_supported(code: str) -> bool:
    return code in LANGUAGES


def pick_translation_model(source: str, target: str) -> str:
    """Prefer mayura:v1 when both languages are covered by it, otherwise sarvam-translate:v1."""
    if source in MAYURA_LANGUAGES and target in MAYURA_LANGUAGES:
        return MAYURA_MODEL
    return SARVAM_TRANSLATE_MODEL
