"""Prompt preprocessing: Unicode normalisation, control-character removal, whitespace cleanup, length cap."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_SPACE = re.compile(r"[ \t ]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


@dataclass
class PreprocessResult:
    text: str
    original_length: int
    truncated: bool = False
    warnings: list[str] = field(default_factory=list)


def preprocess(text: str, max_chars: int = 4000) -> PreprocessResult:
    if text is None:
        raise ValueError("Prompt is empty.")

    original_length = len(text)
    # NFC keeps Indic scripts intact while unifying equivalent code-point sequences.
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS.sub("", cleaned)
    cleaned = "\n".join(_INLINE_SPACE.sub(" ", line).strip() for line in cleaned.split("\n"))
    cleaned = _MANY_NEWLINES.sub("\n\n", cleaned).strip()

    if not cleaned:
        raise ValueError("Prompt is empty.")

    result = PreprocessResult(text=cleaned, original_length=original_length)
    if len(cleaned) > max_chars:
        result.text = cleaned[:max_chars].rstrip()
        result.truncated = True
        result.warnings.append(f"Prompt was longer than {max_chars} characters and was truncated.")
    return result
