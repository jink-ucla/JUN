"""Formatting-only report normalization used for benchmark text hashes."""

from __future__ import annotations

import hashlib
import re
import unicodedata


_SPACE = re.compile(r"\s+")
_PUNCT_SPACE = re.compile(r"\s+([,.;:!?])")


def normalize_report(text: str) -> str:
    """Normalize only formatting; preserve clinical negation and wording."""

    text = unicodedata.normalize("NFKC", text).replace("\x00", " ")
    text = _SPACE.sub(" ", text).strip()
    return _PUNCT_SPACE.sub(r"\1", text)


def report_sha256(text: str) -> str:
    return hashlib.sha256(normalize_report(text).encode("utf-8")).hexdigest()
