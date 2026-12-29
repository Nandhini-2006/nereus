"""Medical text cleaning preserving clinical abbreviations, dosages, and citations."""

from __future__ import annotations

import html
import re
import unicodedata

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_BOILERPLATE_PATTERNS = (
    re.compile(r"copyright\s*©?\s*\d{4}.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"all rights reserved\.?", re.IGNORECASE),
    re.compile(r"electronic address:\s*\S+@\S+", re.IGNORECASE),
    re.compile(r"conflict of interest statement:.*$", re.IGNORECASE | re.DOTALL),
)


def clean_medical_text(text: str) -> str:
    """Normalize Unicode/HTML/boilerplate while keeping medical units and symbols intact."""
    if not text:
        return ""
    out = html.unescape(text)
    out = _HTML_TAG_RE.sub(" ", out)
    out = unicodedata.normalize("NFKC", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = out.replace("\u00a0", " ").replace("\u200b", "")

    for pat in _BOILERPLATE_PATTERNS:
        out = pat.sub("", out)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in out.split("\n")]
    out = "\n".join(line for line in lines if line or True)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()
