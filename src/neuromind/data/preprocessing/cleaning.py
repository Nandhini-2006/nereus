"""Medical text cleaning preserving clinical abbreviations, dosages, and citations."""

from __future__ import annotations

import html
import re
import unicodedata

from neuromind.utils.security import scrub_pii

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_BOILERPLATE_PATTERNS = (
    re.compile(r"copyright\s*©?\s*\d{4}.*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"all rights reserved\.?", re.IGNORECASE),
    re.compile(r"electronic address:\s*\S+@\S+", re.IGNORECASE),
    re.compile(r"conflict of interest statement:.*$", re.IGNORECASE | re.DOTALL),
)


def clean_medical_text(text: str, redact_pii: bool = True) -> str:
    """Normalize Unicode/HTML/boilerplate and scrub PII while keeping clinical units intact."""
    if not text:
        return ""
    out = html.unescape(text)
    out = _HTML_TAG_RE.sub(" ", out)
    out = unicodedata.normalize("NFKC", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = out.replace("\u00a0", " ").replace("\u200b", "")

    for pat in _BOILERPLATE_PATTERNS:
        out = pat.sub("", out)
    if redact_pii:
        out = scrub_pii(out)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in out.split("\n")]
    out = "\n".join(line for line in lines if line or True)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out)
    return out.strip()
