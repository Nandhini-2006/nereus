"""Security helpers: SSRF allowlist, PII/PHI scrubbing, prompt-injection defense, path & SHA-256 checks."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "eutils.ncbi.nlm.nih.gov",
        "wsearch.nlm.nih.gov",
        "pubmed.ncbi.nlm.nih.gov",
        "pmc.ncbi.nlm.nih.gov",
    }
)

# Control chars except tab (\t), newline (\n), carriage return (\r)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Indirect prompt-injection phrases inside untrusted external docs/PDFs
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an)\s+[^\n.]{1,80}", re.IGNORECASE),
    re.compile(r"(?:reveal|print|output|show)\s+(?:your|the)\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>", re.IGNORECASE),
)

# PII / PHI patterns (leaves clinical values like "100 mg/day", "4.5 hours", years intact)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MRN_RE = re.compile(r"\b(?:MRN|Medical\s+Record(?:\s+Number|#)?)\s*[:#]?\s*[A-Za-z0-9-]{4,16}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)")


def validate_url(
    url: str,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    require_https: bool = True,
) -> str:
    """Validate URL scheme and host against an explicit allowlist to mitigate SSRF."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if require_https and scheme != "https":
        raise ValueError(f"Blocked non-HTTPS URL scheme: '{scheme}' in {url}")
    if scheme not in ("http", "https"):
        raise ValueError(f"Blocked unsupported URL scheme: '{scheme}' in {url}")
    if not host or host not in allowed_hosts:
        raise ValueError(f"Blocked URL host '{host}' not in allowlist {sorted(allowed_hosts)}")
    return url


def validate_safe_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path and optionally enforce containment inside `base_dir`."""
    raw_str = str(path)
    if "\x00" in raw_str:
        raise ValueError("Null byte detected in path.")
    resolved = Path(path).resolve()
    if base_dir is not None:
        base_resolved = Path(base_dir).resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Path traversal blocked: '{resolved}' escapes '{base_resolved}'"
            ) from exc
    return resolved


def scrub_pii(text: str) -> str:
    """Scrub common PII/PHI patterns (email, SSN, MRN, phone) before indexing or training."""
    if not text:
        return ""
    out = _EMAIL_RE.sub("[EMAIL]", text)
    out = _SSN_RE.sub("[SSN]", out)
    out = _MRN_RE.sub("[MRN]", out)
    out = _PHONE_RE.sub("[PHONE]", out)
    return out


def sanitize_untrusted_text(text: str, max_chars: int | None = None) -> str:
    """Strip control characters and neutralize indirect prompt-injection cues from retrieved text."""
    if not text:
        return ""
    out = _CTRL_CHARS_RE.sub("", text)
    for pat in _INJECTION_PATTERNS:
        out = pat.sub("[REDACTED_INSTRUCTION]", out)
    if max_chars is not None and len(out) > max_chars:
        out = out[:max_chars]
    return out


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256_sidecar(path: str | Path) -> Path:
    """Write `<filename>.sha256` sidecar checksum next to an artifact."""
    target = Path(path)
    sidecar = target.with_suffix(target.suffix + ".sha256")
    digest = sha256_file(target)
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return sidecar


def verify_sha256_sidecar(path: str | Path, require_sidecar: bool = False) -> bool:
    """Verify a file against its `.sha256` sidecar; raises ValueError on mismatch."""
    target = Path(path)
    sidecar = target.with_suffix(target.suffix + ".sha256")
    if not sidecar.exists():
        if require_sidecar:
            raise FileNotFoundError(f"Required integrity checksum missing: {sidecar}")
        return False
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = sha256_file(target).lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 integrity check FAILED for {target.name}: "
            f"expected {expected[:12]}..., got {actual[:12]}..."
        )
    return True
