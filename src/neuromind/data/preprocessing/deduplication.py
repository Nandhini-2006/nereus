"""Accurate, fast, low-RAM exact + 128-permutation NumPy MinHash/LSH deduplication.

Fixes the under-recall bug of the earlier 8-permutation/64-bucket-cap implementation:
- 128 universal hash permutations (uint32 vectorized in NumPy)
- 32 bands × 4 rows per band (high recall for Jaccard >= 0.70; ~99.9%+ at 0.85)
- No artificial bucket-size truncation that silently drops cluster members
- Exact Jaccard verification over the 128-element MinHash signature before dropping
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict

import numpy as np

from neuromind.schemas import DocumentRecord
from neuromind.utils.io_utils import sha256_text

_WORD_RE = re.compile(r"[a-z0-9]+")
_NUM_PERM = 128
_BANDS = 32
_ROWS = 4  # _BANDS * _ROWS == _NUM_PERM
_PRIME = np.uint64(4294967311)  # smallest prime > 2^32
_MASK32 = np.uint64(0xFFFFFFFF)

# Deterministic odd coefficients for universal hashing: h_i(x) = ((a_i * x + b_i) % P) & 0xFFFFFFFF
_RNG = np.random.default_rng(42)
_COEFF_A = _RNG.integers(1, int(_PRIME) - 1, size=_NUM_PERM, dtype=np.uint64)
_COEFF_B = _RNG.integers(0, int(_PRIME) - 1, size=_NUM_PERM, dtype=np.uint64)


def _shingle_hashes(text: str, k: int = 5) -> np.ndarray:
    """Hash word k-grams of normalized text into unique uint32 values via C-speed CRC32."""
    tokens = _WORD_RE.findall(text.lower())
    n_tokens = len(tokens)
    if n_tokens == 0:
        return np.empty(0, dtype=np.uint64)
    if n_tokens < k:
        h = zlib.crc32(" ".join(tokens).encode("utf-8")) & 0xFFFFFFFF
        return np.array([h], dtype=np.uint64)

    vals = {
        zlib.crc32(" ".join(tokens[i : i + k]).encode("utf-8")) & 0xFFFFFFFF
        for i in range(n_tokens - k + 1)
    }
    return np.fromiter(vals, dtype=np.uint64, count=len(vals))


def _minhash_signature(shingles: np.ndarray) -> np.ndarray:
    """Compute a 128-element uint32 MinHash signature via vectorized NumPy math."""
    if shingles.size == 0:
        return np.empty(0, dtype=np.uint32)
    # Process in chunks if a full-text document has thousands of shingles to bound temp RAM
    mins = np.full(_NUM_PERM, 0xFFFFFFFF, dtype=np.uint64)
    chunk_size = 512
    for start in range(0, shingles.size, chunk_size):
        s = shingles[start : start + chunk_size, None]  # (C, 1)
        hashed = ((s * _COEFF_A[None, :] + _COEFF_B[None, :]) % _PRIME) & _MASK32
        chunk_min = hashed.min(axis=0)
        np.minimum(mins, chunk_min, out=mins)
    return mins.astype(np.uint32)


def _sig_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def deduplicate_documents(
    docs: list[DocumentRecord],
    jaccard_threshold: float = 0.85,
) -> tuple[list[DocumentRecord], int]:
    """Remove exact (PMID/PMCID/SHA-256) and near-duplicate docs using 128-perm MinHash/LSH."""
    seen_hashes: set[str] = set()
    seen_pmids: set[str] = set()
    seen_pmcids: set[str] = set()

    kept_sigs: list[np.ndarray] = []
    kept_counts: list[int] = []
    # 32 bands × 4-row bytes key -> list of kept doc indices (no 64-entry truncation cap)
    buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(_BANDS)]
    unique_docs: list[DocumentRecord] = []
    dropped = 0

    for doc in docs:
        # Fast-path ID deduplication before hashing text
        if doc.pmid and doc.pmid in seen_pmids:
            dropped += 1
            continue
        if doc.pmcid and doc.pmcid in seen_pmcids:
            dropped += 1
            continue

        norm = " ".join(doc.text.lower().split())
        digest = sha256_text(norm)
        doc.content_hash = digest
        if digest in seen_hashes:
            dropped += 1
            continue

        shingles = _shingle_hashes(norm, k=5)
        n_sh = int(shingles.size)
        is_dup = False
        sig = _minhash_signature(shingles)
        band_keys: list[bytes] = []

        if sig.size == _NUM_PERM:
            for b in range(_BANDS):
                start = b * _ROWS
                band_keys.append(sig[start : start + _ROWS].tobytes())

            if n_sh >= 10:
                candidates: set[int] = set()
                for b, key in enumerate(band_keys):
                    hit = buckets[b].get(key)
                    if hit:
                        candidates.update(hit)
                for cand_idx in candidates:
                    prev_n = kept_counts[cand_idx]
                    if abs(prev_n - n_sh) / max(prev_n, n_sh, 1) > 0.40:
                        continue
                    if _sig_similarity(sig, kept_sigs[cand_idx]) >= jaccard_threshold:
                        is_dup = True
                        break

        if is_dup:
            dropped += 1
            continue

        new_idx = len(kept_sigs)
        seen_hashes.add(digest)
        if doc.pmid:
            seen_pmids.add(doc.pmid)
        if doc.pmcid:
            seen_pmcids.add(doc.pmcid)
        kept_sigs.append(sig)
        kept_counts.append(n_sh)
        for b, key in enumerate(band_keys):
            buckets[b][key].append(new_idx)
        unique_docs.append(doc)

    return unique_docs, dropped
