"""FAISS dense vector store supporting exact IndexFlatIP and scalable IndexIVFFlat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np

from neuromind.schemas import ChunkRecord
from neuromind.utils.io_utils import read_json, read_jsonl, write_json, write_jsonl


class FaissVectorStore:
    """Persists FAISS index alongside chunk records and index metadata."""

    def __init__(self, index: faiss.Index, chunks: list[ChunkRecord], meta: dict[str, Any]) -> None:
        self.index = index
        self.chunks = chunks
        self.meta = meta

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        chunks: list[ChunkRecord],
        index_type: str = "flat_ip",
        nlist: int = 64,
        nprobe: int = 8,
        embedder_backend: str = "unknown",
    ) -> FaissVectorStore:
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        n, dim = vecs.shape
        if n != len(chunks):
            raise ValueError(f"Embedding count ({n}) != chunk count ({len(chunks)})")

        if index_type == "ivf_flat" and n >= max(nlist * 4, 256):
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vecs)
            index.nprobe = min(nprobe, nlist)
            actual_type = "ivf_flat"
        else:
            index = faiss.IndexFlatIP(dim)
            actual_type = "flat_ip"

        index.add(vecs)
        meta = {
            "num_vectors": int(n),
            "dim": int(dim),
            "index_type": actual_type,
            "embedder_backend": embedder_backend,
        }
        return cls(index=index, chunks=chunks, meta=meta)

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        k = min(max(1, top_k), len(self.chunks))
        scores, indices = self.index.search(q, k)
        results: list[tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append((int(idx), float(score)))
        return results

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        write_jsonl((c.to_dict() for c in self.chunks), out / "chunks.jsonl")
        write_json(self.meta, out / "meta.json")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> FaissVectorStore:
        d = Path(directory)
        index = faiss.read_index(str(d / "index.faiss"))
        chunks = [ChunkRecord.from_dict(r) for r in read_jsonl(d / "chunks.jsonl")]
        meta = read_json(d / "meta.json") if (d / "meta.json").exists() else {}
        return cls(index=index, chunks=chunks, meta=meta)
