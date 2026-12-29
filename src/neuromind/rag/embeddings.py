"""CPU-friendly embedding backend (SentenceTransformers + offline TF-IDF SVD fallback)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.rag.embeddings")


class TextEmbedder:
    """Generates L2-normalized dense vectors for FAISS retrieval.

    Uses `sentence-transformers` by default. If offline without a cached HF model and
    `fallback_tfidf=True`, transparently falls back to a local fitted TF-IDF + SVD
    embedder saved alongside the FAISS index so retrieval still works 100% locally.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        fallback_tfidf: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.fallback_tfidf = fallback_tfidf
        self.backend: str = "uninitialized"
        self._st_model = None
        self._tfidf: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def _try_load_st(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name, device=self.device)
            self.backend = f"sentence_transformers:{self.model_name}"
            return True
        except Exception as exc:
            logger.warning("SentenceTransformer '%s' unavailable (%s)", self.model_name, exc)
            return False

    def fit_and_encode(self, texts: list[str]) -> np.ndarray:
        if self._try_load_st() and self._st_model is not None:
            vecs = self._st_model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )
            return np.asarray(vecs, dtype=np.float32)

        if not self.fallback_tfidf:
            raise RuntimeError(f"Could not load embedding model '{self.model_name}' and fallback disabled.")

        logger.info("Using local offline TF-IDF (+SVD) embedding backend.")
        self._tfidf = TfidfVectorizer(max_features=8192, ngram_range=(1, 2), sublinear_tf=True)
        sparse = self._tfidf.fit_transform(texts)
        n_comp = min(256, max(2, sparse.shape[1] - 1), max(2, sparse.shape[0] - 1))
        if sparse.shape[1] > 4 and sparse.shape[0] > 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(sparse)
        else:
            dense = sparse.toarray()
        dense = normalize(dense, norm="l2") if self.normalize_embeddings else dense
        self.backend = "tfidf_svd_offline"
        return np.asarray(dense, dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "uninitialized":
            if not self._try_load_st():
                raise RuntimeError("Embedder is not initialized; load an index or call fit_and_encode().")
        if self._st_model is not None:
            vecs = self._st_model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )
            return np.asarray(vecs, dtype=np.float32)
        assert self._tfidf is not None
        sparse = self._tfidf.transform(texts)
        dense = self._svd.transform(sparse) if self._svd is not None else sparse.toarray()
        dense = normalize(dense, norm="l2") if self.normalize_embeddings else dense
        return np.asarray(dense, dtype=np.float32)

    def save_state(self, path: str | Path) -> None:
        state = {
            "backend": self.backend,
            "model_name": self.model_name,
            "normalize_embeddings": self.normalize_embeddings,
            "tfidf": self._tfidf,
            "svd": self._svd,
        }
        with Path(path).open("wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load_state(cls, path: str | Path, device: str = "cpu") -> TextEmbedder:
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        emb = cls(
            model_name=state["model_name"],
            device=device,
            normalize_embeddings=state["normalize_embeddings"],
        )
        emb.backend = state["backend"]
        if emb.backend.startswith("sentence_transformers:"):
            emb._try_load_st()
        else:
            emb._tfidf = state["tfidf"]
            emb._svd = state["svd"]
        return emb
