"""CPU-friendly embedding backend with pickle-free JSON+NPZ persistence.

Uses `sentence-transformers` by default. If offline without a cached HF model and
`fallback_tfidf=True`, fits a local TF-IDF (+TruncatedSVD) embedder and persists
its vocabulary, IDF weights, and SVD projection matrices safely as JSON + NPZ
(zero `pickle.load` arbitrary-code-execution risk).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.rag.embeddings")


class _SafeTfidfBackend:
    """Minimal pickle-free TF-IDF + optional SVD encoder reconstructed from JSON/NPZ."""

    def __init__(
        self,
        vocabulary: dict[str, int],
        idf: np.ndarray,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        svd_components: np.ndarray | None = None,
    ) -> None:
        self.vocabulary = vocabulary
        self.idf = idf.astype(np.float64)
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.svd_components = svd_components
        self._vectorizer = TfidfVectorizer(
            vocabulary=self.vocabulary,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
        )
        # Re-attach learned IDF matrix directly without fitting
        self._vectorizer.idf_ = self.idf
        self._vectorizer._tfidf._idf_diag = sp.diags(
            self.idf, offsets=0, shape=(len(self.idf), len(self.idf)), format="csr"
        )
        self._vectorizer._tfidf.n_features_in_ = len(self.idf)

    def transform(self, texts: list[str]) -> np.ndarray:
        # CountVectorizer.transform skips fit check when vocabulary is explicitly supplied
        counts = super(TfidfVectorizer, self._vectorizer).transform(texts)
        tfidf = self._vectorizer._tfidf.transform(counts)
        if self.svd_components is not None:
            return np.asarray(tfidf @ self.svd_components.T, dtype=np.float32)
        return np.asarray(tfidf.toarray(), dtype=np.float32)


class TextEmbedder:
    """Generates L2-normalized dense vectors for FAISS retrieval."""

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
        self._safe_tfidf: _SafeTfidfBackend | None = None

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

        logger.info("Using local offline TF-IDF (+SVD) embedding backend (pickle-free JSON+NPZ).")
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
        if self._safe_tfidf is not None:
            dense = self._safe_tfidf.transform(texts)
        else:
            assert self._tfidf is not None
            sparse = self._tfidf.transform(texts)
            dense = self._svd.transform(sparse) if self._svd is not None else sparse.toarray()
        dense = normalize(dense, norm="l2") if self.normalize_embeddings else dense
        return np.asarray(dense, dtype=np.float32)

    def save_state(self, directory_or_path: str | Path) -> Path:
        """Persist embedder safely as `embedder_meta.json` (+ `embedder_arrays.npz`)."""
        p = Path(directory_or_path)
        out_dir = p if p.suffix == "" else p.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        meta: dict = {
            "backend": self.backend,
            "model_name": self.model_name,
            "normalize_embeddings": self.normalize_embeddings,
            "format": "json_npz_v1",
        }
        if self._tfidf is not None:
            meta["vocabulary"] = {k: int(v) for k, v in self._tfidf.vocabulary_.items()}
            meta["ngram_range"] = list(self._tfidf.ngram_range)
            meta["sublinear_tf"] = bool(self._tfidf.sublinear_tf)
            arrays: dict[str, np.ndarray] = {"idf": np.asarray(self._tfidf.idf_, dtype=np.float64)}
            if self._svd is not None:
                arrays["svd_components"] = np.asarray(self._svd.components_, dtype=np.float32)
            np.savez_compressed(str(out_dir / "embedder_arrays.npz"), **arrays)

        meta_path = out_dir / "embedder_meta.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return meta_path

    @classmethod
    def load_state(cls, directory_or_path: str | Path, device: str = "cpu") -> TextEmbedder:
        """Load embedder safely from JSON + NPZ (`allow_pickle=False`)."""
        p = Path(directory_or_path)
        in_dir = p if p.is_dir() else p.parent
        meta_path = in_dir / "embedder_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Safe embedder metadata not found: {meta_path}. Rebuild index with scripts/08_build_rag_index.py."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        emb = cls(
            model_name=meta["model_name"],
            device=device,
            normalize_embeddings=bool(meta["normalize_embeddings"]),
        )
        emb.backend = meta["backend"]
        if emb.backend.startswith("sentence_transformers:"):
            emb._try_load_st()
        elif "vocabulary" in meta:
            npz_path = in_dir / "embedder_arrays.npz"
            with np.load(str(npz_path), allow_pickle=False) as data:
                idf = data["idf"]
                svd_comp = data["svd_components"] if "svd_components" in data.files else None
            emb._safe_tfidf = _SafeTfidfBackend(
                vocabulary={k: int(v) for k, v in meta["vocabulary"].items()},
                idf=idf,
                ngram_range=tuple(meta.get("ngram_range", [1, 2])),
                sublinear_tf=bool(meta.get("sublinear_tf", True)),
                svd_components=svd_comp,
            )
        return emb
