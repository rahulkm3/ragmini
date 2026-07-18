"""FAISS-backed vector index with cosine similarity (inner product on
L2-normalized vectors)."""
from __future__ import annotations
import numpy as np
import faiss


class VectorIndex:
    def __init__(self, embedder):
        self.embedder = embedder
        self._index = None
        self.chunks: list[str] = []
        self.meta: list[dict] = []

    def _embed(self, texts):
        v = np.asarray(self.embedder.encode(list(texts)), dtype="float32")
        faiss.normalize_L2(v)
        return v

    def add(self, chunks, meta=None):
        meta = meta or [{} for _ in chunks]
        vecs = self._embed(chunks)
        if self._index is None:
            self._index = faiss.IndexFlatIP(vecs.shape[1])
        self._index.add(vecs)
        self.chunks.extend(chunks)
        self.meta.extend(meta)
        return self

    def search(self, query: str, k: int = 5):
        q = self._embed([query])
        k = min(k, len(self.chunks))
        scores, idx = self._index.search(q, k)
        return [
            {"rank": r + 1, "score": float(scores[0][r]),
             "chunk": self.chunks[i], "meta": self.meta[i]}
            for r, i in enumerate(idx[0]) if i != -1
        ]
