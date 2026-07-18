"""Embedding backends. I use real sentence-transformers when available, and fall
back to a deterministic hashing embedder so the pipeline always runs (CI, no-GPU
clones). The fallback is weaker by design; it never touches the evaluation."""
from __future__ import annotations
import hashlib
import numpy as np


class HashingEmbedder:
    """Dependency-free deterministic embedder (char n-gram hashing -> L2-normalized).
    Not competitive with neural embeddings; guarantees the demo runs anywhere."""
    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts, batch_size: int = 32, show_progress_bar: bool = False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            toks = t.lower().split()
            grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = int(hashlib.md5(g.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Return (embedder, name). Falls back to HashingEmbedder if the neural
    model or its dependency isn't available."""
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_name)
        return m, model_name
    except Exception as e:  # noqa: BLE001
        print(f"[ragmini] sentence-transformers unavailable ({type(e).__name__}); "
              f"using HashingEmbedder fallback.")
        return HashingEmbedder(), "hashing-fallback-256d"
