"""End-to-end retrieval pipeline: chunk -> embed -> index -> retrieve -> (optional) generate."""
from __future__ import annotations
import re
from .embed import get_embedder
from .index import VectorIndex


def chunk_text(text: str, max_words: int = 60, overlap: int = 15):
    """Sentence-aware chunking with word-overlap between adjacent chunks."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, cur = [], []
    for s in sents:
        cur.extend(s.split())
        if len(cur) >= max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]


class RAGPipeline:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        embedder, self.embedder_name = get_embedder(model_name)
        self.index = VectorIndex(embedder)

    def add_documents(self, docs):
        """docs: list of {"id": str, "text": str}."""
        for d in docs:
            chunks = chunk_text(d["text"])
            self.index.add(chunks, [{"doc_id": d["id"], "chunk_i": i}
                                    for i in range(len(chunks))])
        return self

    def retrieve(self, query, k=5):
        return self.index.search(query, k)

    def answer(self, query, k=5, generator=None):
        """Retrieve context. If a generator callable is supplied I call it with
        (query, contexts); otherwise I return the stitched context (extractive)."""
        hits = self.retrieve(query, k)
        context = "\n---\n".join(h["chunk"] for h in hits)
        if generator is None:
            return {"query": query, "answer": None, "contexts": hits,
                    "note": "no generator supplied; returning retrieved contexts (extractive RAG)"}
        return {"query": query, "answer": generator(query, hits), "contexts": hits}
