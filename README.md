# ragmini

A small, **honest** Retrieval-Augmented Generation (RAG) pipeline with a
retrieval-**evaluation** harness. Built to demonstrate the parts of RAG that
actually decide quality — chunking, embedding, vector search, and *measuring
retrieval* — including the failure mode that matters most for knowledge bases:
queries whose surface words point at the wrong document.

Author: Rahul Kumar Mandal · [causalscreen](https://github.com/rahulkm3/causalscreen) · [SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7135078)

## What's here

- **`RAGPipeline`** — sentence-aware chunking (with overlap) → embedding → FAISS
  cosine index → top-k retrieval → optional generation hook (bring your own LLM).
- **Embedding backends** — `sentence-transformers/all-MiniLM-L6-v2` when installed;
  a dependency-free deterministic **HashingEmbedder** fallback so the demo runs
  anywhere (CI, no-GPU clone) with no downloads.
- **`evaluate`** — Recall@k, MRR, and an **easy vs. hard-negatives** split. Hard
  queries share vocabulary with an *incorrect* document, so the easy/hard gap
  measures how much the retriever relies on *meaning* vs. lexical overlap.
- **Corpus** — a self-contained Indian agri-economy knowledge base (MSP, monsoon,
  mandis, NCDEX, export bans…), tying to the author's [Trikaal](https://github.com/rahulkm3/trikaal) project.

## Results — the harness measures what actually matters

Two backends, same eval set (k=3). The **hard** slice holds queries whose surface
words point at the *wrong* document.

**Dependency-free hashing fallback** (`examples/demo.py`, zero heavy deps):

| slice | n | Recall@3 | MRR |
|---|---|---|---|
| overall | 8 | 0.88 | 0.67 |
| easy | 6 | 1.00 | 0.72 |
| hard (lexical-bait) | 2 | **0.50** | 0.50 |

**Neural embeddings** (`all-MiniLM-L6-v2`, `notebooks/ragmini_walkthrough.ipynb`):

| slice | n | Recall@3 | MRR |
|---|---|---|---|
| overall | 8 | 0.94 | 1.00 |
| easy | 6 | 0.92 | 1.00 |
| hard (lexical-bait) | 2 | **1.00** | 1.00 |

**The headline is the hard slice: 0.50 → 1.00.** Lexical retrieval breaks exactly
where a query's words match the wrong document; semantic embeddings close that
gap completely. This delta — invisible in the overall average — is the whole
point of the harness: *measure the failure slice, not the mean.* That is the
discipline a production knowledge-base retriever is built on.

## Use

```bash
pip install -e .            # core (numpy + faiss); add [neural] for real embeddings
python examples/demo.py
pytest tests/
```

```python
from ragmini import RAGPipeline, evaluate
rag = RAGPipeline().add_documents([{"id": "d1", "text": "..."}])
hits = rag.retrieve("my question", k=5)             # [{score, chunk, meta}, ...]
res  = rag.answer("my question", generator=my_llm)  # plug any LLM callable
report = evaluate(rag, gold_set, k=5)               # Recall@k / MRR / easy vs hard
```

For real neural embeddings and a walk-through, see
`notebooks/ragmini_walkthrough.ipynb` (Colab-ready).

## Design notes (the honest part)

- **Retrieval is evaluated, not assumed.** Most RAG demos stop at "it returns
  something." This one scores whether the *right* documents come back, and isolates
  the hard-negative slice where retrieval quietly fails.
- **Graceful degradation** is a feature: the pipeline runs with zero heavy
  dependencies, then upgrades to neural embeddings when available — the fallback
  numbers above are a *floor*, not the ceiling.

## License
MIT
