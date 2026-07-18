"""Retrieval evaluation: Recall@k, MRR, and a 'hard negatives' probe.

Ground truth is a mapping from query -> set of relevant doc_ids. The eval scores
whether the retriever surfaces the right documents, and separately reports
performance on a hard-negative slice (queries whose lexical overlap points at a
WRONG document) — the failure mode that matters for knowledge-base retrieval."""
from __future__ import annotations


def recall_at_k(hits, relevant_ids, k):
    got = {h["meta"]["doc_id"] for h in hits[:k]}
    return len(got & relevant_ids) / max(1, len(relevant_ids))


def mrr(hits, relevant_ids):
    for h in hits:
        if h["meta"]["doc_id"] in relevant_ids:
            return 1.0 / h["rank"]
    return 0.0


def evaluate(pipeline, gold, k=5):
    """gold: list of {"query": str, "relevant": set[str], "hard": bool}."""
    rows = []
    for g in gold:
        hits = pipeline.retrieve(g["query"], k)
        rows.append({
            "query": g["query"],
            "hard": g.get("hard", False),
            "recall@k": recall_at_k(hits, set(g["relevant"]), k),
            "mrr": mrr(hits, set(g["relevant"])),
            "top_doc": hits[0]["meta"]["doc_id"] if hits else None,
        })
    def agg(subset):
        if not subset:
            return {"n": 0, "recall@k": float("nan"), "mrr": float("nan")}
        return {"n": len(subset),
                "recall@k": sum(r["recall@k"] for r in subset) / len(subset),
                "mrr": sum(r["mrr"] for r in subset) / len(subset)}
    return {"per_query": rows,
            "overall": agg(rows),
            "easy": agg([r for r in rows if not r["hard"]]),
            "hard": agg([r for r in rows if r["hard"]])}
