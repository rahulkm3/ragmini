"""End-to-end RAG demo: I index a corpus, retrieve, and evaluate retrieval quality
(including a hard-negatives slice). Run: python examples/demo.py"""
from ragmini import RAGPipeline, evaluate
from data.corpus import DOCS, GOLD

rag = RAGPipeline().add_documents(DOCS)
print(f"embedder: {rag.embedder_name}  |  {len(rag.index.chunks)} chunks from {len(DOCS)} docs\n")

q = "Why are onion prices so volatile in India?"
print(f"QUERY: {q}")
for h in rag.retrieve(q, k=3):
    print(f"  [{h['score']:.3f}] ({h['meta']['doc_id']}) {h['chunk'][:80]}...")

res = evaluate(rag, GOLD, k=3)
print("\n== Retrieval evaluation (k=3) ==")
for name in ("overall", "easy", "hard"):
    a = res[name]
    print(f"  {name:8s}  n={a['n']:2d}  Recall@3={a['recall@k']:.2f}  MRR={a['mrr']:.2f}")
print("\nThe easy/hard gap is the point: hard queries share surface words with the")
print("wrong document, so the gap measures how much the retriever relies on meaning")
print("vs. lexical overlap — the failure mode that matters for knowledge-base RAG.")
