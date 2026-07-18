import numpy as np
from ragmini import RAGPipeline, chunk_text, evaluate, HashingEmbedder
from data.corpus import DOCS, GOLD

def test_chunking_overlap():
    text = " ".join(f"word{i}." for i in range(200))
    chunks = chunk_text(text, max_words=60, overlap=15)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 80 for c in chunks)

def test_pipeline_indexes_and_retrieves():
    rag = RAGPipeline().add_documents(DOCS)
    assert len(rag.index.chunks) >= len(DOCS)
    hits = rag.retrieve("onion price volatility Lasalgaon", k=5)
    assert hits and hits[0]["score"] >= hits[-1]["score"]          # sorted by score
    # relevant doc surfaces within top-k on either embedding backend
    assert {h["meta"]["doc_id"] for h in hits} & {"onion_volatility", "mandi"}

def test_hashing_embedder_shape_and_norm():
    e = HashingEmbedder(dim=128)
    v = e.encode(["hello world", "foo bar baz"])
    assert v.shape == (2, 128)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)

def test_eval_reports_slices_and_reasonable_scores():
    rag = RAGPipeline().add_documents(DOCS)
    res = evaluate(rag, GOLD, k=3)
    assert res["overall"]["n"] == len(GOLD)
    assert res["easy"]["n"] + res["hard"]["n"] == len(GOLD)
    assert res["overall"]["recall@k"] > 0.5      # retrieval clearly works

def test_answer_extractive_without_generator():
    rag = RAGPipeline().add_documents(DOCS)
    out = rag.answer("What is MSP for wheat?", k=2)
    assert out["answer"] is None and len(out["contexts"]) == 2
