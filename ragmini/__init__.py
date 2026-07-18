from .pipeline import RAGPipeline, chunk_text
from .index import VectorIndex
from .embed import get_embedder, HashingEmbedder
from .eval import evaluate, recall_at_k, mrr
__version__ = "0.1.0"
__all__ = ["RAGPipeline", "chunk_text", "VectorIndex", "get_embedder",
           "HashingEmbedder", "evaluate", "recall_at_k", "mrr"]
