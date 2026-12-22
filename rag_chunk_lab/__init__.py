"""rag-chunk-lab: sentence-aware text chunking for RAG pipelines."""

from .chunker import Chunk, chunk_text, estimate_tokens, split_sentences

__all__ = ["Chunk", "chunk_text", "estimate_tokens", "split_sentences"]
__version__ = "0.1.0"
