"""rag-chunk-lab: sentence-aware text chunking for RAG pipelines."""

from .chunker import Chunk, chunk_text, estimate_tokens, split_sentences
from .pdf import chunk_pdf, extract_pdf_pages

__all__ = [
    "Chunk",
    "chunk_pdf",
    "chunk_text",
    "estimate_tokens",
    "extract_pdf_pages",
    "split_sentences",
]
__version__ = "0.1.0"
