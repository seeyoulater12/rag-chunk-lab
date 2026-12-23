"""Optional PDF page extraction and chunking (requires ``rag-chunk-lab[pdf]``)."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

from .chunker import Chunk, chunk_text

_INSTALL_MSG = (
    "PDF support requires pypdf. "
    "Install it with: pip install 'rag-chunk-lab[pdf]'"
)


def extract_pdf_pages(path: str | Path) -> list[tuple[int, str]]:
    """Extract text page by page from a PDF as 1-indexed ``(page_num, text)`` pairs."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc

    reader = PdfReader(str(path))
    return [
        (page_num, page.extract_text() or "")
        for page_num, page in enumerate(reader.pages, start=1)
    ]


def chunk_pdf(
    path: str | Path,
    source: str | None = None,
    size: int = 1000,
    overlap: int = 150,
) -> list[Chunk]:
    """Extract a PDF page by page and chunk each page with its 1-based page number.

    Emits a ``UserWarning`` if the PDF or any of its pages contain no
    extractable text (for example, scanned or image-only PDFs).
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    pdf_path = Path(path)
    label = str(path) if source is None else source
    pages = extract_pdf_pages(pdf_path)

    empty_pages = [page_num for page_num, text in pages if not text.strip()]
    if not pages or len(empty_pages) == len(pages):
        warnings.warn(
            f"{label}: no extractable text found (possibly a scanned or image-only PDF)",
            UserWarning,
            stacklevel=2,
        )
        return []
    if empty_pages:
        page_list = ", ".join(str(p) for p in empty_pages)
        warnings.warn(
            f"{label}: no extractable text on page(s) {page_list} "
            "(possibly scanned or image-only)",
            UserWarning,
            stacklevel=2,
        )

    joined = "\n\n".join(
        text.replace("\r\n", "\n").replace("\r", "\n") for _, text in pages
    )
    doc_hash = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]

    chunks: list[Chunk] = []
    for page_num, text in pages:
        if not text.strip():
            continue
        chunks.extend(
            chunk_text(
                text,
                source=label,
                size=size,
                overlap=overlap,
                page=page_num,
                start_index=len(chunks),
                doc_hash=doc_hash,
            )
        )
    return chunks
