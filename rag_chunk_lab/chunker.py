"""Sentence-aware chunking for retrieval-augmented generation (RAG).

Pure standard library. Splits text or Markdown into overlapping chunks
that respect sentence boundaries where possible, so embeddings get
coherent passages instead of fragments cut mid-sentence.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

# Sentence end: ., !, ? or ... optionally followed by closing quotes/brackets,
# then whitespace and a likely sentence start (capital, digit, quote, bracket).
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])['\")\]]*\s+(?=[A-Z0-9\"'(\[])"
)
# Common abbreviations that should not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "fig", "no", "vol", "pp", "approx", "dept", "est",
}
_WORD_RE = re.compile(r"\S+")


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    char_count: int
    est_tokens: int
    chunk_id: str = ""
    doc_hash: str = ""
    page: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["page"] is None:
            del data["page"]
        return data


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token, at least 1 for text."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping Markdown headings/paragraphs intact."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    sentences: list[str] = []
    # Fenced code blocks are atomic: never sentence-split inside them.
    parts = re.split(r"(```.*?```)", text.strip(), flags=re.DOTALL)
    blocks: list[str] = []
    for part in parts:
        if part.startswith("```"):
            blocks.append(part)
        else:
            blocks.extend(re.split(r"\n\s*\n", part))
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith(("#", "```", "|")) or "\n" in block and all(
            line.lstrip().startswith(("#", "-", "*", ">", "|")) or not line.strip()
            for line in block.splitlines()
        ):
            sentences.append(block)
            continue
        flat = re.sub(r"\s+", " ", block)
        start = 0
        for match in _SENTENCE_RE.finditer(flat):
            before = flat[start:match.start()].strip()
            last_word = before.rstrip(".!?'\")]").rsplit(" ", 1)[-1].lower()
            if last_word in _ABBREVIATIONS:
                continue
            sentences.append(before.strip())
            start = match.end()
        tail = flat[start:].strip()
        if tail:
            sentences.append(tail)
    return [s for s in sentences if s]


def _hard_split(sentence: str, size: int) -> list[str]:
    """Split an over-long sentence on word boundaries."""
    pieces, current = [], ""
    for word in _WORD_RE.findall(sentence):
        candidate = f"{current} {word}".strip()
        if len(candidate) > size and current:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_text(
    text: str,
    source: str = "<stdin>",
    size: int = 1000,
    overlap: int = 150,
    page: int | None = None,
    start_index: int = 0,
    doc_hash: str | None = None,
) -> list[Chunk]:
    """Chunk *text* into pieces of at most ~*size* chars with *overlap*.

    Overlap is taken from whole trailing sentences of the previous chunk,
    so context carries over without cutting sentences.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    units: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence) > size:
            units.extend(_hard_split(sentence, size))
        else:
            units.append(sentence)

    raw_chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        extra = len(unit) + (1 if current else 0)
        if current and current_len + extra > size:
            raw_chunks.append(" ".join(current))
            # Seed next chunk with trailing units up to the overlap budget.
            seed: list[str] = []
            seed_len = 0
            for prev in reversed(current):
                add = len(prev) + (1 if seed else 0)
                if seed_len + add > overlap:
                    break
                seed.insert(0, prev)
                seed_len += add
            # Avoid seeding with the whole previous chunk (no progress).
            if len(seed) == len(current):
                seed = seed[1:]
                seed_len = sum(len(s) for s in seed) + max(0, len(seed) - 1)
            current, current_len = seed, seed_len
            extra = len(unit) + (1 if current else 0)
            if current and current_len + extra > size:
                current, current_len = [], 0
                extra = len(unit)
        current.append(unit)
        current_len += extra
    if current:
        raw_chunks.append(" ".join(current))

    resolved_doc_hash = (
        doc_hash
        if doc_hash is not None
        else hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    )
    chunks: list[Chunk] = []
    for offset, chunk in enumerate(raw_chunks):
        index = start_index + offset
        id_input = (
            f"{source}:p{page}:{resolved_doc_hash}:{index}:{chunk}"
            if page is not None
            else f"{source}:{resolved_doc_hash}:{index}:{chunk}"
        )
        chunks.append(
            Chunk(
                text=chunk,
                source=source,
                index=index,
                char_count=len(chunk),
                est_tokens=estimate_tokens(chunk),
                chunk_id=hashlib.sha256(id_input.encode("utf-8")).hexdigest()[:16],
                doc_hash=resolved_doc_hash,
                page=page,
            )
        )
    return chunks
