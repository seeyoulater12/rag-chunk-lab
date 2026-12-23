# rag-chunk-lab

Sentence-aware text chunking for RAG (retrieval-augmented generation) pipelines.
Pure Python standard library, no dependencies.

Most naive chunkers slice text every N characters, cutting sentences in half.
`rag-chunk-lab` splits on sentence boundaries first, packs sentences into
chunks up to a size budget, and carries whole trailing sentences into the next
chunk as overlap — so embeddings get coherent passages with context.

## Features

- Sentence-aware splitting (handles common abbreviations like `Dr.`, `e.g.`)
- Markdown-friendly: headings, lists, tables and fenced code blocks stay intact
- Optional PDF support via `rag-chunk-lab[pdf]` (`pypdf`): extracts page by page with `page` metadata
- Deterministic `chunk_id` + `doc_hash` on every record (idempotent upserts)
- `--stats` prints chunk-size summary (min/p50/max, tiny-chunk count) to stderr
- Configurable chunk `--size` and `--overlap` (characters)
- Configurable input `--encoding` (default: `utf-8`) and `--errors` (default: `strict`)
- CRLF/CR line endings normalized to LF for consistent `doc_hash` and `chunk_id`
- JSONL output with metadata: `source`, `index`, `char_count`, `est_tokens`, `chunk_id`, `doc_hash` (plus `page` for PDFs)
- Over-long sentences are hard-split on word boundaries
- Works on files, glob patterns (including `**`), or stdin; importable as a library

## Installation

Core stays stdlib-only. For PDF support, install the optional `pdf` extra (`pypdf`):

```bash
pip install "rag-chunk-lab[pdf]"
```

## Usage

```bash
# Chunk a file (defaults: size 1000, overlap 150)
python -m rag_chunk_lab examples/sample.md

# Tune size/overlap and write to a file
python -m rag_chunk_lab notes.md guide.txt --size 800 --overlap 120 -o chunks.jsonl

# Expand glob patterns (quote to let rag-chunk-lab expand them, including **)
python -m rag_chunk_lab "docs/**/*.md" -o chunks.jsonl

# Chunk PDFs page by page (requires rag-chunk-lab[pdf]; adds 1-based "page" metadata)
python -m rag_chunk_lab report.pdf -o chunks.jsonl
python -m rag_chunk_lab "docs/**/*.pdf" --size 800 --overlap 120 -o chunks.jsonl

# Specify input encoding and error handling
python -m rag_chunk_lab legacy.txt --encoding latin-1
python -m rag_chunk_lab mixed.txt --encoding utf-8 --errors replace

# Pipe from stdin
cat article.txt | python -m rag_chunk_lab --size 500 --overlap 80
```

Example output (one JSON object per line):

```json
{"text": "# Why chunking matters", "source": "examples/sample.md", "index": 0, "char_count": 23, "est_tokens": 6, "chunk_id": "...", "doc_hash": "..."}
{"text": "Retrieval augmented generation grounds a language model in your own documents. ...", "source": "examples/sample.md", "index": 1, "char_count": 412, "est_tokens": 103, "chunk_id": "...", "doc_hash": "..."}
```

PDF chunks include a 1-based `page` field, and scanned/empty-text PDFs (or blank
pages) emit a warning to stderr.

Feed the `text` field to your embedding model and keep the metadata alongside
the vector for citations and filtering.

## Library use

```python
from rag_chunk_lab import chunk_pdf, chunk_text

chunks = chunk_text(open("notes.md").read(), source="notes.md", size=800, overlap=120)
for chunk in chunks:
    print(chunk.index, chunk.est_tokens, chunk.text[:60])

pdf_chunks = chunk_pdf("report.pdf", size=800, overlap=120)
for chunk in pdf_chunks:
    print(chunk.page, chunk.index, chunk.text[:60])
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
