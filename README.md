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
- Deterministic `chunk_id` + `doc_hash` on every record (idempotent upserts)
- `--stats` prints chunk-size summary (min/p50/max, tiny-chunk count) to stderr
- Configurable chunk `--size` and `--overlap` (characters)
- JSONL output with metadata: `source`, `index`, `char_count`, `est_tokens`, `chunk_id`, `doc_hash`
- Over-long sentences are hard-split on word boundaries
- Works on files or stdin; importable as a library

## Usage

```bash
# Chunk a file (defaults: size 1000, overlap 150)
python -m rag_chunk_lab examples/sample.md

# Tune size/overlap and write to a file
python -m rag_chunk_lab notes.md guide.txt --size 800 --overlap 120 -o chunks.jsonl

# Pipe from stdin
cat article.txt | python -m rag_chunk_lab --size 500 --overlap 80
```

Example output (one JSON object per line):

```json
{"text": "# Why chunking matters", "source": "examples/sample.md", "index": 0, "char_count": 23, "est_tokens": 6}
{"text": "Retrieval augmented generation grounds a language model in your own documents. ...", "source": "examples/sample.md", "index": 1, "char_count": 412, "est_tokens": 103}
```

Feed the `text` field to your embedding model and keep the metadata alongside
the vector for citations and filtering.

## Library use

```python
from rag_chunk_lab import chunk_text

chunks = chunk_text(open("notes.md").read(), source="notes.md", size=800, overlap=120)
for chunk in chunks:
    print(chunk.index, chunk.est_tokens, chunk.text[:60])
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
