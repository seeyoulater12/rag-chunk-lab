"""Command-line interface: chunk files (or stdin) into JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunker import chunk_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-lab",
        description="Split text/Markdown files into sentence-aware RAG chunks (JSONL).",
    )
    parser.add_argument("files", nargs="*", help="Input files; reads stdin if omitted or '-'.")
    parser.add_argument("--size", type=int, default=1000, help="Max chunk size in characters (default: 1000).")
    parser.add_argument("--overlap", type=int, default=150, help="Overlap between chunks in characters (default: 150).")
    parser.add_argument("-o", "--output", help="Write JSONL to this file instead of stdout.")
    parser.add_argument("--stats", action="store_true", help="Print chunk-size stats (JSON) to stderr.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print each JSON object.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    try:
        inputs = args.files or ["-"]
        sizes: list[int] = []
        for name in inputs:
            if name == "-":
                text, source = sys.stdin.read(), "<stdin>"
            else:
                text = Path(name).read_text(encoding="utf-8")
                source = name
            for chunk in chunk_text(text, source=source, size=args.size, overlap=args.overlap):
                record = chunk.to_dict()
                sizes.append(chunk.char_count)
                out.write(json.dumps(record, indent=2 if args.pretty else None, ensure_ascii=False))
                out.write("\n")
        if args.stats:
            ordered = sorted(sizes)
            stats = {
                "chunks": len(ordered),
                "min_chars": ordered[0] if ordered else 0,
                "p50_chars": ordered[len(ordered) // 2] if ordered else 0,
                "max_chars": ordered[-1] if ordered else 0,
                "tiny_chunks_under_50": sum(1 for n in ordered if n < 50),
            }
            print(json.dumps(stats), file=sys.stderr)
    except (OSError, ValueError) as exc:
        print(f"rag-chunk-lab: error: {exc}", file=sys.stderr)
        return 1
    finally:
        if args.output:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
