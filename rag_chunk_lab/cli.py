"""Command-line interface: chunk files (or stdin) into JSONL."""

from __future__ import annotations

import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

from .chunker import chunk_text
from .pdf import chunk_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-lab",
        description="Split text/Markdown/PDF files into sentence-aware RAG chunks (JSONL).",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Input files or glob patterns; reads stdin if omitted or '-'.",
    )
    parser.add_argument("--size", type=int, default=1000, help="Max chunk size in characters (default: 1000).")
    parser.add_argument("--overlap", type=int, default=150, help="Overlap between chunks in characters (default: 150).")
    parser.add_argument("--encoding", default="utf-8", help="Input text encoding (default: utf-8).")
    parser.add_argument(
        "--errors",
        default="strict",
        help="Encoding error handler, e.g. strict, replace, ignore (default: strict).",
    )
    parser.add_argument("-o", "--output", help="Write JSONL to this file instead of stdout.")
    parser.add_argument("--stats", action="store_true", help="Print chunk-size stats (JSON) to stderr.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print each JSON object.")
    return parser


def _expand_inputs(patterns: list[str]) -> list[str]:
    inputs: list[str] = []
    for pattern in patterns or ["-"]:
        if pattern != "-" and glob.has_magic(pattern):
            matches = sorted(
                path for path in glob.glob(pattern, recursive=True) if Path(path).is_file()
            )
            if not matches:
                raise FileNotFoundError(f"no files matched pattern: {pattern}")
            inputs.extend(matches)
        else:
            inputs.append(pattern)
    return inputs


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = None
    try:
        inputs = _expand_inputs(args.files)
        out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
        sizes: list[int] = []
        for name in inputs:
            if name == "-":
                if hasattr(sys.stdin, "buffer"):
                    text = sys.stdin.buffer.read().decode(args.encoding, errors=args.errors)
                else:
                    text = sys.stdin.read()
                source = "<stdin>"
                chunks = chunk_text(text, source=source, size=args.size, overlap=args.overlap)
            elif Path(name).suffix.lower() == ".pdf":
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", UserWarning)
                    chunks = chunk_pdf(name, size=args.size, overlap=args.overlap)
                for w in caught:
                    print(f"rag-chunk-lab: warning: {w.message}", file=sys.stderr)
            else:
                text = Path(name).read_text(encoding=args.encoding, errors=args.errors)
                source = name
                chunks = chunk_text(text, source=source, size=args.size, overlap=args.overlap)
            for chunk in chunks:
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
    except (OSError, ValueError, LookupError, ImportError) as exc:
        print(f"rag-chunk-lab: error: {exc}", file=sys.stderr)
        return 1
    finally:
        if args.output and out is not None:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
