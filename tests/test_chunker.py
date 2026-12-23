import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_chunk_lab import chunk_text, estimate_tokens, split_sentences

TEXT = (
    "Retrieval augmented generation grounds a model in your documents. "
    "Chunking decides what the retriever can find. "
    "Chunks that are too large dilute relevance. "
    "Chunks that are too small lose context. "
    "Sentence aware splitting keeps passages coherent. "
    "Overlap carries context across chunk boundaries."
)


class TestSplitSentences(unittest.TestCase):
    def test_basic_split(self):
        self.assertEqual(len(split_sentences(TEXT)), 6)

    def test_abbreviation_not_split(self):
        parts = split_sentences("Dr. Smith works on e.g. embeddings. It works well.")
        self.assertEqual(len(parts), 2)

    def test_markdown_heading_kept(self):
        parts = split_sentences("# Title\n\nFirst sentence here. Second one follows.")
        self.assertEqual(parts[0], "# Title")
        self.assertEqual(len(parts), 3)

    def test_fenced_code_kept_atomic(self):
        text = "Intro here. More follows.\n\n```python\nx = 1. y = 2.\nprint(x)\n```\n\nAfter code. Done now."
        parts = split_sentences(text)
        self.assertTrue(any(p.startswith("```") and "print(x)" in p for p in parts))

    def test_table_kept_atomic(self):
        text = "| a | b |\n|---|---|\n| 1.5 | 2.5 |"
        self.assertEqual(split_sentences(text), [text])

    def test_empty(self):
        self.assertEqual(split_sentences("  \n\n "), [])

    def test_crlf_normalized(self):
        lf = "# Title\n\nFirst sentence. Second sentence.\n\n```py\nx = 1\ny = 2\n```"
        crlf = lf.replace("\n", "\r\n")
        self.assertEqual(split_sentences(crlf), split_sentences(lf))
        self.assertTrue(all("\r" not in part for part in split_sentences(crlf)))


class TestChunkText(unittest.TestCase):
    def test_metadata(self):
        chunks = chunk_text(TEXT, source="doc.md", size=120, overlap=40)
        self.assertGreater(len(chunks), 1)
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.index, i)
            self.assertEqual(chunk.source, "doc.md")
            self.assertEqual(chunk.char_count, len(chunk.text))
            self.assertEqual(chunk.est_tokens, estimate_tokens(chunk.text))

    def test_size_respected(self):
        for chunk in chunk_text(TEXT, size=120, overlap=40):
            self.assertLessEqual(chunk.char_count, 120)

    def test_overlap_shares_sentence(self):
        chunks = chunk_text(TEXT, size=120, overlap=60)
        self.assertTrue(
            any(
                sentence in chunks[i + 1].text
                for i in range(len(chunks) - 1)
                for sentence in split_sentences(chunks[i].text)
            )
        )

    def test_no_overlap(self):
        chunks = chunk_text(TEXT, size=120, overlap=0)
        joined = " ".join(c.text for c in chunks)
        for sentence in split_sentences(TEXT):
            self.assertEqual(joined.count(sentence), 1)

    def test_long_sentence_hard_split(self):
        long_sentence = " ".join(["word"] * 200) + "."
        chunks = chunk_text(long_sentence, size=100, overlap=10)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, 100)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            chunk_text(TEXT, size=0)
        with self.assertRaises(ValueError):
            chunk_text(TEXT, size=100, overlap=100)

    def test_deterministic_ids(self):
        a = chunk_text(TEXT, source="doc.md", size=120, overlap=40)
        b = chunk_text(TEXT, source="doc.md", size=120, overlap=40)
        self.assertEqual([c.chunk_id for c in a], [c.chunk_id for c in b])
        self.assertEqual(len({c.chunk_id for c in a}), len(a))
        self.assertTrue(all(c.doc_hash == a[0].doc_hash for c in a))

    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])

    def test_crlf_matches_lf(self):
        lf = "# Heading\n\nFirst sentence. Second sentence."
        crlf = lf.replace("\n", "\r\n")
        cr = lf.replace("\n", "\r")
        expected = chunk_text(lf, source="doc.md", size=120, overlap=40)
        self.assertEqual(chunk_text(crlf, source="doc.md", size=120, overlap=40), expected)
        self.assertEqual(chunk_text(cr, source="doc.md", size=120, overlap=40), expected)


class TestCli(unittest.TestCase):
    def test_stdin_jsonl(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-m", "rag_chunk_lab", "--size", "120", "--overlap", "40"],
            input=TEXT, capture_output=True, text=True, cwd=root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        records = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertGreater(len(records), 1)
        self.assertEqual(records[0]["source"], "<stdin>")
        self.assertIn("est_tokens", records[0])
        self.assertIn("chunk_id", records[0])

    def test_stats_flag(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-m", "rag_chunk_lab", "--size", "120", "--overlap", "40", "--stats"],
            input=TEXT, capture_output=True, text=True, cwd=root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = json.loads(result.stderr.strip())
        self.assertGreater(stats["chunks"], 1)
        self.assertLessEqual(stats["max_chars"], 120)

    def test_glob_input(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nested = tmp_path / "sub"
            nested.mkdir()
            first = tmp_path / "a.md"
            second = nested / "b.md"
            first.write_text("First document sentence.", encoding="utf-8")
            second.write_text("Second document sentence.", encoding="utf-8")
            (tmp_path / "ignored.txt").write_text("Should not match.", encoding="utf-8")
            # Directory matching *.md should be skipped rather than failing to read.
            (tmp_path / "dir.md").mkdir()
            pattern = str(tmp_path / "**" / "*.md")
            result = subprocess.run(
                [sys.executable, "-m", "rag_chunk_lab", pattern],
                capture_output=True, text=True, cwd=root,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual([r["source"] for r in records], [str(first), str(second)])

    def test_unmatched_glob_fails(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "out.jsonl"
            pattern = str(Path(tmp) / "*.md")
            result = subprocess.run(
                [sys.executable, "-m", "rag_chunk_lab", pattern, "-o", str(out_file)],
                capture_output=True, text=True, cwd=root,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("no files matched pattern", result.stderr)
            self.assertFalse(out_file.exists())

    def test_encoding_and_errors_options(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "bad.txt"
            bad_file.write_bytes(b"Caf\xe9 au lait.")

            strict = subprocess.run(
                [sys.executable, "-m", "rag_chunk_lab", str(bad_file)],
                capture_output=True, text=True, cwd=root,
            )
            self.assertEqual(strict.returncode, 1)
            self.assertIn("error:", strict.stderr)

            replaced = subprocess.run(
                [sys.executable, "-m", "rag_chunk_lab", str(bad_file), "--errors", "replace"],
                capture_output=True, text=True, cwd=root, encoding="utf-8",
            )
            self.assertEqual(replaced.returncode, 0, replaced.stderr)
            self.assertEqual(json.loads(replaced.stdout)["text"], "Caf\ufffd au lait.")

            latin1 = subprocess.run(
                [sys.executable, "-m", "rag_chunk_lab", str(bad_file), "--encoding", "latin-1"],
                capture_output=True, text=True, cwd=root, encoding="utf-8",
            )
            self.assertEqual(latin1.returncode, 0, latin1.stderr)
            self.assertEqual(json.loads(latin1.stdout)["text"], "Caf\u00e9 au lait.")

    def test_invalid_encoding_fails(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-m", "rag_chunk_lab", "--encoding", "no-such-encoding"],
            input=b"Hello.", capture_output=True, cwd=root,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"unknown encoding", result.stderr)

    def test_stdin_encoding_and_crlf(self):
        root = Path(__file__).resolve().parents[1]
        raw = "Caf\xe9.\r\n\r\nSecond sentence.".encode("latin-1")
        result = subprocess.run(
            [sys.executable, "-m", "rag_chunk_lab", "--encoding", "latin-1"],
            input=raw, capture_output=True, cwd=root,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        record = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(record["source"], "<stdin>")
        self.assertEqual(record["text"], "Caf\u00e9. Second sentence.")
        self.assertNotIn("\r", record["text"])


if __name__ == "__main__":
    unittest.main()
