import json
import subprocess
import sys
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

    def test_empty(self):
        self.assertEqual(split_sentences("  \n\n "), [])


class TestChunkText(unittest.TestCase):
    def test_metadata(self):
        chunks = chunk_text(TEXT, source="doc.md", size=120, overlap=40)
        self.assertGreater(len(chunks), 1)
        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.index, chunk.index)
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

    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            chunk_text(TEXT, size=0)
        with self.assertRaises(ValueError):
            chunk_text(TEXT, size=100, overlap=100)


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


if __name__ == "__main__":
    unittest.main()
