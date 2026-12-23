import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_chunk_lab import chunk_pdf, chunk_text
from rag_chunk_lab.cli import main

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None


def _fake_pypdf(pages_by_path: dict[str, list[str | None]]) -> types.ModuleType:
    module = types.ModuleType("pypdf")

    class FakePage:
        def __init__(self, text: str | None) -> None:
            self._text = text

        def extract_text(self) -> str | None:
            return self._text

    class FakePdfReader:
        def __init__(self, path: str) -> None:
            self.pages = [FakePage(text) for text in pages_by_path[path]]

    module.PdfReader = FakePdfReader
    return module


def _build_minimal_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal valid multi-page PDF with Helvetica text streams."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in page_texts:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class TestPdfSupport(unittest.TestCase):
    def test_non_pdf_chunk_omits_page(self):
        chunks = chunk_text("Hello world.", source="note.md")
        self.assertNotIn("page", chunks[0].to_dict())

    def test_missing_pypdf_library_error(self):
        with mock.patch.dict(sys.modules, {"pypdf": None}):
            with self.assertRaises(ImportError) as ctx:
                chunk_pdf("missing.pdf")
        self.assertIn("rag-chunk-lab[pdf]", str(ctx.exception))

    def test_missing_pypdf_cli_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            stderr = io.StringIO()
            with mock.patch.dict(sys.modules, {"pypdf": None}), redirect_stderr(stderr):
                code = main([str(pdf_path)])
            self.assertEqual(code, 1)
            self.assertIn("rag-chunk-lab[pdf]", stderr.getvalue())

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            chunk_pdf("doc.pdf", size=0)
        with self.assertRaises(ValueError):
            chunk_pdf("doc.pdf", size=100, overlap=100)

    def test_multipage_pdf_chunking_metadata(self):
        pdf_path = "report.pdf"
        page_one = "First page sentence one. First page sentence two. First page sentence three."
        page_two = "Second page sentence one. Second page sentence two."
        fake = _fake_pypdf({pdf_path: [page_one, page_two]})
        with mock.patch.dict(sys.modules, {"pypdf": fake}):
            chunks = chunk_pdf(pdf_path, size=60, overlap=25)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))
        self.assertTrue(all(c.source == pdf_path for c in chunks))
        self.assertTrue(all(c.doc_hash == chunks[0].doc_hash for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        pages = [c.page for c in chunks]
        self.assertIn(1, pages)
        self.assertIn(2, pages)
        self.assertEqual(pages, sorted(pages))
        self.assertEqual(chunks[0].to_dict()["page"], 1)

    def test_duplicate_page_text_has_unique_chunk_ids(self):
        pdf_path = "dup.pdf"
        fake = _fake_pypdf({pdf_path: ["Repeated text.", "Repeated text."]})
        with mock.patch.dict(sys.modules, {"pypdf": fake}):
            chunks = chunk_pdf(pdf_path)

        self.assertEqual(len(chunks), 2)
        self.assertEqual([c.page for c in chunks], [1, 2])
        self.assertNotEqual(chunks[0].chunk_id, chunks[1].chunk_id)

    def test_scanned_empty_pdf_warns(self):
        pdf_path = "scanned.pdf"
        fake = _fake_pypdf({pdf_path: ["", "   ", None]})
        with mock.patch.dict(sys.modules, {"pypdf": fake}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                chunks = chunk_pdf(pdf_path)

        self.assertEqual(chunks, [])
        self.assertEqual(len(caught), 1)
        self.assertIn("scanned", str(caught[0].message).lower())

    def test_partial_empty_pages_warns_and_preserves_page_numbers(self):
        pdf_path = "mixed.pdf"
        fake = _fake_pypdf({pdf_path: ["Page one text.", "   ", "Page three text."]})
        with mock.patch.dict(sys.modules, {"pypdf": fake}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                chunks = chunk_pdf(pdf_path)

        self.assertEqual([c.page for c in chunks], [1, 3])
        self.assertEqual(len(caught), 1)
        self.assertIn("2", str(caught[0].message))

    def test_cli_glob_pdf_and_markdown_plus_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            nested = tmp_path / "sub"
            nested.mkdir()
            pdf_file = nested / "doc.pdf"
            upper_pdf = tmp_path / "UPPER.PDF"
            md_file = tmp_path / "note.md"
            pdf_file.write_bytes(b"%PDF-1.4\n")
            upper_pdf.write_bytes(b"%PDF-1.4\n")
            md_file.write_text("Markdown sentence.", encoding="utf-8")

            fake = _fake_pypdf(
                {
                    str(pdf_file): ["Alpha page one.", "Alpha page two."],
                    str(upper_pdf): ["", ""],
                }
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            pattern = str(tmp_path / "**" / "*")
            with (
                mock.patch.dict(sys.modules, {"pypdf": fake}),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                code = main([pattern])

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertIn("warning:", stderr.getvalue())
            self.assertIn("UPPER.PDF", stderr.getvalue())

            records = [json.loads(line) for line in stdout.getvalue().splitlines()]
            pdf_records = [r for r in records if r["source"] == str(pdf_file)]
            md_records = [r for r in records if r["source"] == str(md_file)]
            self.assertEqual([r["page"] for r in pdf_records], [1, 2])
            self.assertEqual(len(md_records), 1)
            self.assertNotIn("page", md_records[0])

    @unittest.skipUnless(HAS_PYPDF, "pypdf optional extra not installed")
    def test_real_generated_pdf_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "fixture.pdf"
            pdf_path.write_bytes(
                _build_minimal_pdf(["Hello from page one.", "Hello from page two."])
            )
            chunks = chunk_pdf(pdf_path)

        self.assertEqual([c.page for c in chunks], [1, 2])
        self.assertIn("page one", chunks[0].text)
        self.assertIn("page two", chunks[1].text)


if __name__ == "__main__":
    unittest.main()
