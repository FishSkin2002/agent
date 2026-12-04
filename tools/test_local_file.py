import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from utils.config import RagConfig
from utils.tools.chunking import Passage
from utils.tools.local_file import local_file_tool, mentioned_local_files, read_local_file
from utils.tools.rag import search_knowledge


class LocalFileToolTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.options = RagConfig(db_path=self.root / "rag.sqlite3")
        self.notes = self.root / "study notes.md"
        self.notes.write_text("# 实验备忘\n对照组的召回指标是 Recall@20。\n", encoding="utf-8")
        self.path = str(self.notes)

    def test_candidates_keep_relative_paths_and_reject_urls(self):
        self.assertEqual(
            mentioned_local_files("请读 \x60./资料 备忘.md\x60、README.md。另附 https://example.com/remote.pdf。"),
            ("./资料 备忘.md", "README.md"),
        )
        self.assertEqual(
            mentioned_local_files("请读 ../notes.txt，和 /tmp/brief.pdf。"),
            ("../notes.txt", "/tmp/brief.pdf"),
        )

    def test_read_file_does_not_require_rag_or_create_database(self):
        tool, invoke = local_file_tool((self.path,), self.options)
        self.assertEqual(tool["function"]["parameters"]["properties"], {
            "path": {"type": "string", "enum": [self.path]},
        })
        result = invoke(self.path)
        self.assertIn("Recall@20", result["sections"][0]["text"])
        self.assertFalse(result["saved"])
        self.assertFalse(self.options.db_path.exists())

    def test_unmentioned_path_is_rejected_before_any_file_access(self):
        other = str(self.root / "private.txt")
        _, invoke = local_file_tool((self.path,), self.options)
        with patch("utils.tools.local_file.os.open") as open_file:
            with self.assertRaisesRegex(ValueError, "明确给出的文件"):
                invoke(other)
            with self.assertRaises(TypeError):
                invoke(other, authorized_paths=(other,))
            open_file.assert_not_called()

    def test_explicit_save_is_searchable_and_repeat_save_reuses_document(self):
        options = replace(self.options, enabled=True)
        tool, invoke = local_file_tool((self.path,), options)
        self.assertIn("save_to_kb", tool["function"]["parameters"]["properties"])
        only_read = invoke(self.path)
        self.assertFalse(only_read["saved"])
        self.assertFalse(options.db_path.exists())

        saved = invoke(self.path, save_to_kb=True)
        repeated = invoke(self.path, save_to_kb=True)
        self.assertEqual(saved["document_id"], repeated["document_id"])
        evidence = search_knowledge("general", "召回", options=options)["results"]
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["id"], saved["document_id"])
        self.assertIn("Recall@20", evidence[0]["text"])

    def test_pdf_reader_propagates_extracted_page_location(self):
        pdf = self.root / "paper.pdf"
        pdf.write_bytes(b"%PDF-fixture")
        with patch("utils.tools.local_file.extract_pdf", return_value=[Passage("Test appendix.", "", "#page=4")]):
            result = read_local_file(str(pdf), authorized_paths=(str(pdf),))
        self.assertEqual(result["sections"], [{"location": "#page=4", "text": "Test appendix."}])

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "platform lacks O_NOFOLLOW")
    def test_symlink_does_not_open_another_file(self):
        link = self.root / "indirect.md"
        link.symlink_to(self.notes)
        with self.assertRaisesRegex(ValueError, "无法读取指定文件"):
            read_local_file(str(link), authorized_paths=(str(link),))


if __name__ == "__main__":
    unittest.main()
