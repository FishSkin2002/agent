import json
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from utils.config import RagConfig
from utils.document import Passage
from utils.rag.chunking import estimated_tokens, split_passages
from utils.rag.knowledge import Document, missing_vectors, open_knowledge, save_document, save_vectors
from utils.tools.arxiv_fulltext import FulltextError, extract_html, get_arxiv_fulltext, read_arxiv_paper
from utils.tools.current_time import get_current_time
from utils.tools.google import GoogleSearchError, google_tool, search_google
from utils.tools.rag import knowledge_tool, read_arxiv_passages, search_knowledge
from utils.tools.retrieval import EmbeddingError


PAPER = {
    "arxiv_id": "2402.08954v1",
    "title": "A searchable approach",
    "abstract": "Retrieval from scientific papers.",
    "authors": ["Example"],
    "url": "https://arxiv.org/abs/2402.08954v1",
}
FULLTEXT = (
    "https://arxiv.org/html/2402.08954v1",
    [Passage("Recall is 92 percent on the annotated dataset. " * 42, "Results", "#S4")],
)
NEWS = {
    "news_results": [{
        "title": "气候报告",
        "link": "https://example.com/news",
        "snippet": "今天发布了新的气候报告。",
        "date": "Nov 30, 2026",
    }],
}


class CurrentTimeTests(unittest.TestCase):
    def test_only_supported_zones_are_accepted_before_reading_clock(self):
        now = datetime(2026, 12, 4, 23, 59, tzinfo=timezone.utc)
        with patch("utils.tools.current_time.utc_now", return_value=now) as clock:
            for zone in ("../../etc/passwd", "file:///etc/localtime", "America/New_York", None):
                with self.subTest(zone=zone), self.assertRaises(ValueError):
                    get_current_time(zone)
            clock.assert_not_called()
            result = get_current_time("Asia/Shanghai")
            clock.assert_called_once_with()
        self.assertEqual(result, {
            "utc": "2026-12-04T23:59:00+00:00",
            "local": "2026-12-05T07:59:00+08:00",
            "timezone": "Asia/Shanghai",
        })


class GoogleToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.options = RagConfig(enabled=True, db_path=Path(self.tmp.name) / "knowledge.sqlite")

    def test_missing_key_stops_before_network(self):
        with patch("utils.tools.google.read_env", return_value=""), patch("utils.tools.google.build_opener") as opener:
            with self.assertRaisesRegex(GoogleSearchError, "SERPAPI_API_KEY"):
                search_google("气候")
            opener.assert_not_called()

    def test_search_sends_only_google_parameters_to_serpapi(self):
        payload = {"organic_results": [
            {"title": "Result", "link": "https://example.com/item", "snippet": "Summary"},
            {"title": "Private", "link": "file:///etc/passwd"},
        ]}
        with patch("utils.tools.google.read_env", return_value="test-key"), \
             patch("utils.tools.google.build_opener") as build:
            build.return_value.open.return_value = BytesIO(json.dumps(payload).encode())
            result = search_google("climate", period="week", refresh=True)
            request = build.return_value.open.call_args.args[0]
        parts = urlsplit(request.full_url)
        self.assertEqual((parts.scheme, parts.netloc, parts.path), ("https", "serpapi.com", "/search"))
        self.assertEqual(parse_qs(parts.query), {
            "engine": ["google"], "q": ["climate"], "hl": ["zh-cn"], "tbs": ["qdr:w"], "no_cache": ["true"],
            "api_key": ["test-key"],
        })
        self.assertEqual([row["url"] for row in result["results"]], ["https://example.com/item"])
        self.assertNotIn("test-key", json.dumps(result))

    def test_google_search_works_without_a_general_knowledge_base(self):
        for options in (replace(self.options, enabled=False), replace(self.options, general=False)):
            with self.subTest(options=options):
                tool, search = google_tool(options)
                self.assertNotIn("save_to_kb", tool["function"]["parameters"]["properties"])
                with patch("utils.tools.google._request_google", return_value=NEWS):
                    result = search("气候", news=True)
                self.assertEqual(result["results"][0]["title"], "气候报告")
                self.assertFalse(options.db_path.exists())

    def test_news_keeps_publication_and_ingest_dates_separate(self):
        tool, search = google_tool(self.options)
        self.assertIn("save_to_kb", tool["function"]["parameters"]["properties"])
        with patch("utils.tools.google._request_google", return_value=NEWS) as request:
            search("气候", news=True)
            self.assertFalse(self.options.db_path.exists())
            result = search("气候", news=True, save_to_kb=True)
        self.assertEqual(request.call_args.args[0]["tbm"], "nws")
        self.assertTrue(result["saved"])
        evidence = search_knowledge("general", "气候", options=self.options)["results"][0]
        self.assertEqual(evidence["published_at"], "2026-11-30")
        self.assertEqual(evidence["ingested_at"], result["results"][0]["ingested_at"])
        self.assertEqual(evidence["evidence_type"], "search_snippet")
        self.assertEqual(
            search_knowledge("general", "气候", options=self.options, published_after="2026-12-01")["status"],
            "no_match",
        )


class KnowledgeCollectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.options = RagConfig(enabled=True, db_path=Path(temp.name) / "knowledge.sqlite")

    def seed(self, document, chunks=None, vectors=None):
        with open_knowledge(self.options.db_path, writable=True) as db, db:
            checksum = save_document(db, document, chunks)
            if vectors is not None:
                rows = missing_vectors(db, document.id)
                assignments = [(row["id"], vector) for row, vector in zip(rows, vectors, strict=True)]
                save_vectors(db, document.id, checksum, assignments)

    def test_global_semantic_search_needs_no_metadata_collection_or_paper_id(self):
        options = replace(self.options, general=False, paper_metadata=False)
        self.seed(
            Document("paper:1", "paper", "Solar fuel", "Making fuel from sunlight.", published_at="2026-01-01"),
            [Passage("The device binds carbon using sunlight.")], [[1.0, 0.0]],
        )
        self.seed(
            Document("paper:2", "paper", "Unrelated index", "An example of keyword matching.", published_at="2025-01-01"),
            [Passage("光合作用装置")], [[0.0, 1.0]],
        )
        self.seed(
            Document("general:1", "general", "Private notes", "A similar document"),
            [Passage("光合作用装置")], [[1.0, 0.0]],
        )
        self.assertEqual(
            knowledge_tool(options)["function"]["parameters"]["properties"]["collection"]["enum"],
            ["paper_fulltext"],
        )
        with patch("utils.rag.service.embed_texts", return_value=[[1.0, 0.0]]) as embed:
            response = search_knowledge(
                collection="paper_fulltext", query="光合作用装置", published_after="2026-01-01",
                options=options, max_results=1,
            )
            global_response = search_knowledge("paper_fulltext", "光合作用装置", options=options, max_results=1)
            scoped = search_knowledge(
                "paper_fulltext", "光合作用装置", options=options, paper_ids=["paper:2"], max_results=1,
            )
        self.assertEqual(embed.call_count, 3)
        self.assertEqual(response["retrieval"], "semantic")
        self.assertEqual(response["results"][0]["id"], "paper:1")
        self.assertEqual(global_response["results"][0]["title"], "Solar fuel")
        self.assertEqual(global_response["results"][0]["abstract"], "Making fuel from sunlight.")
        self.assertEqual(scoped["results"][0]["id"], "paper:2")

    def test_general_and_paper_metadata_use_bm25_directly(self):
        self.seed(Document("general:1", "general", "Kitchen guide", "Bread proofing techniques."))
        self.seed(Document("paper:1", "paper", "Retrieval metrics", "A paper about ranking."))
        with patch("utils.rag.service.embed_texts") as embed:
            general = search_knowledge(
                "general", "proofing", options=replace(self.options, paper_metadata=False, paper_fulltext=False),
            )
            metadata = search_knowledge(
                "paper_metadata", "retrieval metrics", options=replace(self.options, general=False, paper_fulltext=False),
            )
        embed.assert_not_called()
        self.assertEqual((general["retrieval"], metadata["retrieval"]), ("bm25", "bm25"))
        self.assertEqual(general["results"][0]["title"], "Kitchen guide")
        self.assertEqual(metadata["results"][0]["title"], "Retrieval metrics")

    def test_metadata_links_all_fulltext_chunks_and_chunks_link_exact_version(self):
        series = "arxiv:2402.08954"
        self.seed(
            Document(series + "v1", "paper", "Paper title", "The first abstract.", series=series, version=1),
            [Passage("first page", locator="#page=1"), Passage("tail " * 400, locator="#page=2")],
        )
        self.seed(Document(series + "v2", "paper", "Paper title", "The revised abstract.", series=series, version=2))
        with patch("utils.rag.service.embed_texts") as embed:
            metadata = search_knowledge("paper_metadata", "paper title", options=self.options)["results"][0]
            version = metadata["fulltext_versions"][0]
            first = search_knowledge(
                "paper_fulltext", options=self.options, paper_ids=[version["id"]], max_results=1,
            )
            last = search_knowledge(
                "paper_fulltext", options=self.options, paper_ids=[version["id"]], max_results=1,
                offset=first["next_offset"],
            )
            reverse = search_knowledge(
                "paper_metadata", options=self.options, paper_ids=[last["results"][0]["id"]],
            )
        embed.assert_not_called()
        self.assertEqual(metadata["id"], series + "v2")
        self.assertFalse(metadata["has_fulltext"])
        self.assertEqual(metadata["fulltext_versions"], [{"id": series + "v1", "version": 1, "chunk_count": 2}])
        self.assertEqual(first["results"][0]["text"], "first page")
        self.assertEqual(last["results"][0]["text"], "tail " * 400)
        self.assertIsNone(last["next_offset"])
        self.assertEqual(reverse["results"][0]["abstract"], "The first abstract.")
        self.assertEqual(reverse["results"][0]["version"], 1)

    def test_global_fulltext_uses_bm25_for_unembedded_content_or_provider_failure(self):
        self.seed(
            Document("paper:1", "paper", "First paper", "First abstract."),
            [Passage("Pressure value was 14.")],
        )
        with patch("utils.rag.service.embed_texts") as embed:
            result = search_knowledge("paper_fulltext", "pressure", options=self.options)
        embed.assert_not_called()
        self.assertEqual(result["retrieval"], "bm25")
        self.assertEqual(result["results"][0]["id"], "paper:1")
        self.seed(
            Document("paper:2", "paper", "Second paper", "Second abstract."),
            [Passage("Unrelated sentence.")], [[1.0, 0.0]],
        )
        with patch("utils.rag.service.embed_texts", side_effect=EmbeddingError("provider unavailable")):
            result = search_knowledge("paper_fulltext", "pressure", options=self.options)
        self.assertEqual(result["retrieval"], "bm25")
        self.assertEqual(result["results"][0]["id"], "paper:1")
        self.assertIn("关键词检索", result["note"])


class StandalonePaperToolTests(unittest.TestCase):
    def test_returns_all_passages_in_source_order_without_splitting_or_opening_the_store(self):
        introduction = "Word " * 1000 + "end of introduction."
        passages = [
            Passage(introduction, "Introduction", "#S1"),
            Passage("A | 0.92", "Results", "#T1", "Model | Recall"),
            Passage("Last line of the appendix.", "Appendix", "#A1"),
        ]
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER) as lookup, patch(
            "utils.tools.arxiv_fulltext.get_arxiv_fulltext", return_value=(FULLTEXT[0], passages),
        ) as fetch, patch("utils.rag.service.open_knowledge") as store, patch(
            "utils.rag.chunking.split_passages",
        ) as split:
            result = read_arxiv_paper("2402.08954v1")

        lookup.assert_called_once_with("2402.08954v1")
        fetch.assert_called_once_with("2402.08954v1")
        store.assert_not_called()
        split.assert_not_called()
        self.assertEqual(result["mode"], "fulltext")
        self.assertEqual(result["paper"]["fulltext_url"], FULLTEXT[0])
        self.assertEqual([part["location"] for part in result["fulltext"]], ["#S1", "#T1", "#A1"])
        self.assertEqual([part["text"] for part in result["fulltext"]], [
            introduction, "Model | Recall\nA | 0.92", "Last line of the appendix.",
        ])

    def test_unavailable_version_cannot_be_returned_as_fulltext(self):
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER), patch(
            "utils.tools.arxiv_fulltext.get_arxiv_fulltext",
        ) as fetch:
            result = read_arxiv_paper("2402.08954v2")
            fetch.assert_not_called()
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("fulltext", result)


class PaperToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.options = RagConfig(enabled=True, db_path=Path(self.tmp.name) / "knowledge.sqlite")

    def test_temporary_read_creates_no_database_and_rejects_urls(self):
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER) as lookup, \
             patch("utils.rag.service.get_arxiv_fulltext", return_value=FULLTEXT), \
             patch("utils.rag.service.embed_texts") as embed:
            with self.assertRaises(ValueError):
                read_arxiv_passages("https://localhost/private", options=self.options, save_to_kb=False)
            lookup.assert_not_called()
            result = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=False, query="Recall")
            embed.assert_not_called()
        self.assertFalse(self.options.db_path.exists())
        self.assertEqual(result["results"][0]["citation_url"], FULLTEXT[0] + "#S4")

    def test_indexing_resumes_and_pinned_version_is_reused(self):
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER) as lookup, \
             patch("utils.rag.service.get_arxiv_fulltext", return_value=FULLTEXT) as fetch, \
             patch("utils.rag.service.embed_texts", side_effect=EmbeddingError("provider unavailable")):
            saved = read_arxiv_passages("2402.08954", options=self.options, save_to_kb=True)
        self.assertEqual(saved["ingest_status"], "pending")
        self.assertEqual((lookup.call_count, fetch.call_count), (1, 1))
        with patch("utils.rag.service.embed_texts") as embed:
            result = search_knowledge("paper_fulltext", "recall", options=self.options, paper_ids=["arxiv:2402.08954"])
            embed.assert_not_called()
        self.assertIn("92 percent", result["results"][0]["text"])
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper") as lookup, patch(
            "utils.rag.service.embed_texts", side_effect=lambda texts, **_: [[1.0, 2.0] for _ in texts],
        ) as embed:
            resumed = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
            calls = embed.call_count
            repeat = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
            lookup.assert_not_called()
        self.assertEqual(embed.call_count, calls)
        self.assertEqual(resumed["ingest_status"], "indexed")
        self.assertEqual(repeat["paper"]["ingested_at"], saved["paper"]["ingested_at"])
        metadata = search_knowledge("paper_metadata", "scientific papers", options=self.options)
        self.assertTrue(metadata["results"][0]["has_fulltext"])

    def test_latest_refresh_reports_new_version_and_respects_read_only(self):
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER), patch(
            "utils.rag.service.get_arxiv_fulltext", return_value=FULLTEXT,
        ), patch("utils.rag.service.embed_texts", side_effect=lambda texts, **_: [[1.0] for _ in texts]):
            read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
        newer = {**PAPER, "arxiv_id": "2402.08954v2", "url": "https://arxiv.org/abs/2402.08954v2"}
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=newer), patch(
            "utils.rag.service.get_arxiv_fulltext", return_value=("https://arxiv.org/html/2402.08954v2", FULLTEXT[1]),
        ):
            result = read_arxiv_passages("2402.08954", options=self.options, save_to_kb=False, refresh=True)
        self.assertEqual(result["paper"]["version"], 2)
        metadata = search_knowledge("paper_metadata", "searchable", options=self.options)
        self.assertEqual([row["version"] for row in metadata["results"]], [1])

    def test_arxiv_html_and_recursive_split_preserve_table_source(self):
        rows = "<tr><td>Model A</td><td>92%</td></tr>" * 300
        html = f"""<article><section id="S4"><h2>Results</h2><figure id="tab1"><table>
            <thead><tr><th>Model</th><th>Recall</th></tr></thead><tbody>{rows}</tbody></table>
            <figcaption>Table 1. Recall results.</figcaption></figure></section></article>"""
        passages = extract_html(html.encode())
        chunks = split_passages(passages, size=100, overlap=10)
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertEqual(chunk.locator, "#tab1")
            self.assertIn("Model | Recall", chunk.text)
            self.assertIn("Table 1.", chunk.text)
            self.assertLessEqual(estimated_tokens(chunk.text), 100)

    def test_missing_html_falls_back_to_versioned_pdf(self):
        def download(identifier, format_name):
            self.assertEqual(identifier, "2402.08954v1")
            if format_name == "html":
                raise FulltextError("HTML unavailable")
            return b"%PDF-fixture"

        with patch("utils.tools.arxiv_fulltext._download", side_effect=download), patch(
            "utils.tools.arxiv_fulltext.extract_pdf", return_value=[Passage("PDF evidence " * 20, "", "#page=5")],
        ):
            url, passages = get_arxiv_fulltext("2402.08954v1")
        self.assertEqual(url, "https://arxiv.org/pdf/2402.08954v1")
        self.assertEqual(passages[0].locator, "#page=5")


if __name__ == "__main__":
    unittest.main()
