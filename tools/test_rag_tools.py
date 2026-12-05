import json
import unittest
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from utils.config import RagConfig, RetrievalOptions
from utils.document import Passage
from utils.rag.chunking import estimated_tokens, split_passages
from utils.rag.knowledge import Document, open_knowledge, save_document
from utils.tools.arxiv_fulltext import FulltextError, extract_html, get_arxiv_fulltext, read_arxiv_paper
from utils.tools.current_time import get_current_time
from utils.tools.google import GoogleSearchError, google_tool, search_google
from utils.tools.rag import knowledge_tool, read_arxiv_passages, search_knowledge
from utils.tools.retrieval import EMBEDDING_DIMENSIONS, EmbeddingError, RerankError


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


def qdrant_reply(result):
    return BytesIO(json.dumps({"status": "ok", "result": result}).encode())


def fulltext_point(text, *, ordinal=0):
    series = "arxiv:2402.08954"
    document = Document(series + "v1", "paper", "Paper title", "The first abstract.", series=series, version=1)
    paper = {**asdict(document), "metadata": json.dumps({"fulltext_url": FULLTEXT[0]}), "ingested_at": "2026-01-01"}
    return {
        "id": f"point-{ordinal}",
        "payload": {
            "paper": paper, "version_id": document.id, "ordinal": ordinal,
            "chunker_version": "recursive-v1", "heading": "Results", "locator": "#S4", "text": text,
        },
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

    def seed(self, document):
        with open_knowledge(self.options.db_path, writable=True) as db, db:
            save_document(db, document)

    def test_hybrid_search_fuses_keywords_and_hyde_before_reranking_original_question(self):
        options = replace(self.options, general=False, paper_metadata=False)
        switches = RetrievalOptions(rewrite=True, expand=True, hyde=True)
        question = "怎样从阳光制取燃料？"
        preparation = {
            "rewrite": ["solar fuel"], "expand": [["carbon fixation"]],
            "hypothetical_abstract": "The photochemical device converts sunlight into fuel.",
        }
        early = fulltext_point("Mention of fuel.", ordinal=0)
        best = fulltext_point("The device binds carbon using sunlight.", ordinal=1)
        responses = [{}, {"count": 2}, {"points": [early, best]}]
        with patch("utils.rag.qdrant.urlopen", side_effect=[qdrant_reply(value) for value in responses]) as api, patch(
            "utils.rag.service.embed_texts", return_value=[[1.0] * EMBEDDING_DIMENSIONS] * 4,
        ) as embed, patch("utils.tools.retrieval.read_env", side_effect=lambda name: (
            "test-key" if name == "DASHSCOPE_API_KEY" else ""
        )), patch("utils.tools.retrieval.urlopen", return_value=BytesIO(json.dumps({
            "output": {"results": [{"index": 1}]},
        }).encode())) as rerank:
            response = search_knowledge(
                "paper_fulltext", question, options=options, retrieval=switches, preparation=preparation,
                published_after="2026-01-01", max_results=1,
            )
        self.assertEqual(embed.call_args.args[0], [
            question, "solar fuel", "carbon fixation", preparation["hypothetical_abstract"],
        ])
        request = api.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/points/query"))
        payload = json.loads(request.data)
        self.assertEqual(payload["query"], {"fusion": "rrf"})
        self.assertEqual([leg["query"]["text"] for leg in payload["prefetch"][:3]], [
            question, "solar fuel", "carbon fixation",
        ])
        self.assertEqual(len(payload["prefetch"][3:]), 4)
        self.assertTrue(all(leg["filter"] == payload["prefetch"][0]["filter"] for leg in payload["prefetch"]))
        self.assertGreater(payload["limit"], 1)
        rerank_request = rerank.call_args.args[0]
        self.assertTrue(rerank_request.full_url.endswith("/services/rerank/text-rerank/text-rerank"))
        self.assertEqual(json.loads(rerank_request.data)["input"]["query"], question)
        self.assertEqual(response["retrieval_steps"], ["rewrite", "expand", "hyde_recall", "rrf", "rerank"])
        self.assertEqual(response["results"][0]["text"], best["payload"]["text"])

    def test_schema_exposes_only_configured_preparation_for_fulltext(self):
        switches = RetrievalOptions(expand=True, hyde=True)
        tool = knowledge_tool(self.options, switches)
        properties = tool["function"]["parameters"]["properties"]
        self.assertEqual(set(properties["preparation"]["properties"]), {"expand", "hypothetical_abstract"})
        tool = knowledge_tool(replace(self.options, paper_fulltext=False), switches)
        self.assertNotIn("preparation", tool["function"]["parameters"]["properties"])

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
        self.seed(Document(series + "v1", "paper", "Paper title", "The first abstract.", series=series, version=1))
        self.seed(Document(series + "v2", "paper", "Paper title", "The revised abstract.", series=series, version=2))
        facet = {"hits": [{"value": series + "v1", "count": 2}]}
        scroll = {
            "points": [fulltext_point("tail " * 400, ordinal=1), fulltext_point("first page", ordinal=0)],
            "next_page_offset": None,
        }
        responses = [{}, facet, {}, facet, scroll, {}, facet, scroll, {}, facet]
        with patch("utils.rag.qdrant.urlopen", side_effect=[qdrant_reply(value) for value in responses]), patch(
            "utils.rag.service.embed_texts",
        ) as embed:
            metadata = search_knowledge("paper_metadata", "paper title", options=self.options)["results"][0]
            version = metadata["fulltext_versions"][0]
            first = search_knowledge("paper_fulltext", options=self.options, paper_ids=[series], max_results=1)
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

    def test_fulltext_falls_back_to_bm25_and_preserves_recall_order_if_providers_fail(self):
        responses = [{}, {"count": 1}, {"points": [
            fulltext_point("Pressure value was 14."), fulltext_point("14 atm.", ordinal=1),
        ]}]
        with patch("utils.rag.qdrant.urlopen", side_effect=[qdrant_reply(value) for value in responses]) as api, patch(
            "utils.rag.service.embed_texts", side_effect=EmbeddingError("provider unavailable"),
        ), patch("utils.rag.service.rerank_passages", side_effect=RerankError("provider unavailable")):
            result = search_knowledge("paper_fulltext", "pressure", options=self.options, preparation={
                "rewrite": ["barometer"], "expand": [["atmosphere"]], "hypothetical_abstract": "A hypothetical result.",
            })
        self.assertEqual(json.loads(api.call_args.args[0].data)["using"], "lexical")
        self.assertEqual(result["retrieval"], "bm25")
        self.assertEqual(result["results"][0]["text"], "Pressure value was 14.")
        self.assertIn("关键词检索", result["note"])
        self.assertIn("召回排名", result["note"])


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
        factory = patch("utils.rag.service.QdrantFulltext")
        store = factory.start().return_value
        self.addCleanup(factory.stop)
        worker_factory = patch("utils.rag.vectorization.QdrantFulltext", return_value=store)
        worker_factory.start()
        self.addCleanup(worker_factory.stop)
        point = fulltext_point(FULLTEXT[1][0].text)
        store.missing_vectors.side_effect = [iter([point]), iter([point]), iter([])]
        store.versions.return_value = {"arxiv:2402.08954v1": 1}
        store.chunks.return_value = [point["payload"]]
        store.has_vectors.return_value = False
        store.search.return_value = [point["payload"]]
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER) as lookup, \
             patch("utils.rag.service.get_arxiv_fulltext", return_value=FULLTEXT) as fetch, \
             patch("utils.rag.vectorization.embed_texts", side_effect=EmbeddingError("provider unavailable")):
            saved = read_arxiv_passages("2402.08954", options=self.options, save_to_kb=True)
        self.assertEqual(saved["ingest_status"], "failed")
        self.assertEqual((lookup.call_count, fetch.call_count), (1, 1))
        with patch("utils.rag.service.embed_texts") as embed:
            result = search_knowledge("paper_fulltext", "recall", options=self.options, paper_ids=["arxiv:2402.08954"])
            embed.assert_not_called()
        self.assertIn("92 percent", result["results"][0]["text"])
        with patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper") as lookup, patch(
            "utils.rag.vectorization.embed_texts", side_effect=lambda texts, **_: [[1.0] * EMBEDDING_DIMENSIONS for _ in texts],
        ) as embed:
            resumed = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
            calls = embed.call_count
            repeat = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
            lookup.assert_not_called()
        self.assertEqual(embed.call_count, calls)
        self.assertEqual(resumed["ingest_status"], "indexed")
        self.assertEqual(repeat["paper"]["ingested_at"], saved["paper"]["ingested_at"])
        store.save.assert_called_once()
        store.save_vectors.assert_called_once()
        metadata = search_knowledge("paper_metadata", "scientific papers", options=self.options)
        self.assertTrue(metadata["results"][0]["has_fulltext"])

    def test_first_save_creates_bm25_index_and_keeps_text_when_embedding_fails(self):
        replies = [
            HTTPError("http://127.0.0.1:6333/collections/paper_fulltext", 404, "missing", {}, None),
            qdrant_reply(True), qdrant_reply({}), *[qdrant_reply({}) for _ in range(5)],
            qdrant_reply({"points": [fulltext_point("Evidence")], "next_page_offset": None}),
        ]
        with patch("utils.rag.qdrant.urlopen", side_effect=replies) as api, patch(
            "utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER,
        ), patch("utils.rag.service.get_arxiv_fulltext", return_value=FULLTEXT), patch(
            "utils.rag.vectorization.embed_texts", side_effect=EmbeddingError("provider unavailable"),
        ):
            result = read_arxiv_passages("2402.08954v1", options=self.options, save_to_kb=True)
        self.assertEqual(result["ingest_status"], "failed")
        requests = [call.args[0] for call in api.call_args_list]
        indexes = [json.loads(request.data) for request in requests if "/index?" in request.full_url]
        lexical = next(index["field_schema"] for index in indexes if index["field_name"] == "lexical")
        self.assertTrue(lexical["scoring"])
        write = next(request for request in requests if "/points?" in request.full_url)
        payload = json.loads(write.data)
        self.assertEqual(payload["update_mode"], "insert_only")
        self.assertEqual(payload["points"][0]["vector"], {})
        self.assertIn("92 percent", payload["points"][0]["payload"]["text"])
        with open_knowledge(self.options.db_path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 0)

    def test_latest_refresh_reports_new_version_and_respects_read_only(self):
        factory = patch("utils.rag.service.QdrantFulltext")
        store = factory.start().return_value
        self.addCleanup(factory.stop)
        worker_factory = patch("utils.rag.vectorization.QdrantFulltext", return_value=store)
        worker_factory.start()
        self.addCleanup(worker_factory.stop)
        store.chunks.return_value = []
        store.missing_vectors.return_value = iter([])
        store.versions.return_value = {"arxiv:2402.08954v1": 1}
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
