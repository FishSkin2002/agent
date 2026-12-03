import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from utils import agent, config
from utils.config import RetrievalOptions
from utils.tools import arxiv, retrieval


class RetrievalTests(unittest.TestCase):
    def test_switches_are_independent_and_old_config_still_works(self):
        with TemporaryDirectory() as directory:
            settings = Path(directory) / "config.yaml"
            with patch.object(config, "CONFIG_FILE", settings):
                settings.write_text("tools:\n  arxiv: true\n", encoding="utf-8")
                self.assertEqual(config.load_config(), config.Config(arxiv_enabled=True))

                settings.write_text(
                    "tools:\n  arxiv: true\nretrieval:\n  rewrite: false\n  expand: true\n  hyde: true\n",
                    encoding="utf-8",
                )
                self.assertEqual(
                    config.load_config().retrieval, RetrievalOptions(expand=True, hyde=True)
                )

    def test_tool_exposes_only_enabled_preparation(self):
        for rewrite, expand, hyde in product((False, True), repeat=3):
            options = RetrievalOptions(rewrite=rewrite, expand=expand, hyde=hyde)
            with self.subTest(options=options):
                arguments = arxiv.arxiv_tool(options)["function"]["parameters"]["properties"]
                expected = []
                if rewrite:
                    expected.append("rewrite")
                if expand:
                    expected.append("expand")
                if hyde:
                    expected.append("hypothetical_abstract")

                if expected:
                    self.assertCountEqual(arguments["preparation"]["properties"], expected)
                else:
                    self.assertNotIn("preparation", arguments)

    def test_tool_only_uses_enabled_changes(self):
        query = 'all:"paper search"'
        preparation = {
            "rewrite": ["academic search"],
            "expand": [["scholarly information retrieval"]],
            "hypothetical_abstract": "A study of scholarly document search.",
            "hypothetical_terms": ["document search"],
        }
        paper = {"title": "Found"}
        cases = (
            (RetrievalOptions(), query, [], arxiv.MAX_RESULTS),
            (RetrievalOptions(rewrite=True), 'all:"academic search"', ["rewrite"], arxiv.MAX_RESULTS),
            (
                RetrievalOptions(expand=True), f'({query}) OR (all:"scholarly information retrieval")',
                ["expand"], arxiv.MAX_RESULTS,
            ),
            (RetrievalOptions(hyde=True), query, [], arxiv.HYDE_CANDIDATES),
        )
        for options, expected_query, expected_steps, count in cases:
            with self.subTest(options=options), patch.object(
                arxiv, "_query_arxiv", return_value=[paper],
            ) as fetch:
                result = arxiv.retrieve_arxiv(query, options=options, preparation=preparation)
                fetch.assert_called_once_with(expected_query, count, "relevance")
                self.assertEqual(result["papers"], [paper])
                self.assertEqual(result.get("retrieval_steps", []), expected_steps)

    def test_explicit_filters_apply_to_expanded_query_and_original_fallback(self):
        query = 'all:"paper search"'
        filters = "cat:cs.IR AND submittedDate:[202501010000 TO 202512312359]"
        filters_wrapped = f"({filters})"
        options = RetrievalOptions(rewrite=True, expand=True)
        preparation = {"expand": [["scholarly information retrieval"]]}
        with patch.object(arxiv, "_query_arxiv", side_effect=[[], [{"title": "Found"}]]) as fetch:
            result = arxiv.retrieve_arxiv(
                query, filters=filters, options=options, preparation=preparation,
            )
        self.assertEqual(result, {"papers": [{"title": "Found"}], "retrieval_steps": []})
        self.assertEqual(
            fetch.call_args_list[0].args[0],
            f'(({query}) OR (all:"scholarly information retrieval")) AND {filters_wrapped}',
        )
        self.assertEqual(fetch.call_args_list[1].args[0], f"({query}) AND {filters_wrapped}")

        exact = 'all:"paper search" AND au:Vaswani ANDNOT cat:cs.CV'
        with patch.object(arxiv, "_query_arxiv", return_value=[]) as fetch:
            result = arxiv.retrieve_arxiv(exact, options=options, preparation=preparation)
            fetch.assert_called_once_with(exact, arxiv.MAX_RESULTS, "relevance")
        self.assertEqual(result["retrieval_steps"], [])

    def test_hyde_reranks_real_papers_and_retains_chronological_sort(self):
        query = 'all:"paper search"'
        hypothetical = "Dense retrieval for scholarly documents."
        papers = [
            {"title": "Salinity", "abstract": "Ocean chemistry.", "url": "https://arxiv.org/abs/1"},
            {"title": "Retrieval", "abstract": "Dense search.", "url": "https://arxiv.org/abs/2"},
        ]
        options = RetrievalOptions(hyde=True)
        preparation = {"hypothetical_abstract": hypothetical}
        with patch.object(arxiv, "_query_arxiv", return_value=papers) as fetch, patch.object(
            retrieval, "_embedding_model",
        ) as model:
            model.return_value.embed.return_value = [(1, 0), (0, 1), (1, 0)]
            result = arxiv.retrieve_arxiv(
                query, max_results=1, options=options, preparation=preparation,
            )
            fetch.assert_called_once_with(query, arxiv.HYDE_CANDIDATES, "relevance")
            self.assertEqual(result, {
                "papers": [papers[1]], "retrieval_steps": ["bge_rerank"],
            })
            self.assertNotIn(hypothetical, json.dumps(result))
            model.return_value.embed.assert_called_once_with([
                hypothetical, "Salinity\nOcean chemistry.", "Retrieval\nDense search.",
            ])

            fetch.reset_mock()
            fetch.return_value = papers[:1]
            model.reset_mock()
            result = arxiv.retrieve_arxiv(
                query, max_results=1, sort_by="submittedDate", options=options, preparation=preparation,
            )
            fetch.assert_called_once_with(query, 1, "submittedDate")
            self.assertEqual(result, {"papers": papers[:1], "retrieval_steps": []})
            model.assert_not_called()

            fetch.reset_mock()
            fetch.return_value = papers
            result = arxiv.retrieve_arxiv(query, max_results=1, options=options)
            fetch.assert_called_once_with(query, arxiv.HYDE_CANDIDATES, "relevance")
            self.assertEqual(result, {"papers": papers[:1], "retrieval_steps": []})
            model.assert_not_called()

    def test_default_top_ten_is_selected_after_reranking_the_candidate_pool(self):
        options = RetrievalOptions(rewrite=True, expand=True, hyde=True)
        preparation = {"rewrite": ["dense retrieval"], "expand": [["document embeddings"]]}
        papers = [{"title": f"Paper {index}", "abstract": f"Abstract {index}"} for index in range(12)]
        expected_query = '(all:"dense retrieval") OR (all:"document embeddings")'
        with patch.object(arxiv, "_query_arxiv", return_value=papers) as fetch, patch.object(
            arxiv, "rank_passages", return_value=list(reversed(range(len(papers)))),
        ) as rank:
            lexical = arxiv.retrieve_arxiv("all:search", options=options, preparation=preparation)
            fetch.assert_called_once_with(expected_query, arxiv.HYDE_CANDIDATES, "relevance")
            self.assertEqual(lexical["papers"], papers[:10])
            rank.assert_not_called()

            fetch.reset_mock()
            preparation["hypothetical_abstract"] = "Dense retrieval for scholarly documents."
            ranked = arxiv.retrieve_arxiv("all:search", options=options, preparation=preparation)
            fetch.assert_called_once_with(expected_query, arxiv.HYDE_CANDIDATES, "relevance")
            rank.assert_called_once_with(preparation["hypothetical_abstract"], [
                f"{paper['title']}\n{paper['abstract']}" for paper in papers
            ])
            self.assertEqual(ranked["papers"], list(reversed(papers))[:10])
            self.assertEqual(ranked["retrieval_steps"], ["rewrite", "expand", "bge_rerank"])

    def test_embedding_failure_keeps_lexical_results(self):
        papers = [{"title": "First", "abstract": "Alpha"}, {"title": "Second", "abstract": "Beta"}]
        with patch.object(arxiv, "_query_arxiv", return_value=papers), patch.object(
            arxiv, "rank_passages", side_effect=retrieval.EmbeddingError("模型加载失败。")
        ):
            result = arxiv.retrieve_arxiv(
                "all:retrieval", max_results=1, options=RetrievalOptions(hyde=True),
                preparation={"hypothetical_abstract": "Hypothesis"},
            )
        self.assertEqual(result["papers"], papers[:1])
        self.assertEqual(result["retrieval_steps"], [])
        self.assertIn("按 arXiv 检索顺序返回", result["notes"][0])

    def test_tool_reports_each_query_before_sending_it(self):
        arguments = {
            "query": "all:retrieval",
            "filters": "cat:cs.IR",
            "preparation": {"rewrite": ["dense retrieval"], "expand": [["document embeddings"]]},
        }
        function = {"name": "search_arxiv", "arguments": json.dumps(arguments)}
        paper = {"title": "Found"}
        with patch.object(arxiv, "_query_arxiv", side_effect=[[], [paper]]) as fetch:
            search = agent._stream_search(function, RetrievalOptions(rewrite=True, expand=True))
            first = next(search)
            self.assertEqual(first, agent.Activity(
                "query", '((all:"dense retrieval") OR (all:"document embeddings")) AND (cat:cs.IR)',
            ))
            fetch.assert_not_called()

            fallback = next(search)
            self.assertEqual(fallback, agent.Activity("query", "(all:retrieval) AND (cat:cs.IR)"))
            fetch.assert_called_once_with(first.text, arxiv.MAX_RESULTS, "relevance")

            with self.assertRaises(StopIteration) as completed:
                next(search)
            self.assertEqual(fetch.call_args.args, (fallback.text, arxiv.MAX_RESULTS, "relevance"))
        self.assertEqual(completed.exception.value, {"papers": [paper], "retrieval_steps": []})
