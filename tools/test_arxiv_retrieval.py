import json
import unittest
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

    def test_planner_only_uses_enabled_changes(self):
        query = 'all:"paper search"'
        model_output = {
            "rewrite": ["academic search"],
            "expand": [["scholarly information retrieval"]],
            "hypothetical_abstract": "A study of scholarly document search.",
        }
        with patch.object(retrieval, "_plan_json", return_value=model_output) as planner:
            plan = retrieval.plan_search(query, "", RetrievalOptions(), use_hyde=False)
            self.assertEqual(plan, retrieval.SearchPlan(query))
            planner.assert_not_called()

            plan = retrieval.plan_search(query, "", RetrievalOptions(rewrite=True), use_hyde=False)
            self.assertEqual(plan, retrieval.SearchPlan('all:"academic search"'))

            plan = retrieval.plan_search(query, "", RetrievalOptions(expand=True), use_hyde=False)
            self.assertEqual(
                plan.query, '(all:"paper search") OR (all:"scholarly information retrieval")'
            )
            self.assertFalse(plan.hypothetical_abstract)

            plan = retrieval.plan_search(query, "", RetrievalOptions(hyde=True), use_hyde=True)
            self.assertEqual(plan.query, query)
            self.assertEqual(plan.hypothetical_abstract, model_output["hypothetical_abstract"])

    def test_explicit_filters_apply_to_expanded_query_and_original_fallback(self):
        query = 'all:"paper search"'
        filters = "cat:cs.IR AND submittedDate:[202501010000 TO 202512312359]"
        filters_wrapped = f"({filters})"
        with patch.object(
            retrieval, "_plan_json", return_value={"expand": [["scholarly information retrieval"]]}
        ), patch.object(arxiv, "_query_arxiv", side_effect=[[], [{"title": "Found"}]]) as fetch:
            result = arxiv.retrieve_arxiv(
                query, filters=filters, question="", options=RetrievalOptions(expand=True)
            )
        self.assertEqual(result, {"papers": [{"title": "Found"}]})
        self.assertEqual(
            fetch.call_args_list[0].args[0],
            f'(({query}) OR (all:"scholarly information retrieval")) AND {filters_wrapped}',
        )
        self.assertEqual(fetch.call_args_list[1].args[0], f"({query}) AND {filters_wrapped}")

        exact = 'all:"paper search" AND au:Vaswani ANDNOT cat:cs.CV'
        with patch.object(retrieval, "_plan_json") as planner:
            plan = retrieval.plan_search(
                exact, "", RetrievalOptions(rewrite=True, expand=True), use_hyde=False
            )
        self.assertEqual(plan.query, exact)
        planner.assert_not_called()

    def test_hyde_reranks_real_papers_and_retains_chronological_sort(self):
        query = 'all:"paper search"'
        hypothetical = "Dense retrieval for scholarly documents."
        papers = [
            {"title": "Salinity", "abstract": "Ocean chemistry.", "url": "https://arxiv.org/abs/1"},
            {"title": "Retrieval", "abstract": "Dense search.", "url": "https://arxiv.org/abs/2"},
        ]
        with patch.object(
            retrieval, "_plan_json", return_value={"hypothetical_abstract": hypothetical}
        ) as planner, patch.object(arxiv, "_query_arxiv", return_value=papers) as fetch, patch.object(
            retrieval, "_embedding_model"
        ) as model:
            model.return_value.embed.return_value = [(1, 0), (0, 1), (1, 0)]
            result = arxiv.retrieve_arxiv(
                query, max_results=1, question="", options=RetrievalOptions(hyde=True)
            )
            fetch.assert_called_once_with(query, arxiv.HYDE_CANDIDATES, "relevance")
            self.assertEqual(result, {"papers": [papers[1]]})
            self.assertNotIn(hypothetical, json.dumps(result))
            model.return_value.embed.assert_called_once_with([
                hypothetical, "Salinity\nOcean chemistry.", "Retrieval\nDense search.",
            ])

            fetch.reset_mock()
            fetch.return_value = papers[:1]
            planner.reset_mock()
            model.reset_mock()
            result = arxiv.retrieve_arxiv(
                query, max_results=1, sort_by="submittedDate", question="",
                options=RetrievalOptions(hyde=True),
            )
            fetch.assert_called_once_with(query, 1, "submittedDate")
            self.assertEqual(result, {"papers": papers[:1]})
            planner.assert_not_called()
            model.assert_not_called()

    def test_embedding_failure_keeps_lexical_results(self):
        papers = [{"title": "First", "abstract": "Alpha"}, {"title": "Second", "abstract": "Beta"}]
        with patch.object(
            arxiv, "plan_search", return_value=retrieval.SearchPlan("all:retrieval", "Hypothesis")
        ), patch.object(arxiv, "_query_arxiv", return_value=papers), patch.object(
            arxiv, "rank_passages", side_effect=retrieval.EmbeddingError("模型加载失败。")
        ):
            result = arxiv.retrieve_arxiv(
                "all:retrieval", max_results=1, question="", options=RetrievalOptions(hyde=True)
            )
        self.assertEqual(result["papers"], papers[:1])
        self.assertIn("按 arXiv 检索顺序返回", result["notes"][0])

    def test_options_and_question_reach_search_tool(self):
        query = "帮我找一些有关论文检索的研究"
        messages = [{"role": "user", "content": query}]
        options = RetrievalOptions(rewrite=True, expand=True, hyde=True)
        tool_call = {
            "index": 0, "id": "call_1",
            "function": {"name": "search_arxiv", "arguments": '{"query":"all:retrieval"}'},
        }
        with patch.object(agent, "stream_completion", side_effect=[
            iter([{"delta": {"tool_calls": [tool_call]}, "finish_reason": "tool_calls"}]),
            iter([{"delta": {"content": "找到以下论文。"}, "finish_reason": "stop"}]),
        ]), patch.object(agent, "retrieve_arxiv", return_value={"papers": []}) as search:
            self.assertEqual(
                list(agent.stream_turn(messages, arxiv_enabled=True, retrieval=options)),
                [agent.Activity("tool", "search_arxiv（arXiv 论文检索）"), "找到以下论文。"],
            )
        search.assert_called_once_with(
            query="all:retrieval", question=query, options=options, model=config.ModelConfig()
        )
