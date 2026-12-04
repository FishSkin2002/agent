import json
import sqlite3
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.litsearch import (
    CORPUS_FILES, DATASET, DATASET_REVISION, QUERY_FILE, Query, evaluate, prepare_litsearch_data,
)
from utils.config import Config, RetrievalOptions


class LitSearchDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data_dir = Path(temporary.name) / "custom-data"

    def put_file(self, name, contents=b"fixture"):
        path = self.data_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def test_complete_dataset_does_not_contact_hugging_face(self):
        self.put_file(QUERY_FILE)
        expected = [self.put_file(name) for name in CORPUS_FILES]
        with patch("huggingface_hub.snapshot_download") as download:
            self.assertEqual(prepare_litsearch_data(self.data_dir), expected)
            download.assert_not_called()

    def test_first_run_downloads_pinned_query_and_corpus(self):
        def download_files(**arguments):
            for name in arguments["allow_patterns"]:
                self.put_file(name)

        with patch("huggingface_hub.snapshot_download", side_effect=download_files) as download:
            self.assertEqual(prepare_litsearch_data(self.data_dir), [self.data_dir / name for name in CORPUS_FILES])
        download.assert_called_once_with(
            repo_id=DATASET, repo_type="dataset", revision=DATASET_REVISION,
            local_dir=self.data_dir, allow_patterns=[QUERY_FILE, *CORPUS_FILES],
        )

    def test_partial_dataset_downloads_only_missing_or_empty_files(self):
        self.put_file(QUERY_FILE)
        for name in CORPUS_FILES[:-2]:
            self.put_file(name, b"existing")
        self.put_file(CORPUS_FILES[-2], b"")

        def download_files(**arguments):
            for name in arguments["allow_patterns"]:
                self.put_file(name)

        with patch("huggingface_hub.snapshot_download", side_effect=download_files) as download:
            prepare_litsearch_data(self.data_dir)
            prepare_litsearch_data(self.data_dir)

        self.assertEqual(download.call_count, 1)
        self.assertEqual(download.call_args.kwargs["allow_patterns"], list(CORPUS_FILES[-2:]))
        self.assertEqual((self.data_dir / CORPUS_FILES[0]).read_bytes(), b"existing")

    def test_complete_local_corpus_with_different_shards_is_reused(self):
        import pyarrow as pa
        from pyarrow.parquet import write_table

        self.put_file(QUERY_FILE)
        shard = self.put_file("corpus_clean/full-00000-of-00001.parquet")
        write_table(pa.table({"corpusid": [123]}), shard)
        with patch("tools.litsearch.PAPER_COUNT", 1), patch("huggingface_hub.snapshot_download") as download:
            self.assertEqual(prepare_litsearch_data(self.data_dir), [shard])
            download.assert_not_called()

    def test_network_failure_reports_download_error(self):
        with patch("huggingface_hub.snapshot_download", side_effect=OSError("network unavailable")):
            with self.assertRaisesRegex(ValueError, "无法从 Hugging Face 下载 LitSearch"):
                prepare_litsearch_data(self.data_dir)

    def test_download_that_leaves_files_missing_fails_before_indexing(self):
        with patch("huggingface_hub.snapshot_download"):
            with self.assertRaisesRegex(ValueError, QUERY_FILE):
                prepare_litsearch_data(self.data_dir)


class LitSearchTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE VIRTUAL TABLE papers USING fts5(title, abstract, tokenize='porter unicode61')")
        self.db.executemany(
            "INSERT INTO papers(rowid, title, abstract) VALUES (?, ?, ?)",
            [
                (1, "Alpha paper", "alpha"),
                (2, "Beta paper", "beta"),
                (3, "Shared paper", "alpha beta"),
            ],
        )
        self.question = Query(0, "alpha", 1, (2, 900001))

    def run_model(self, *responses, config=Config(), max_searches=5, with_usage=True):
        batches = iter(responses)
        requests = []

        def complete(messages, tools, *, tool_choice, include_usage, **kwargs):
            requests.append((deepcopy(messages), tool_choice, tools[0]["function"]["name"]))
            self.assertTrue(include_usage)
            response = next(batches)
            if isinstance(response, str):
                yield {"delta": {"content": response}, "finish_reason": "stop"}
            elif response is None:
                yield {"finish_reason": "tool_calls"}
            else:
                for index, arguments in enumerate(response):
                    name = tools[0]["function"]["name"]
                    if isinstance(arguments, tuple):
                        name, arguments = arguments
                    yield {"delta": {"tool_calls": [{
                        "index": index,
                        "id": f"{len(requests)}-{index}",
                        "function": {"name": name, "arguments": arguments},
                    }]}}
                yield {"finish_reason": "tool_calls"}
            if with_usage:
                yield {"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}

        with patch("utils.agent.stream_completion", side_effect=complete):
            report = evaluate(self.db, [self.question], config, mode="agent", max_searches=max_searches)
        return report, requests

    def test_real_harness_feeds_back_search_and_scores_the_models_own_ranking(self):
        report, requests = self.run_model(
            ['{"query": "alpha"}'], ['{"query": "beta"}'], '{"paper_ids": [2, 3, 1]}',
        )
        result = report["results"][0]
        prior = json.loads(requests[1][0][-1]["content"])
        self.assertEqual(prior["papers"][0], {"corpus_id": 1, "title": "Alpha paper", "abstract": "alpha"})
        self.assertEqual(result["first_step_retrieved_ids"], [1, 3])
        self.assertEqual(result["retrieved_ids"], [2, 3, 1])
        self.assertEqual(result["cumulative_retrieved_ids"], [1, 3, 2])
        for cutoff in (5, 20):
            self.assertEqual(result[f"first_step_recall@{cutoff}"], 0.0)
            self.assertEqual(result[f"final_recall@{cutoff}"], 0.5)
        self.assertEqual(result["cumulative_recall"], 0.5)
        self.assertEqual(report["metrics"]["all"]["average_tool_calls"], 2.0)
        self.assertEqual(report["metrics"]["all"]["token_usage"]["total_tokens"], 36)
        self.assertGreater(result["elapsed_seconds"], 0)
        self.assertIsNone(result["final_output_error"])
        self.assertEqual([request[1] for request in requests], ["auto", "auto", "auto"])
        self.assertNotIn("900001", json.dumps(requests))

    def test_configurable_budget_applies_across_rounds_and_in_a_batch(self):
        for budget in (1, 3, 5, 10):
            with self.subTest(budget=budget):
                calls = ['{"query": "alpha"}']
                report, requests = self.run_model(
                    *([calls] * (budget - 1)), calls + ['{"query": "beta"}'],
                    '{"paper_ids": [1, 3]}', max_searches=budget,
                )
                result = report["results"][0]
                self.assertEqual(report["max_searches_per_query"], budget)
                self.assertEqual(result["tool_calls"], budget)
                self.assertEqual(len(result["searches"]), budget)
                self.assertEqual(result["cumulative_retrieved_ids"], [1, 3])
                messages, tool_choice, _ = requests[-1]
                self.assertEqual(tool_choice, "none")
                self.assertIn("error", json.loads(messages[-1]["content"]))
                self.assertEqual(report["metrics"]["all"]["tool_call_error_rate"], 0.0)

    def test_tool_error_is_visible_to_agent_and_counted_after_recovery(self):
        report, requests = self.run_model(["{"], ['{"query": "beta"}'], '{"paper_ids": [2, 3]}')
        result = report["results"][0]
        self.assertIn("error", json.loads(requests[1][0][-1]["content"]))
        self.assertIsNotNone(result["searches"][0]["error"])
        self.assertEqual(result["first_step_recall@20"], 0)
        self.assertEqual(result["final_recall@20"], 0.5)
        self.assertEqual(report["metrics"]["all"]["tool_call_error_rate"], 0.5)

    def test_disabled_tool_does_not_consume_the_search_budget(self):
        report, requests = self.run_model(
            [("search_other", "{}")], ['{"query": "beta"}'], '{"paper_ids": [2, 3]}', max_searches=1,
        )
        result = report["results"][0]
        self.assertIn("error", json.loads(requests[1][0][-1]["content"]))
        self.assertEqual([request[1] for request in requests], ["auto", "auto", "none"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["cumulative_retrieved_ids"], [2, 3])
        self.assertEqual(report["metrics"]["all"]["tool_call_error_rate"], 0.0)

    def test_invalid_final_output_does_not_get_replaced_by_retriever_output(self):
        report, _ = self.run_model(['{"query": "beta"}'], "No valid JSON", with_usage=False)
        result = report["results"][0]
        self.assertEqual(result["final_recall@20"], 0)
        self.assertEqual(result["cumulative_recall"], 0.5)
        self.assertEqual(result["retrieved_ids"], [])
        self.assertEqual(report["final_output_errors"], 1)
        self.assertIsNone(result["token_usage"]["total_tokens"])
        self.assertEqual(result["token_usage"]["model_calls_with_usage"], 0)

    def test_invalid_tool_message_keeps_past_candidates_and_records_an_error(self):
        report, _ = self.run_model(['{"query": "beta"}'], None)
        result = report["results"][0]
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["first_step_recall@20"], 0.5)
        self.assertEqual(result["final_recall@20"], 0)
        self.assertEqual(result["cumulative_recall"], 0.5)
        self.assertIsNotNone(result["error"])
        self.assertEqual(report["tool_call_errors"], 1)

    def test_oversized_ranking_only_scores_unique_retrieved_papers_within_budget(self):
        self.db.executemany(
            "INSERT INTO papers(rowid, title, abstract) VALUES (?, 'Test paper', 'budget')",
            [(i,) for i in range(100, 125)],
        )
        self.question = Query(0, "budget", 1, (115,))
        ranking = [900001, 119, 119, *reversed(range(100, 119)), 120]
        report, _ = self.run_model(['{"query": "budget"}'], json.dumps({"paper_ids": ranking}))
        result = report["results"][0]
        self.assertEqual(len(result["first_step_retrieved_ids"]), 20)
        self.assertEqual(result["final_ranked_ids"][:5], [None, 119, None, 118, 117])
        self.assertEqual(result["retrieved_ids"], list(reversed(range(102, 120))))
        self.assertEqual(result["final_recall@5"], 0.0)
        self.assertEqual(result["final_recall@20"], 1.0)
        self.assertEqual(report["final_output_errors"], 1)

    def test_agent_can_request_hyde_and_receive_reranked_results(self):
        config = Config(retrieval=RetrievalOptions(hyde=True))
        with patch("tools.litsearch.rank_passages", return_value=[1, 0]) as rank:
            report, requests = self.run_model(
                ['{"query": "alpha", "preparation": {"hypothetical_abstract": "A paper about alpha."}}'],
                '{"paper_ids": [1, 3]}', config=config,
            )
        rank.assert_called_once()
        result = report["results"][0]
        self.assertEqual(result["first_step_retrieved_ids"], [3, 1])
        self.assertEqual(result["retrieved_ids"], [1, 3])
        self.assertEqual(result["searches"][0]["retrieval_steps"], ["hyde_rerank"])
        self.assertEqual(requests[0][2], "search_arxiv")

    def test_agent_with_one_search_still_submits_its_final_ranking(self):
        report, requests = self.run_model(['{"query": "beta"}'], '{"paper_ids": [3, 2]}', max_searches=1)
        result = report["results"][0]
        self.assertEqual(report["max_searches_per_query"], 1)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual([request[1] for request in requests], ["auto", "none"])
        self.assertEqual(result["first_step_retrieved_ids"], [2, 3])
        self.assertEqual(result["final_ranked_ids"], [3, 2])
        self.assertIsNone(result["final_output_error"])
