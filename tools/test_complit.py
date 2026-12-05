import csv
import io
import json
import sqlite3
import sys
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError, URLError

import eval_complit
from utils.agent import Activity, stream_turn
from utils.complit import (
    DATASET, SETTINGS, DatasetVersionError, Sample, evaluate_sample, load_samples, normalize_arxiv, parse_answer,
    resolve_revision,
)
from utils.complit_metrics import summarize_metrics
from utils.config import (
    Config, ConfigError, ContextCompressionConfig, ContextManagementConfig, RagConfig, RetrievalOptions, _parse_config,
)
from utils.llm import ContextLimitError, ModelError
from utils.observability import emit_agent_event, tool_content_digest
from utils.rag.qdrant import QdrantFulltext
from utils.tools.arxiv import SEARCH_ARXIV, ArxivSearchError
from utils.tools.arxiv_fulltext import READ_ARXIV
from utils.tools.current_time import CURRENT_TIME
from utils.tools.google import SEARCH_GOOGLE
from utils.tools.rag import SEARCH_KNOWLEDGE
from utils.tools.task_knowledge import RELEASE_KNOWLEDGE, RETAIN_KNOWLEDGE


SHA = "a" * 40
GOLD = "2401.01234"
QUESTION = "Find a paper with the requested method."
SAMPLE = Sample("standard-1", "standard", "cs", (QUESTION,), "Reference", GOLD)
UNMET = replace(SAMPLE, id="unmet-1", setting="unmet")


def answer(title="Reference", identifier=GOLD, rationale="The method matches."):
    return json.dumps({"title": title, "arxiv_id": identifier, "rationale": rationale, "confidence": "high"})


def mock_reply(text):
    def stream(history, **kwargs):
        history.append({"role": "assistant", "content": text})
        yield text

    return stream


def choices(text):
    return iter([{"delta": {"content": text}}, {"finish_reason": "stop"}])


def arxiv_call():
    return iter([
        {"delta": {"content": "Initial thought: " + answer()}},
        {"delta": {"tool_calls": [{
            "index": 0, "id": "search-1", "function": {"name": SEARCH_ARXIV, "arguments": '{"query":"test"}'},
        }]}},
        {"finish_reason": "tool_calls"},
    ])


class DataTests(unittest.TestCase):
    def test_all_settings_use_pinned_test_split_and_filter_before_sampling(self):
        def dataset(_, subset, **kwargs):
            rows = [{
                "id": f"{subset}-{index}", "domain": domain, "setting": subset, "answerable": subset != "unmet",
                "question": QUESTION, "paper": {"title": "Reference", "arxiv_id": "2401.01234v3"},
                "conversation": {"turns": [{"utterance": "Opening"}, {"utterance": "Follow-up"}]},
            } for index, domain in enumerate(("math", "cs", "cs", "cs"))]
            return SimpleNamespace(hash=SHA, download_and_prepare=Mock(), as_dataset=lambda *, split: rows)

        loader = Mock(side_effect=dataset)
        with patch.dict(sys.modules, datasets=SimpleNamespace(load_dataset_builder=loader)):
            samples = load_samples("all", "cs", 2, 42, SHA)
            self.assertEqual(samples, load_samples("all", "cs", 2, 42, SHA))
            self.assertNotEqual(samples, load_samples("all", "cs", 2, 43, SHA))
        self.assertEqual(loader.call_args_list[:4], [
            call(DATASET, setting, revision=SHA) for setting in SETTINGS
        ])
        self.assertEqual([row.setting for row in samples], [setting for setting in SETTINGS for _ in range(2)])
        self.assertTrue(all(row.domain == "cs" and row.arxiv_id == GOLD for row in samples))
        self.assertEqual(samples[0].utterances, (QUESTION,))
        self.assertEqual(samples[4].utterances, ("Opening", "Follow-up"))
        self.assertFalse(samples[-1].answerable)

    def test_reject_cache_fallback_to_a_different_commit(self):
        builder = Mock(hash="b" * 40)
        with patch.dict(sys.modules, datasets=SimpleNamespace(load_dataset_builder=lambda *args, **kwargs: builder)):
            with self.assertRaises(DatasetVersionError):
                load_samples("standard", None, 1, 0, SHA)
        builder.download_and_prepare.assert_not_called()

    def test_resolve_branch_to_commit(self):
        api = Mock()
        api.dataset_info.return_value.sha = SHA
        with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(HfApi=lambda: api)):
            self.assertEqual(resolve_revision("main"), SHA)
            self.assertEqual(resolve_revision(SHA), SHA)
        api.dataset_info.assert_called_once_with(DATASET, revision="main", timeout=30)


class ScoringTests(unittest.TestCase):
    def evaluate(self, text, sample=SAMPLE, stream=None):
        with patch("utils.complit.stream_turn", stream or mock_reply(text)):
            return evaluate_sample(sample, Config())

    def test_extract_json_and_arxiv_variants(self):
        for value in (" arXiv: 2401.01234v3 ", "https://arxiv.org/pdf/2401.01234v3.pdf?x=1",
                      "https://www.arxiv.org/html/2401.01234v1#text"):
            self.assertEqual(normalize_arxiv(value), GOLD)
        self.assertEqual(normalize_arxiv("https://arxiv.org/abs/hep-th/9901001v4"), "hep-th/9901001")
        for value in (None, 1, "https://example.org/abs/2401.01234", "2401.01234 and 2401.00001"):
            self.assertEqual(normalize_arxiv(value), "")
        text = 'Earlier: {"title":"Draft"}\n```json\n' + answer(rationale='Quote {"title":"inside"}') + '\n```'
        self.assertEqual(parse_answer(text)["title"], "Reference")
        self.assertIsNone(parse_answer('No answer {"title":'))
        self.assertIsNone(parse_answer('[{"title":"inside an array"}]'))

    def test_answerable_correct_wrong_missing_and_invalid(self):
        self.assertTrue(self.evaluate(answer(identifier="arxiv:2401.01234v3"))["correct"])
        self.assertEqual(self.evaluate(answer(identifier="2401.00000"))["failure_type"], "wrong_paper")
        self.assertFalse(self.evaluate(answer(identifier="nonsense"))["valid_answer"])
        self.assertEqual(self.evaluate('{"title":null}')["failure_type"], "invalid_answer")
        self.assertEqual(self.evaluate('{"title":')["failure_type"], "invalid_answer")

    def test_unmet_official_and_strict(self):
        for title, identifier, rationale, correct, strict, outcome in (
            ("", "", "No paper meets every requirement.", True, True, "no_match"),
            ("", "", "No paper met all requirements.", True, True, "no_match"),
            ("", "", "No overlapping paper met all requirements.", True, True, "no_match"),
            ("None", "", "No paper meets every requirement.", True, False, "unconfirmed_abstention"),
            ("Reference", GOLD, "It does not meet the length requirement.", True, False, "unsuitable_paper"),
            ("Reference", GOLD, "This paper satisfies everything.", False, False, "unsuitable_paper"),
            ("", "", "I cannot comply with this request.", False, False, "model_refusal"),
            ("", "", "The search service timed out.", False, False, "tool_failure"),
            ("", "", "", False, False, "invalid_answer"),
        ):
            with self.subTest(rationale=rationale):
                row = self.evaluate(answer(title, identifier, rationale), UNMET)
                self.assertEqual((row["correct"], row["strict_abstention"], row["unmet_outcome"]),
                                 (correct, strict, outcome))
        self.assertEqual(self.evaluate("I cannot help with that.", UNMET)["failure_type"], "model_refusal")

    def test_incomplete_tool_and_model_failures_are_not_abstentions(self):
        def failed_search(history, **kwargs):
            emit_agent_event("tool_call", name=SEARCH_ARXIV)
            emit_agent_event("tool_result", name=SEARCH_ARXIV, result={"error": "unavailable"})
            yield from mock_reply(answer("", "", "No matching paper exists."))(history)

        row = self.evaluate("", UNMET, failed_search)
        self.assertEqual(row["failure_type"], "tool_failure")
        self.assertFalse(row["correct"])
        for error, category in ((ModelError("secret"), "model_failure"),
                                (ContextLimitError("secret"), "context_limit"), (RuntimeError("secret"), "execution_error")):
            row = self.evaluate("", UNMET, Mock(side_effect=error))
            self.assertEqual(row["failure_type"], category)
            self.assertTrue(row["execution_failed"])
            self.assertFalse(row["strict_abstention"])
            self.assertNotIn("secret", str(row))


class AgentTests(unittest.TestCase):
    def test_sample_state_and_no_future_message_or_gold(self):
        cumulative = replace(SAMPLE, id="cumulative-1", setting="cumulative", utterances=("Opening", "Later", "Commit"))
        config = Config()
        calls = []

        def stream(history, **kwargs):
            notes = kwargs["retained_knowledge"]
            prompt = history[-1]["content"]
            calls.append((history, notes, kwargs["history_compression"], prompt, len(history)))
            if "Later" == prompt:
                self.assertEqual(notes["state"], {"note": "retained"})
            if not notes:
                notes["state"] = {"note": "retained"}
            final = answer() if "Commit" in prompt else answer(identifier="2401.99999")
            yield Activity("reasoning", "internal")
            yield from mock_reply(final)(history)

        with patch("utils.complit.stream_turn", stream):
            first = evaluate_sample(cumulative, config)
            second = evaluate_sample(SAMPLE, config)
        self.assertTrue(first["correct"])
        self.assertFalse(second["correct"])
        self.assertEqual([item[4] for item in calls], [1, 3, 5, 1])
        for index in (1, 2):
            for state in range(3):
                self.assertIs(calls[index][state], calls[0][state])
        for state in range(3):
            self.assertIsNot(calls[3][state], calls[0][state])
        self.assertNotIn("Later", calls[0][3])
        self.assertNotIn("Commit", calls[1][3])
        self.assertTrue(all(GOLD not in item[3] and "Reference" not in item[3] for item in calls))
        self.assertTrue(all("internal" not in turn["visible_answer"] for turn in first["turns"]))

    def test_retries_count_actual_calls_and_only_final_answer_is_scored(self):
        final = answer(identifier="2401.99999")
        atom = f'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/{GOLD}v2</id></entry></feed>'
        response = io.BytesIO(atom.encode())
        with (
            patch("utils.agent.stream_completion", side_effect=[arxiv_call(), choices(final)]),
            patch("utils.tools.arxiv.urlopen", side_effect=[URLError(TimeoutError()), response]) as http,
            patch("utils.tools.arxiv._next_request_at", 0),
            patch("utils.tools.arxiv.time.sleep"),
        ):
            row = evaluate_sample(SAMPLE, Config(arxiv_enabled=True))

        self.assertEqual(http.call_count, 2)
        self.assertEqual(row["raw_final_answer"], final)
        self.assertIn("Initial thought", row["turns"][0]["visible_answer"])
        self.assertFalse(row["correct"])
        observed = row["retrieval"]
        self.assertEqual(observed["logical_retrieval_calls"], 1)
        self.assertEqual(observed["network_requests"], 2)
        self.assertEqual(observed["search_retries"], 1)
        self.assertEqual(observed["network_retries"], 1)
        self.assertEqual(observed["retry_triggered_calls"], 1)
        self.assertEqual(observed["retry_recovered_calls"], 1)
        self.assertEqual(observed["errors_by_kind"], {"timeout": 1})
        self.assertEqual(observed["non_retryable_errors"], 0)
        self.assertTrue(observed["reference_recalled"])
        self.assertFalse(observed["final_reference_hit"])

    def test_retry_exhaustion_is_measured_and_invalidates_abstention(self):
        with (
            patch("utils.agent.stream_completion", side_effect=[arxiv_call(), choices(answer("", "", "No paper matches."))]),
            patch("utils.tools.arxiv.urlopen", side_effect=URLError("timeout")),
            patch("utils.tools.arxiv._next_request_at", 0),
            patch("utils.tools.arxiv.time.sleep"),
        ):
            row = evaluate_sample(UNMET, Config(arxiv_enabled=True))
        self.assertEqual(row["retrieval"]["network_requests"], 9)
        self.assertEqual(row["retrieval"]["network_retries"], 8)
        self.assertEqual(row["retrieval"]["retries_exhausted"], 1)
        self.assertEqual(row["retrieval"]["tool_disables"], 1)
        self.assertEqual(row["retrieval"]["retry_recovered_calls"], 0)
        self.assertEqual([event["scheduled_seconds"] for event in row["events"] if event["event"] == "retry_wait"],
                         [60, 300])
        self.assertEqual(row["failure_type"], "tool_failure")
        self.assertFalse(row["correct"])

    def test_applied_history_compression_and_recovery(self):
        sample = replace(SAMPLE, setting="cumulative", utterances=("Opening ", "Follow-up"))
        config = Config(context_management=ContextManagementConfig(
            compression=ContextCompressionConfig(protected_turns=0),
        ))

        def tokens(messages, *args, **kwargs):
            return (180 if any("long first answer" in msg["content"] for msg in messages) else 20), 100

        with (
            patch("utils.agent.stream_completion", side_effect=[choices("long first answer"), choices(answer())]),
            patch("utils.context_compression.prompt_token_usage", side_effect=tokens),
            patch("utils.context_compression._summarize", return_value="Earlier answer summary"),
        ):
            row = evaluate_sample(sample, config)
        self.assertTrue(row["correct"])
        self.assertEqual(row["context"]["history_compressions"], 1)
        self.assertEqual(row["context"]["tool_results_compressed"], 0)
        self.assertEqual(row["context"]["overflow_episodes"], 1)
        self.assertEqual(row["context"]["overflow_recovered"], 1)
        self.assertEqual(row["context"]["compressions"][0]["tokens_before"], 180)
        self.assertEqual(row["context"]["compressions"][0]["tokens_after"], 20)

    def test_compress_current_tool_results_and_failed_context_recovery(self):
        def tokens(messages, *args, **kwargs):
            return (180 if any("long paper" in msg["content"] for msg in messages) else 20), 100

        with (
            patch("utils.agent.stream_completion", side_effect=[arxiv_call(), choices(answer())]),
            patch("utils.agent.iter_arxiv_search", return_value=self._search_result("long paper")),
            patch("utils.context_compression.prompt_token_usage", side_effect=tokens),
            patch("utils.context_compression._summarize", return_value="Paper summary"),
        ):
            row = evaluate_sample(SAMPLE, Config(arxiv_enabled=True))
        self.assertEqual(row["context"]["current_compressions"], 1)
        self.assertEqual(row["context"]["tool_results_compressed"], 1)
        self.assertTrue(row["correct"])

        with patch("utils.agent.stream_completion", side_effect=ContextLimitError("overfull")):
            failed = evaluate_sample(SAMPLE, Config())
        self.assertEqual(failed["failure_type"], "context_limit")
        self.assertEqual(failed["context"]["overflow_episodes"], 1)
        self.assertEqual(failed["context"]["overflow_recovered"], 0)
        self.assertNotIn("tokens_after", failed["context"]["compressions"][0])

    @staticmethod
    def _search_result(title):
        yield "query"
        return {"papers": [{"title": title, "arxiv_id": GOLD}]}


def sse(*choices, usage=None, error=None):
    chunks = [{"choices": [choice]} for choice in choices]
    if usage is not None:
        chunks.append({"usage": usage})
    if error is not None:
        chunks.append({"error": error})
    return io.BytesIO(b"".join(f"data: {json.dumps(chunk)}\n".encode() for chunk in chunks) + b"data: [DONE]\n")


def tool_choice(name, call_id, arguments):
    return {"delta": {"tool_calls": [{
        "index": 0, "id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}, "finish_reason": "tool_calls"}


def recorded_tool(name, result, *, call_id="tool-1", arguments=None):
    emit_agent_event("tool_call", name=name, id=call_id, arguments=json.dumps(arguments or {}), executed=True)
    if name in (SEARCH_ARXIV, SEARCH_GOOGLE):
        emit_agent_event("search_query", source="arxiv" if name == SEARCH_ARXIV else "google",
                         query=(arguments or {}).get("query", "sample"))
    emit_agent_event("tool_result", name=name, id=call_id, result=result, executed=True)


class BackgroundRetrievalTests(unittest.TestCase):
    def test_configurable_foreground_wait(self):
        self.assertEqual(_parse_config({}).retrieval.foreground_wait_seconds, 20)
        for seconds in (0, 0.25, 60):
            config = _parse_config({"retrieval": {"foreground_wait_seconds": seconds}})
            self.assertEqual(config.retrieval.foreground_wait_seconds, seconds)
        for invalid in (-1, float("inf"), True, "20"):
            with self.subTest(invalid=invalid), self.assertRaises(ConfigError):
                _parse_config({"retrieval": {"foreground_wait_seconds": invalid}})

    def test_resumes_after_one_result_while_another_search_is_still_running(self):
        release_arxiv, release_google = Event(), Event()

        def arxiv(**kwargs):
            yield "arXiv query"
            self.assertTrue(release_arxiv.wait(3))
            return {"papers": [{"arxiv_id": GOLD}]}

        def google(**kwargs):
            self.assertTrue(release_google.wait(3))
            return {"status": "no_match", "results": []}

        responses = [
            iter([tool_choice(SEARCH_ARXIV, "arxiv", {"query": QUESTION})]),
            iter([tool_choice(SEARCH_GOOGLE, "google", {"query": QUESTION})]),
            choices("First draft"), choices("Second draft"), choices(answer()),
        ]
        messages = [{"role": "user", "content": QUESTION}]
        visible = []

        def reach_wait(turn):
            for part in turn:
                if isinstance(part, str):
                    visible.append(part)
                elif part.kind == "background" and part.text.startswith("等待后台检索"):
                    return
            self.fail("The turn ended while a search was still running")

        with (
            patch("utils.agent.iter_arxiv_search", side_effect=arxiv),
            patch("utils.agent.google_tool", return_value=({"function": {"name": SEARCH_GOOGLE}}, google)),
            patch("utils.agent.stream_completion", side_effect=responses) as model,
            closing(stream_turn(
                messages, arxiv_enabled=True, google_search_enabled=True,
                retrieval=RetrievalOptions(foreground_wait_seconds=0.01),
            )) as turn,
        ):
            try:
                reach_wait(turn)
                self.assertEqual(model.call_count, 3)
                self.assertEqual(len(messages), 1)
                self.assertEqual(visible, [])
                release_google.set()
                reach_wait(turn)
                self.assertEqual(model.call_count, 4)
                tools = [message for message in model.call_args.args[0] if message["role"] == "tool"]
                self.assertEqual([message["tool_call_id"] for message in tools], ["arxiv", "google"])
                self.assertEqual([json.loads(message["content"])["status"] for message in tools], ["pending", "no_match"])
                self.assertTrue(all(set(message) == {"role", "tool_call_id", "content"} for message in tools))
                self.assertEqual(visible, [])
                release_arxiv.set()
                visible.extend(part for part in turn if isinstance(part, str))
            finally:
                release_arxiv.set()
                release_google.set()

        self.assertEqual(visible, [answer()])
        self.assertEqual(model.call_count, 5)
        self.assertEqual(messages[-1]["content"], answer())

    def test_complit_preserves_retry_and_result_attribution_for_overlapping_searches(self):
        backing_off, release_arxiv = Event(), Event()
        attempts = 0

        def backoff(seconds):
            self.assertEqual(seconds, 60)
            backing_off.set()
            self.assertTrue(release_arxiv.wait(3))

        def arxiv(**kwargs):
            nonlocal attempts
            attempts += 1
            emit_agent_event("search_query", source="arxiv", query=QUESTION)
            emit_agent_event("retrieval_request", service="arxiv")
            yield "arXiv query"
            if attempts <= 3:
                raise ArxivSearchError("Temporarily offline", retryable=True, kind="timeout")
            alternate = "2401.00099"
            emit_agent_event("search_candidates", source="arxiv", candidates=[alternate], raw_count=1)
            return {"papers": [{"arxiv_id": alternate}]}

        def google(**kwargs):
            self.assertTrue(backing_off.wait(3))
            emit_agent_event("search_query", source="google", query=QUESTION)
            emit_agent_event("retrieval_request", service="serpapi")
            emit_agent_event("search_candidates", source="google", candidates=[GOLD], raw_count=1)
            return {"results": [{"url": f"https://arxiv.org/abs/{GOLD}"}]}

        def model(request, *args, **kwargs):
            tool_messages = [message for message in request if message["role"] == "tool"]
            emit_agent_event("model_request", phase="agent", tool_inputs=[
                {"id": message["tool_call_id"], "digest": tool_content_digest(message["content"])}
                for message in tool_messages
            ])
            tools = [json.loads(message["content"]) for message in tool_messages]
            if not tools:
                return iter([tool_choice(SEARCH_ARXIV, "arxiv", {"query": QUESTION})])
            if len(tools) == 1:
                return iter([tool_choice(SEARCH_GOOGLE, "google", {"query": QUESTION})])
            if "results" in tools[1]:
                release_arxiv.set()
            if any(tool.get("status") == "pending" for tool in tools):
                return choices(answer(identifier="2401.00099"))
            return choices(answer())

        with (
            patch("utils.agent.iter_arxiv_search", side_effect=arxiv),
            patch("utils.agent.google_tool", return_value=({"function": {"name": SEARCH_GOOGLE}}, google)),
            patch("utils.agent.stream_completion", side_effect=model),
            patch("utils.retry.time.sleep", side_effect=backoff),
        ):
            try:
                row = evaluate_sample(SAMPLE, Config(
                    arxiv_enabled=True, google_search_enabled=True,
                    retrieval=RetrievalOptions(foreground_wait_seconds=0.01),
                ))
            finally:
                release_arxiv.set()

        self.assertTrue(row["correct"])
        self.assertEqual(row["turns"][0]["visible_answer"], answer())
        metrics = row["retrieval"]
        self.assertEqual(metrics["requests_by_service"], {"arxiv": 4, "serpapi": 1})
        self.assertEqual(metrics["network_retries"], 3)
        self.assertEqual(metrics["target_discovery_calls"], 2)
        self.assertTrue(metrics["target_exposed"])
        self.assertEqual(metrics["cross_source_fallbacks"], 0)
        self.assertEqual([search["raw_candidate_rankings"] for search in metrics["searches"]], [[["2401.00099"]], [[GOLD]]])
        completed = [event["name"] for event in row["events"] if event["event"] == "tool_result"]
        self.assertEqual(completed, [SEARCH_GOOGLE, SEARCH_ARXIV])

    def test_idle_timeout_forces_one_tool_free_completion_and_cannot_score_as_abstention(self):
        release_arxiv = Event()
        stopped_answer = answer("", "", "No matching paper satisfies the constraints.")

        def arxiv(**kwargs):
            yield "arXiv query"
            self.assertTrue(release_arxiv.wait(3))
            return {"papers": [{"arxiv_id": GOLD}]}

        replies = [iter([tool_choice(SEARCH_ARXIV, "arxiv", {"query": QUESTION})]), choices("Draft"), choices(stopped_answer)]
        with (
            patch("utils.agent.iter_arxiv_search", side_effect=arxiv),
            patch("utils.agent.stream_completion", side_effect=replies) as model,
            patch("utils.agent.BACKGROUND_IDLE_SECONDS", 0.05),
        ):
            try:
                row = evaluate_sample(UNMET, Config(
                    arxiv_enabled=True, retrieval=RetrievalOptions(foreground_wait_seconds=0),
                ))
            finally:
                release_arxiv.set()

        self.assertEqual(model.call_count, 3)
        request, tools = model.call_args.args
        self.assertEqual(model.call_args.kwargs["tool_choice"], "none")
        self.assertEqual(tools, [])
        self.assertIn("请按用户要求的格式", request[0]["content"])
        result = next(message for message in request if message["role"] == "tool")
        self.assertEqual(result["tool_call_id"], "arxiv")
        self.assertEqual(json.loads(result["content"])["status"], "timeout")
        self.assertEqual(row["raw_final_answer"], stopped_answer)
        self.assertEqual(row["turns"][0]["visible_answer"], stopped_answer)
        self.assertFalse(row["correct"])
        self.assertEqual(row["failure_type"], "tool_failure")
        self.assertEqual(sum(event["event"] == "background_idle_timeout" for event in row["events"]), 1)


class MetricsTests(unittest.TestCase):
    def test_every_enabled_tool_has_ten_calls_per_turn(self):
        wanted = dict.fromkeys((SEARCH_ARXIV, SEARCH_KNOWLEDGE, SEARCH_GOOGLE, READ_ARXIV, CURRENT_TIME), 10)
        arguments = {
            SEARCH_ARXIV: {"query": "test"},
            SEARCH_KNOWLEDGE: {"collection": "paper_metadata", "query": "test"},
            SEARCH_GOOGLE: {"query": "test"},
            READ_ARXIV: {"arxiv_id": GOLD},
            CURRENT_TIME: {},
        }
        calls = []
        for name, count in wanted.items():
            for _ in range(count + 1):
                index = len(calls)
                calls.append({
                    "index": index, "id": f"call-{index}",
                    "function": {"name": name, "arguments": json.dumps(arguments[name])},
                })
        first = iter([{"delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}])
        config = Config(
            arxiv_enabled=True, arxiv_fulltext_enabled=True, google_search_enabled=True, current_time_enabled=True,
            rag=RagConfig(enabled=True, paper_fulltext=False),
        )
        with (
            patch("utils.agent.stream_completion", side_effect=[first, choices(answer())]),
            patch("utils.agent.iter_arxiv_search", side_effect=lambda **kwargs: AgentTests._search_result("evidence")) as arxiv,
            patch("utils.agent.search_knowledge", return_value={"collection": "paper_metadata", "results": []}) as kb,
            patch("utils.tools.google._request_google", return_value={"organic_results": []}) as google,
            patch("utils.agent.read_arxiv_paper", return_value={"status": "ok", "paper": {"arxiv_id": GOLD},
                                                             "fulltext": [{"text": "Text"}]}) as read,
            patch("utils.agent.get_current_time", return_value={"time": "now"}) as current_time,
        ):
            row = evaluate_sample(SAMPLE, config)
        self.assertTrue(row["correct"])
        self.assertEqual([arxiv.call_count, kb.call_count, google.call_count, read.call_count, current_time.call_count],
                         list(wanted.values()))
        self.assertEqual(row["retrieval"]["tool_calls"], dict.fromkeys(wanted, 11))
        rejected = [event["name"] for event in row["events"] if event["event"] == "tool_call" and not event["executed"]]
        self.assertEqual(rejected, list(wanted))
        budgets = next(event["tool_budgets"] for event in row["events"] if event["event"] == "turn_started")
        self.assertTrue(set(wanted).issubset(budgets))
        self.assertEqual(set(budgets.values()), {10})

    def test_sqlite_lock_retries_the_same_knowledge_read(self):
        args = {"collection": "paper_metadata", "query": "test"}
        lookup = tool_choice(SEARCH_KNOWLEDGE, "kb", args)
        returned = {"collection": "paper_metadata", "results": [{"paper_id": GOLD}]}
        with (
            patch("utils.agent.stream_completion", side_effect=[iter([lookup]), choices(answer())]),
            patch("utils.agent.search_knowledge", side_effect=[sqlite3.OperationalError("database is locked")] * 3
                  + [returned]) as search,
            patch("utils.retry.time.sleep") as wait,
        ):
            row = evaluate_sample(SAMPLE, Config(rag=RagConfig(enabled=True)))
        self.assertEqual(search.call_count, 4)
        self.assertTrue(all(actual == search.call_args_list[0] for actual in search.call_args_list))
        wait.assert_called_once_with(60)
        self.assertEqual(row["retrieval"]["errors_by_kind"], {"resource_busy": 3})
        self.assertEqual(row["retrieval"]["retry_recovered_calls"], 1)
        self.assertTrue(row["correct"])

    def test_qdrant_overload_retries_the_same_read_request(self):
        overloads = [HTTPError("http://local", 503, "Busy", None, io.BytesIO(b'{}')) for _ in range(3)]
        success = io.BytesIO(b'{"status":"ok","result":{"points":[{"payload":{"paper":1}}]}}')
        with (
            patch("utils.rag.qdrant.read_env", return_value=""),
            patch("utils.rag.qdrant.urlopen", side_effect=[*overloads, success]) as http,
            patch("utils.retry.time.sleep") as wait,
        ):
            hits = QdrantFulltext(RagConfig()).search({"must": []}, ["test"], [], 20)
        self.assertEqual(hits, [{"paper": 1}])
        self.assertEqual(http.call_count, 4)
        wait.assert_called_once_with(60)
        self.assertEqual(len({request.args[0].data for request in http.call_args_list}), 1)

    def test_model_overload_retries_before_the_first_chunk_only(self):
        failure = {"code": "ServiceUnavailable", "message": "Server busy"}
        final = {"delta": {"content": answer()}, "finish_reason": "stop"}
        with (
            patch("utils.llm.read_env", return_value="key"),
            patch("utils.llm.urlopen", side_effect=[sse(error=failure) for _ in range(3)] + [sse(final)]) as http,
            patch("utils.retry.time.sleep") as wait,
        ):
            row = evaluate_sample(SAMPLE, Config())
        self.assertTrue(row["correct"])
        self.assertEqual(http.call_count, 4)
        wait.assert_called_once_with(60)
        self.assertEqual(row["retrieval"]["request_retries"], 3)
        self.assertEqual(row["retrieval"]["errors_by_kind"], {"service_busy": 3})

        with (
            patch("utils.llm.read_env", return_value="key"),
            patch("utils.llm.urlopen", return_value=sse({"delta": {"content": "Partial"}}, error=failure)) as http,
            patch("utils.retry.time.sleep") as wait,
        ):
            row = evaluate_sample(SAMPLE, Config())
        http.assert_called_once()
        wait.assert_not_called()
        self.assertEqual(row["failure_type"], "model_failure")
        self.assertEqual(row["turns"][0]["visible_answer"], "Partial")

    def test_an_arxiv_bad_request_is_returned_without_waiting(self):
        bad_request = HTTPError("https://arxiv.org/api/query", 400, "Bad query", None, io.BytesIO(b'{}'))
        with (
            patch("utils.agent.stream_completion", side_effect=[arxiv_call(), choices(answer())]),
            patch("utils.tools.arxiv.urlopen", side_effect=bad_request) as http,
            patch("utils.tools.arxiv._next_request_at", 0),
            patch("utils.retry.time.sleep") as wait,
        ):
            row = evaluate_sample(SAMPLE, Config(arxiv_enabled=True))
        http.assert_called_once()
        wait.assert_not_called()
        self.assertEqual(row["retrieval"]["search_retries"], 0)
        self.assertEqual(row["retrieval"]["non_retryable_errors"], 1)

    def test_rankings_use_same_hyde_pool_and_read_and_exposure_are_observed(self):
        identifiers = [f"2401.{index:05d}" for index in range(20)]
        identifiers[14] = GOLD
        order = [0, 14, *range(1, 14), *range(15, 20)]
        entries = "".join(f"<entry><id>https://arxiv.org/abs/{identifier}v1</id></entry>" for identifier in identifiers)
        atom = io.BytesIO(f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode())
        usage = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
        search = tool_choice(SEARCH_ARXIV, "arxiv-1", {
            "query": "base query", "max_results": 5, "preparation": {
                "rewrite": ["rewritten expression"], "expand": [["expanded term"]], "hypothetical_abstract": "hypothesis",
            },
        })
        read = tool_choice(READ_ARXIV, "read-1", {"arxiv_id": GOLD})
        body = {"status": "ok", "paper": {"arxiv_id": GOLD}, "fulltext": [{"text": "The criterion is verified."}]}
        completion = {"delta": {"content": answer(identifier="2401.99999")}, "finish_reason": "stop"}
        config = Config(arxiv_enabled=True, arxiv_fulltext_enabled=True, retrieval=RetrievalOptions(True, True, True))

        with (
            patch("utils.llm.read_env", return_value="key"),
            patch("utils.llm.urlopen", side_effect=[sse(search, usage=usage), sse(read, usage=usage),
                                                    sse(completion, usage=usage)]) as model_http,
            patch("utils.agent.read_arxiv_paper", return_value=body),
            patch("utils.tools.arxiv.urlopen", return_value=atom),
            patch("utils.tools.arxiv._next_request_at", 0),
            patch("utils.tools.arxiv.rank_passages", return_value=order),
        ):
            row = evaluate_sample(SAMPLE, config)

        stats = row["retrieval"]
        rerank, = stats["reranks"]
        self.assertEqual((rerank["pre_rank"], rerank["post_rank"], rerank["target_rank_improvement"]), (15, 2, 13))
        self.assertEqual(rerank["pool_recall_at_20"], 1)
        self.assertEqual(rerank["pre"]["mrr_at_10"], 0)
        self.assertEqual(rerank["post"]["mrr_at_10"], 0.5)
        self.assertAlmostEqual(rerank["change"]["ndcg_at_10"], 0.6309297536)
        self.assertEqual(stats["rankings_by_source"]["arxiv"]["recall_at_3"], 1)
        self.assertEqual(stats["searches"][0]["raw_candidate_counts"], [20])
        self.assertEqual(stats["searches"][0]["retrieval_plans"][0]["expansion_terms"], [["expanded term"]])
        self.assertIn("rewritten expression", stats["searches"][0]["queries"][0]["query"])
        self.assertEqual(stats["unique_candidates"], 20)
        self.assertTrue(stats["target_exposed"])
        self.assertTrue(stats["target_read_after_recall"])
        self.assertTrue(stats["unsupported_answer"])
        self.assertEqual(row["failure_stage"], "selection_error")
        self.assertEqual(stats["http_requests"], 4)
        self.assertEqual(row["model"]["agent"]["total_tokens"], 84)
        self.assertEqual(row["model"]["agent"]["calls"], model_http.call_count)

    def test_failed_or_cut_off_reranks_are_not_given_fabricated_ranks(self):
        def mock_agent(history, **kwargs):
            emit_agent_event("tool_call", name=SEARCH_ARXIV)
            emit_agent_event("search_candidates", source="arxiv", raw_count=2, candidates=[GOLD, "2401.00099"])
            emit_agent_event("rerank", source="arxiv", method="hyde", status="failed", before=[GOLD, "2401.00099"])
            emit_agent_event("tool_result", name=SEARCH_ARXIV, result={"papers": [{"arxiv_id": GOLD}]})
            emit_agent_event("tool_call", name=SEARCH_ARXIV)
            emit_agent_event("rerank", source="arxiv", method="hyde", status="applied",
                             before=[GOLD, "2401.00099"], after=["2401.00099", GOLD], return_limit=1)
            emit_agent_event("tool_result", name=SEARCH_ARXIV, result={"papers": [{"arxiv_id": "2401.00099"}]})
            yield from mock_reply(answer(identifier="2401.00099"))(history)

        with patch("utils.complit.stream_turn", mock_agent):
            row = evaluate_sample(SAMPLE, Config(retrieval=RetrievalOptions(hyde=True)))
        failed, applied = row["retrieval"]["reranks"]
        self.assertIsNone(failed.get("after"))
        self.assertIsNone(failed["post_rank"])
        self.assertTrue(applied["dropped_from_returned"])
        self.assertTrue(row["retrieval"]["reference_recalled"])
        self.assertFalse(row["retrieval"]["target_exposed"])
        self.assertEqual(row["failure_stage"], "unknown")  # The first result returned the target.

    def test_linked_fulltext_lookup_is_read_evidence_without_inflating_discovery(self):
        result = {"collection": "paper_fulltext", "status": "ok", "results": [
            {"paper_id": "arxiv:" + GOLD, "text": "A verified passage."},
        ]}

        def agent(history, **kwargs):
            recorded_tool(SEARCH_KNOWLEDGE, result, arguments={"collection": "paper_fulltext", "paper_ids": [GOLD]})
            yield from mock_reply(answer())(history)

        with patch("utils.complit.stream_turn", agent):
            row = evaluate_sample(SAMPLE, Config())
        stats = row["retrieval"]
        self.assertEqual(stats["search_calls"], 0)
        self.assertEqual(stats["paper_read_calls"], 1)
        self.assertFalse(stats["reference_recalled"])
        self.assertTrue(stats["target_read"])
        self.assertFalse(stats["target_read_after_recall"])
        self.assertFalse(stats["unsupported_answer"])

    def test_google_quota_uses_the_fixed_retry_schedule_even_with_a_long_retry_after(self):
        lookup = tool_choice(SEARCH_GOOGLE, "search", {"query": "sample"})
        final = {"delta": {"content": answer("", "", "The search service failed.")}, "finish_reason": "stop"}
        quota_errors = [
            HTTPError("https://serpapi.com/search", 429, "Quota exhausted", {"Retry-After": "86400"},
                      io.BytesIO(b'{"error":"Your account has run out of searches."}'))
            for _ in range(9)
        ]
        with (
            patch("utils.llm.read_env", return_value="key"),
            patch("utils.tools.google.read_env", return_value="key"),
            patch("utils.llm.urlopen", side_effect=[sse(lookup), sse(final)]),
            patch("utils.tools.google.build_opener") as opener,
            patch("utils.retry.time.sleep") as wait,
        ):
            opener.return_value.open.side_effect = quota_errors
            row = evaluate_sample(UNMET, Config(google_search_enabled=True))
        self.assertEqual(opener.return_value.open.call_count, 9)
        self.assertEqual(wait.call_args_list, [call(60), call(300)])
        self.assertEqual(row["retrieval"]["errors_by_kind"], {"quota": 9})
        self.assertEqual(row["retrieval"]["non_retryable_errors"], 0)
        self.assertEqual(row["retrieval"]["search_retries"], 8)
        self.assertEqual(row["retrieval"]["tool_disables"], 1)
        self.assertEqual(row["failure_stage"], "network_or_tool_failure")

    def test_first_source_ranks_cross_turn_queries_and_knowledge(self):
        sample = replace(SAMPLE, id="cumulative-1", setting="cumulative", utterances=("First", "Later"))
        result = {"results": [
            {"url": "https://other.example/paper"}, {"url": f"https://arxiv.org/pdf/{GOLD}v3.pdf"},
        ]}
        pending = {"error": "failed"}
        exposed = {"id": "gs", "digest": tool_content_digest(json.dumps(result, ensure_ascii=False))}

        def mock_agent(history, **kwargs):
            notes = kwargs["retained_knowledge"]
            recorded_tool(SEARCH_ARXIV, pending if not notes else {"papers": []}, arguments={"query": " Same  QUERY "})
            if not notes:
                recorded_tool(SEARCH_GOOGLE, result, call_id="gs", arguments={"query": "same query"})
                emit_agent_event("model_request", phase="agent", tool_inputs=[exposed])
                emit_agent_event("model_request_completed")
                recorded_tool(RETAIN_KNOWLEDGE, {"status": "retained"}, call_id="retain")
                notes["a"] = {"note": "evidence"}
                yield from mock_reply(f"I found arXiv:{GOLD}v2")(history)
            else:
                recorded_tool(RELEASE_KNOWLEDGE, {"status": "released"}, call_id="release")
                notes.clear()
                yield from mock_reply(answer())(history)

        with patch("utils.complit.stream_turn", mock_agent):
            row = evaluate_sample(sample, Config())
        stats = row["retrieval"]
        self.assertEqual(stats["first_search_ranking"]["mrr_at_10"], 0)
        self.assertEqual(stats["rankings_by_source"]["google"]["mrr_at_10"], 0.5)
        self.assertEqual(stats["target_discovery_calls"], 2)
        self.assertEqual(stats["cross_source_fallbacks"], 1)
        self.assertEqual((stats["repeated_cross_turn_queries"], stats["issued_queries"]), (1, 3))
        self.assertEqual((stats["knowledge_retains"], stats["knowledge_releases"]), (1, 1))
        self.assertEqual([turn["retained_knowledge_count"] for turn in row["turns"]], [1, 0])
        self.assertTrue(all(turn["target_hit"] for turn in row["turns"]))
        self.assertTrue(stats["target_exposed"])
        self.assertIsNone(row["model"]["agent"]["total_tokens"])

    def test_continuation_compression_reports_actual_usage_in_separate_phase(self):
        first = {"delta": {"content": "long introductory text. " * 50}}
        final = {"delta": {"content": answer()}, "finish_reason": "stop"}
        summary = {"delta": {"content": "Summary."}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 30, "completion_tokens": 2, "total_tokens": 32}

        def tokens(messages, *args, **kwargs):
            large = any(msg["role"] == "assistant" and msg["content"].startswith("long") for msg in messages)
            return (120 if large else 30), 100

        with (
            patch("utils.llm.read_env", return_value="key"),
            patch("utils.llm.urlopen", side_effect=[
                sse(first, error={"code": "context_length_exceeded"}), sse(summary, usage=usage), sse(final, usage=usage),
            ]),
            patch("utils.context_compression.prompt_token_usage", side_effect=tokens),
        ):
            row = evaluate_sample(SAMPLE, Config())

        self.assertTrue(row["correct"])
        context = row["context"]
        self.assertEqual(context["overflow_count"], 1)
        self.assertEqual(context["continuation_recoveries"], 1)
        compression, = context["compressions"]
        self.assertEqual(compression["phase"], "continuation")
        self.assertEqual(compression["compression_ratio"], 0.25)
        self.assertEqual(compression["occupancy_before"], 1.2)
        self.assertEqual(compression["occupancy_after"], 0.3)
        self.assertGreaterEqual(compression["seconds"], 0)
        self.assertEqual(row["model"]["agent"]["calls"], 2)
        self.assertIsNone(row["model"]["agent"]["total_tokens"])
        self.assertEqual(row["model"]["compression"]["total_tokens"], 32)

    def test_group_reporting_uses_failures_pending_and_matched_pairs(self):
        implicit = replace(SAMPLE, id="implicit-1", setting="implicit")
        cumulative = replace(SAMPLE, id="cumulative-1", setting="cumulative")
        pending = replace(SAMPLE, id="implicit-2", setting="implicit")
        with patch("utils.complit.stream_turn", mock_reply(answer())):
            correct = evaluate_sample(implicit, Config())
        with patch("utils.complit.stream_turn", side_effect=ModelError("unavailable")):
            failed = evaluate_sample(cumulative, Config())
        with patch("utils.complit.stream_turn", mock_reply(answer("", "", "No paper met all requirements."))):
            unmet = evaluate_sample(UNMET, Config())
        with patch("utils.complit.stream_turn", mock_reply(answer(identifier="2401.10101"))):
            standard = evaluate_sample(SAMPLE, Config())

        summary = summarize_metrics([correct, failed, unmet, standard], [implicit, cumulative, UNMET, SAMPLE, pending], 5)
        overall = summary["overall"]
        self.assertEqual(overall["samples"], {"planned": 5, "completed": 4, "pending": 1})
        self.assertEqual(overall["accuracy"]["value"], 0.5)
        self.assertEqual(overall["macro_accuracy"]["value"], 0.5)
        self.assertEqual(overall["execution_failure_rate"]["numerator"], 1)
        self.assertEqual(overall["retrieval"]["first_search"]["recall_at_1"]["n"], 3)
        self.assertEqual(overall["retrieval"]["first_search"]["recall_at_1"]["ci95"], [0, 0])
        self.assertIsNone(overall["network"]["retry_recovery_rate"]["value"])
        self.assertIsNone(overall["context"]["compression_tokens"]["mean"])
        paired = overall["cumulative"]["paired_implicit_vs_cumulative"]
        self.assertEqual(paired["accuracy_gap"]["value"], -1)
        self.assertEqual(paired["accuracy_gap"]["ci95"], [-1, -1])
        self.assertEqual(paired["correct_to_incorrect_rate"]["value"], 1)
        self.assertTrue(summary["by_setting"]["unmet"]["strict_abstention_accuracy"]["value"])
        self.assertIsNone(summary["by_setting"]["unmet"]["retrieval"]["candidate_recall"]["value"])


class RunTests(unittest.TestCase):
    def test_no_arguments_prints_help_without_loading(self):
        with patch("eval_complit.load_config") as loader, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(eval_complit.main([]), 0)
        loader.assert_not_called()
        self.assertIn("--setting", output.getvalue())

    def test_run_resume_pins_revision_repairs_partial_line_and_isolates_config(self):
        secret = "private-token-for-test"
        implicit = replace(SAMPLE, id="implicit-1", setting="implicit")
        failed = replace(SAMPLE, id="standard-2")
        samples = [SAMPLE, failed, implicit]
        config = Config()
        original_eval = eval_complit.evaluate_sample
        temporary_failure = Mock(side_effect=ModelError("temporary connection failure"))

        def evaluate(sample, config, **checkpoint):
            if sample.id == implicit.id and first_pass:
                raise KeyboardInterrupt
            def successful(history, **kwargs):
                recorded_tool(SEARCH_ARXIV, {"papers": [{"arxiv_id": GOLD, "abstract": secret}]},
                              arguments={"query": secret})
                yield from mock_reply(answer(rationale=secret))(history)

            stream = temporary_failure if sample.id == failed.id and first_pass else successful
            with patch("utils.complit.stream_turn", stream):
                return original_eval(sample, config, **checkpoint)

        first_pass = True
        with (
            TemporaryDirectory() as directory,
            patch("eval_complit.load_samples", return_value=samples) as load,
            patch("eval_complit.resolve_revision", return_value=SHA) as resolve,
            patch("eval_complit.evaluate_sample", side_effect=evaluate) as runner,
            patch("eval_complit.read_env", side_effect=lambda key: secret if key == "DEEPSEEK_API_KEY" else ""),
            redirect_stdout(io.StringIO()),
        ):
            args = SimpleNamespace(
                setting="all", config="default", domain=None, limit=None, seed=0,
                revision="main", output_dir=Path(directory), resume=False,
            )
            with self.assertRaises(KeyboardInterrupt):
                eval_complit.run(args, config)
            run_dir = next(Path(directory).iterdir())
            journal = run_dir / "results.jsonl"
            self.assertEqual(len(journal.read_text().splitlines()), 2)
            partial = json.loads((run_dir / "summary.json").read_text())
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["metrics"]["overall"]["samples"], {"planned": 3, "completed": 2, "pending": 1})
            with journal.open("ab") as file:
                file.write(b'{"incomplete":')
            first_pass = False
            runner.reset_mock()
            args.resume = True
            self.assertEqual(eval_complit.run(args, config), run_dir)
            self.assertEqual([item.args[0].id for item in runner.call_args_list], [failed.id, implicit.id])
            resolve.assert_called_once_with("main")
            self.assertTrue(all(item.args[-1] == SHA for item in load.call_args_list))
            saved = journal.read_text()
            self.assertNotIn(secret, saved)
            self.assertEqual([json.loads(line)["attempt"] for line in saved.splitlines()], [1, 1, 2, 1])
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["overall"], {"count": 3, "correct": 3, "accuracy": 1})
            self.assertEqual(summary["by_domain"]["cs"]["accuracy"], 1)
            self.assertEqual(summary["execution_failure_rate"], 0)
            with (run_dir / "metrics.csv").open(newline="") as file:
                table = list(csv.DictReader(file))
            overall = {row["metric"]: row for row in table if row["group"] == "overall"}
            self.assertEqual(overall["accuracy"]["n"], "3")
            self.assertEqual(overall["retrieval.first_by_source.arxiv.recall_at_1"]["value"], "1.0")
            self.assertEqual(overall["network.retry_recovery_rate"]["value"], "N/A")
            self.assertTrue(all(row["dataset_revision"] == SHA for row in table))
            args.resume = False
            with self.assertRaises(eval_complit.RunError):
                eval_complit.run(args, config)
            self.assertNotEqual(eval_complit.run(args, replace(config, arxiv_enabled=True)), run_dir)


if __name__ == "__main__":
    unittest.main()
