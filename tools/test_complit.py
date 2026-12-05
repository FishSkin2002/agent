import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from urllib.error import URLError

import eval_complit
from utils.agent import Activity
from utils.complit import (
    DATASET, SETTINGS, DatasetVersionError, Sample, evaluate_sample, load_samples, normalize_arxiv, parse_answer,
    resolve_revision,
)
from utils.config import Config, ContextCompressionConfig, ContextManagementConfig
from utils.llm import ContextLimitError, ModelError
from utils.observability import emit_agent_event
from utils.tools.arxiv import SEARCH_ARXIV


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
            call(DATASET, setting, revision=SHA, token=False) for setting in SETTINGS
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
        api.dataset_info.assert_called_once_with(DATASET, revision="main", token=False, timeout=30)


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
            patch("utils.tools.arxiv.urlopen", side_effect=[URLError("timeout"), response]) as http,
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

        def evaluate(sample, config):
            if sample.id == implicit.id and first_pass:
                raise KeyboardInterrupt
            stream = temporary_failure if sample.id == failed.id and first_pass else mock_reply(answer(rationale=secret))
            with patch("utils.complit.stream_turn", stream):
                return original_eval(sample, config)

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
            self.assertFalse(json.loads((run_dir / "summary.json").read_text())["complete"])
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
            args.resume = False
            with self.assertRaises(eval_complit.RunError):
                eval_complit.run(args, config)
            self.assertNotEqual(eval_complit.run(args, replace(config, arxiv_enabled=True)), run_dir)


if __name__ == "__main__":
    unittest.main()
