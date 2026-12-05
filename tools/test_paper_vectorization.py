import hashlib
import json
import unittest
from concurrent.futures import Future
from contextlib import closing, contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from filelock import FileLock

from utils.agent import Activity, stream_turn
from utils.complit import Sample, evaluate_sample
from utils.config import Config, RagConfig
from utils.document import Passage
from utils.llm import ModelError
from utils.observability import observe_agent
from utils.rag.chunking import CHUNKER_VERSION
from utils.rag.knowledge import Document, open_knowledge, save_document
from utils.rag.vectorization import VectorizationJob, VectorizationSession, resume_vectorization, schedule_vectorization
from utils.tools.arxiv_fulltext import READ_ARXIV
from utils.tools.current_time import CURRENT_TIME
from utils.tools.rag import read_arxiv_passages
from utils.tools.retrieval import EMBEDDING_BATCH_SIZE, EmbeddingError, embed_texts


VERSION = "2402.08954v1"
PAPER_ID = f"arxiv:{VERSION}"
URL = f"https://arxiv.org/html/{VERSION}"
PAPER = {"arxiv_id": VERSION, "title": "Evidence", "abstract": "Abstract", "authors": [], "url": URL}
PASSAGE = Passage("An important result for the literature review.", "Results", "#S2")


def point(index):
    return {
        "id": str(index),
        "payload": {"text": f"Evidence {index}", "heading": "Results", "locator": "#S2"},
    }


def reply(text="Answer"):
    return iter([{"delta": {"content": text}, "finish_reason": "stop"}])


def tool_call(name, arguments):
    return iter([{
        "delta": {"tool_calls": [{
            "index": 0, "id": name, "function": {"name": name, "arguments": json.dumps(arguments)},
        }]},
        "finish_reason": "tool_calls",
    }])


@contextmanager
def paper_store(store, embed):
    with (
        patch("utils.tools.arxiv_fulltext.lookup_arxiv_paper", return_value=PAPER),
        patch("utils.rag.service.get_arxiv_fulltext", return_value=(URL, [PASSAGE])),
        patch("utils.rag.service.QdrantFulltext", return_value=store),
        patch("utils.rag.vectorization.QdrantFulltext", return_value=store),
        patch("utils.rag.vectorization.embed_texts", side_effect=embed) as embedding,
    ):
        yield embedding


class PaperVectorizationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.options = RagConfig(enabled=True, db_path=Path(directory.name) / "knowledge.sqlite")
        self.store = Mock()
        self.store.chunks.return_value = []
        self.store.missing_vectors.side_effect = lambda version: iter([point(0)])

    def ingest(self, indexing=None):
        return read_arxiv_passages(VERSION, options=self.options, save_to_kb=True, indexing=indexing)

    def test_timeout_returns_pending_and_duplicate_call_reuses_running_job(self):
        allow_completion, embedding_started = Event(), Event()
        indexing = VectorizationSession()

        def embed(texts, *, timeout):
            embedding_started.set()
            self.assertTrue(allow_completion.wait(2))
            return [[1.0] for _ in texts]

        with paper_store(self.store, embed) as embedding:
            try:
                with patch("utils.rag.vectorization.SYNC_WAIT_SECONDS", 0.01):
                    first = self.ingest(indexing)
                self.assertEqual(first["ingest_status"], "pending")
                self.assertEqual(first["results"][0]["text"], PASSAGE.text)
                self.assertTrue(embedding_started.wait(1))
                job, created = schedule_vectorization(self.options, PAPER_ID)
                self.assertFalse(created)

                with open_knowledge(self.options.db_path, writable=True) as db, db:
                    save_document(db, Document("general:1", "general", "Other work", "Independent SQLite writer"))
                self.assertFalse(job.future.done())

                # The ordinary 20-second budget is restored for this call. Joining uses the running job immediately.
                duplicate = self.ingest(indexing)
                self.assertEqual(duplicate["ingest_status"], "pending")
                self.assertEqual(first["vectorization"]["job_id"], duplicate["vectorization"]["job_id"])
                self.assertEqual(first["vectorization"]["job_id"], job.id)
            finally:
                allow_completion.set()
                if "job" in locals():
                    job.future.result(timeout=2)
            embedding.assert_called_once_with(["Evidence\nResults\nEvidence 0"], timeout=30)
            self.store.save_vectors.assert_called_once()
            self.assertEqual(indexing.completed()[job]["status"], "indexed")

    def test_partial_failure_keeps_saved_vectors_for_the_next_attempt(self):
        points = [point(i) for i in range(EMBEDDING_BATCH_SIZE + 1)]
        batches = [points[:EMBEDDING_BATCH_SIZE], points[-1:]]
        self.store.missing_vectors.side_effect = [iter(points), iter(batches[-1]), iter([])]

        def vectors(texts, **kwargs):
            return [[1.0] for _ in texts]

        supplied = 0

        def embed(texts, **kwargs):
            nonlocal supplied
            supplied += 1
            if supplied == 2:
                raise EmbeddingError("provider unavailable")
            return vectors(texts)

        with paper_store(self.store, embed) as embedding:
            failed = self.ingest()
            recovered = self.ingest()
            indexed = self.ingest()
        self.assertEqual(failed["ingest_status"], "failed")
        self.assertEqual(failed["vectorization"]["vectors_saved"], EMBEDDING_BATCH_SIZE)
        self.assertEqual(failed["vectorization"]["error"], "provider unavailable")
        self.assertEqual(recovered["ingest_status"], "indexed")
        self.assertEqual(recovered["vectorization"]["vectors_saved"], 1)
        self.assertEqual(indexed["vectorization"]["vectors_saved"], 0)
        self.assertEqual(embedding.call_count, 3)
        self.assertEqual([call.args[0] for call in self.store.save_vectors.call_args_list], batches)

    def test_retry_wait_stays_in_background_with_independent_http_timeout(self):
        waiting, allow_retry = Event(), Event()
        failures = [HTTPError("https://example.com", 503, "busy", {}, BytesIO(b"{}")) for _ in range(3)]
        success = BytesIO(b'{"data":[{"index":0,"embedding":[1.0]}]}')
        indexing = VectorizationSession()

        def wait(seconds):
            self.assertEqual(seconds, 60)
            waiting.set()
            self.assertTrue(allow_retry.wait(2))

        with (
            paper_store(self.store, embed_texts),
            patch("utils.rag.vectorization.SYNC_WAIT_SECONDS", 0.01),
            patch("utils.tools.retrieval.read_env", side_effect=lambda name: "test-key" if name.endswith("API_KEY") else ""),
            patch("utils.tools.retrieval.urlopen", side_effect=[*failures, success]) as http,
            patch("utils.retry.time.sleep", side_effect=wait),
        ):
            result = self.ingest(indexing)
            job, _ = schedule_vectorization(self.options, PAPER_ID)
            try:
                self.assertEqual(result["ingest_status"], "pending")
                self.assertTrue(waiting.wait(1))
                self.assertFalse(job.future.done())
            finally:
                allow_retry.set()
                completed = job.future.result(timeout=2)
        self.assertEqual(completed["status"], "indexed")
        self.assertEqual([call.kwargs["timeout"] for call in http.call_args_list], [30] * 4)

    def test_startup_resumes_interrupted_job_and_detach_does_not_cancel_it(self):
        indexing = VectorizationSession()
        let_finish = Event()
        with open_knowledge(self.options.db_path, writable=True) as db, db:
            save_document(db, Document(PAPER_ID, "paper", PAPER["title"], PAPER["abstract"]))
            db.execute(
                "INSERT INTO paper_vector_jobs(collection, version_id, status) VALUES (?, ?, 'running')",
                (f"{self.options.qdrant_url}/{self.options.qdrant_collection}/{CHUNKER_VERSION}", PAPER_ID),
            )

        def embed(texts, **kwargs):
            self.assertTrue(let_finish.wait(2))
            return [[1.0] for _ in texts]

        with paper_store(self.store, embed) as embedding:
            resume_vectorization(self.options)
            job, created = schedule_vectorization(self.options, PAPER_ID, recover=True)
            self.assertFalse(created)
            indexing.track(job)
            indexing.clear()
            self.assertFalse(job.future.cancelled())
            let_finish.set()
            result = job.future.result(timeout=2)
        self.assertEqual(result["status"], "indexed")
        self.assertEqual(result["vectors_saved"], 1)
        self.assertEqual(indexing.completed(), {})
        embedding.assert_called_once()
        with open_knowledge(self.options.db_path) as db:
            self.assertEqual(tuple(db.execute("SELECT status, vectors_saved FROM paper_vector_jobs").fetchone()),
                             ("indexed", 1))

    def test_worker_uses_the_result_committed_by_another_process_holding_the_lock(self):
        collection = f"{self.options.qdrant_url}/{self.options.qdrant_collection}/{CHUNKER_VERSION}"
        job_id = hashlib.sha256(f"{collection}\n{PAPER_ID}".encode()).hexdigest()
        lock_path = self.options.db_path.parent / f".{self.options.db_path.name}.vector-locks" / f"{job_id}.lock"
        lock_path.parent.mkdir()
        with open_knowledge(self.options.db_path, writable=True) as db, db:
            save_document(db, Document(PAPER_ID, "paper", PAPER["title"], PAPER["abstract"]))
            db.execute(
                "INSERT INTO paper_vector_jobs(collection, version_id, status) VALUES (?, ?, 'running')",
                (collection, PAPER_ID),
            )

        with paper_store(self.store, AssertionError("Must not embed again")) as embedding:
            with FileLock(lock_path):
                pending = self.ingest()
                self.assertEqual(pending["ingest_status"], "pending")
                job, created = schedule_vectorization(self.options, PAPER_ID)
                self.assertFalse(created)
                self.assertFalse(job.future.done())
                with open_knowledge(self.options.db_path, writable=True) as db, db:
                    db.execute("UPDATE paper_vector_jobs SET status = 'indexed', vectors_saved = 1")
            self.assertEqual(job.future.result(timeout=2)["status"], "indexed")
        embedding.assert_not_called()

    def test_agent_runs_another_tool_while_vectors_are_pending_then_receives_event(self):
        allow_completion = Event()
        indexing = VectorizationSession()
        messages = [{"role": "user", "content": "Save this paper and check the time."}]
        save_call = tool_call(READ_ARXIV, {"arxiv_id": VERSION, "save_to_kb": True})

        def embed(texts, **kwargs):
            self.assertTrue(allow_completion.wait(2))
            return [[1.0] for _ in texts]

        def time_tool():
            job, created = schedule_vectorization(self.options, PAPER_ID)
            self.assertFalse(created)
            self.assertFalse(job.future.done())
            allow_completion.set()
            self.assertEqual(job.future.result(timeout=2)["status"], "indexed")
            return {"time": "12:00"}

        with (
            paper_store(self.store, embed),
            patch("utils.rag.vectorization.SYNC_WAIT_SECONDS", 0.01),
            patch("utils.agent.get_current_time", side_effect=time_tool),
            patch("utils.agent.stream_completion", side_effect=[save_call, tool_call(CURRENT_TIME, {}), reply()]) as model,
        ):
            try:
                activities = list(stream_turn(
                    messages, arxiv_enabled=False, rag=self.options, arxiv_fulltext_enabled=True,
                    current_time_enabled=True, indexing=indexing,
                ))
            finally:
                allow_completion.set()
        following_request = model.call_args.args[0]
        original_results = [json.loads(msg["content"]) for msg in following_request if msg["role"] == "tool"]
        self.assertEqual(original_results[0]["ingest_status"], "pending")
        self.assertEqual(original_results[1], {"time": "12:00"})
        prompt = next(msg["content"] for msg in following_request if msg["role"] == "user")
        self.assertIn("后台论文向量任务状态", prompt)
        self.assertIn('"status": "indexed"', prompt)
        self.assertIn(original_results[0]["vectorization"]["job_id"], prompt)
        self.assertEqual(sum(isinstance(entry, Activity) and entry.kind == "background" for entry in activities), 1)
        self.assertEqual(model.call_count, 3)
        self.assertEqual(indexing.completed(), {})

    def test_turn_waits_for_all_jobs_and_only_publishes_the_follow_up_answer(self):
        indexing = VectorizationSession()
        jobs = [VectorizationJob(f"job-{i}", f"paper-{i}", Future()) for i in range(2)]
        for job in jobs:
            indexing.track(job)
        messages = [{"role": "user", "content": "Save both papers."}]
        events = []
        with (
            patch("utils.agent.stream_completion", side_effect=[reply("Draft"), reply("Final")]) as model,
            observe_agent(lambda event, details: events.append(event)),
            closing(stream_turn(messages, arxiv_enabled=False, indexing=indexing)) as turn,
        ):
            waiting = next(turn)
            self.assertIsInstance(waiting, Activity)
            self.assertIn("等待 2 个后台论文向量任务", waiting.text)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(len(messages), 1)
            self.assertNotIn("turn_completed", events)
            for job in jobs:
                job.future.set_result({**job.pending(), "status": "indexed"})
            output = list(turn)

        self.assertEqual([part for part in output if isinstance(part, str)], ["Final"])
        self.assertEqual(events.count("turn_completed"), 1)
        self.assertEqual(events.count("paper_vectorization_completed"), 2)
        self.assertEqual(model.call_count, 2)
        for job in jobs:
            self.assertIn(job.id, str(model.call_args.args[0]))
        self.assertEqual(messages[-1]["content"], "Final")
        self.assertEqual(indexing.completed(), {})

    def test_successful_sync_and_async_calls_restart_idle_timer_and_ignore_late_result(self):
        indexing = VectorizationSession()
        first = VectorizationJob("indexed-job", "first-paper", Future())
        last = VectorizationJob("late-job", "last-paper", Future())
        indexing.track(first)
        indexing.track(last)
        now = 100
        messages = [{"role": "user", "content": "Index both papers and check the time."}]
        calls = []

        def model(request, tools, **kwargs):
            nonlocal now
            calls.append((request, tools, kwargs["tool_choice"]))
            if len(calls) == 1:
                now = 1_200
                return tool_call(CURRENT_TIME, {})
            if len(calls) == 2:
                now = 2_300
                first.future.set_result({**first.pending(), "status": "indexed"})
                return reply("Draft before seeing first result")
            if len(calls) == 3:
                now = 3_400
                return reply("Draft before deadline")
            return reply("Partial final answer")

        with (
            patch("utils.agent.monotonic", side_effect=lambda: now),
            patch("utils.agent.get_current_time", return_value={"time": "12:00"}),
            patch("utils.agent.stream_completion", side_effect=model),
            closing(stream_turn(messages, arxiv_enabled=False, current_time_enabled=True, indexing=indexing)) as turn,
        ):
            for part in turn:
                if isinstance(part, Activity) and part.text.startswith("等待 1 个后台论文向量任务"):
                    break
            else:
                self.fail("The updated deadline should allow the turn to wait for the remaining job")
            self.assertEqual(len(calls), 3)
            self.assertIn('"status": "indexed"', str(calls[2][0]))
            self.assertTrue(calls[2][1])
            self.assertEqual(len(messages), 1)
            now = 3_501
            last.future.set_result({**last.pending(), "status": "indexed"})
            output = list(turn)

        self.assertEqual([part for part in output if isinstance(part, str)], ["Partial final answer"])
        self.assertEqual(len(calls), 4)
        request, tools, choice = calls[-1]
        self.assertEqual((tools, choice), ([], "none"))
        self.assertIn('"job_id": "late-job", "paper_id": "last-paper", "status": "timeout"', str(request))
        self.assertEqual(indexing.completed(), {})

    def test_failed_sync_tool_does_not_extend_deadline_and_expired_turn_skips_new_calls(self):
        indexing = VectorizationSession()
        job = VectorizationJob("pending-job", PAPER_ID, Future())
        indexing.track(job)
        now = 0

        def model(request, tools, **kwargs):
            nonlocal now
            if kwargs["tool_choice"] == "none":
                return reply("Timeout final")
            if now >= 1_200:
                self.fail("An extra tool-enabled request ran after the deadline")
            now = 1_199 if now == 0 else 1_200
            return tool_call(CURRENT_TIME, {})

        with (
            patch("utils.agent.monotonic", side_effect=lambda: now),
            patch("utils.agent.get_current_time", return_value={"error": "Unavailable"}) as time_tool,
            patch("utils.agent.stream_completion", side_effect=model) as stream,
        ):
            output = list(stream_turn([{"role": "user", "content": "Check the time."}], arxiv_enabled=False,
                                      current_time_enabled=True, indexing=indexing))

        time_tool.assert_called_once()
        self.assertEqual(stream.call_count, 3)
        self.assertEqual([part for part in output if isinstance(part, str)], ["Timeout final"])
        self.assertFalse(job.future.done())
        self.assertEqual(indexing.unreported(set()), [])

    def test_complit_scores_the_answer_after_indexing_finishes_during_a_draft(self):
        future = Future()
        job = VectorizationJob("paper-job", PAPER_ID, future)
        target = VERSION.split("v")[0]
        sample = Sample("standard-1", "standard", "cs", ("Find and save the matching paper.",), "Evidence", target)
        draft = json.dumps({"title": "Wrong", "arxiv_id": "2401.12345", "rationale": "Draft", "confidence": "low"})
        final = json.dumps({"title": "Evidence", "arxiv_id": target, "rationale": "Match", "confidence": "high"})

        def save_paper(*args, indexing, **kwargs):
            indexing.track(job)
            return {"ingest_status": "pending", "vectorization": job.pending()}

        def finish_indexing_during_draft():
            yield {"delta": {"content": draft}}
            future.set_result({**job.pending(), "status": "indexed"})
            yield {"finish_reason": "stop"}

        save_call = tool_call(READ_ARXIV, {"arxiv_id": VERSION, "save_to_kb": True})
        with (
            patch("utils.agent.read_arxiv_passages", side_effect=save_paper),
            patch(
                "utils.agent.stream_completion", side_effect=[save_call, finish_indexing_during_draft(), reply(final)],
            ) as model,
        ):
            row = evaluate_sample(sample, Config(arxiv_enabled=False, rag=self.options, arxiv_fulltext_enabled=True))

        self.assertEqual(model.call_count, 3)
        request = model.call_args.args[0]
        self.assertIn('"status": "indexed"', str(request))
        self.assertIn('"ingest_status": "pending"', str(request))
        self.assertNotIn(draft, str(request))
        self.assertTrue(row["correct"])
        self.assertEqual(row["raw_final_answer"], final)
        self.assertEqual(row["turns"][0]["visible_answer"], final)

    def test_failed_status_is_delivered_in_the_same_turn_and_survives_model_failure(self):
        future = Future()
        job = VectorizationJob("same-job", PAPER_ID, future)
        indexing = VectorizationSession()
        indexing.track(job)
        messages = [{"role": "user", "content": "First turn"}]

        def finish_with_failure():
            future.set_result({**job.pending(), "status": "failed", "error": "Provider unavailable"})
            yield {"finish_reason": "stop"}

        with patch("utils.agent.stream_completion", side_effect=[finish_with_failure(), ModelError("Connection lost")]) as model:
            with self.assertRaises(ModelError):
                list(stream_turn(messages, arxiv_enabled=False, indexing=indexing))
        self.assertNotIn("same-job", str(model.call_args_list[0].args[0]))
        self.assertIn('"status": "failed"', str(model.call_args_list[1].args[0]))
        self.assertIn(job, indexing.completed())
        self.assertEqual(messages, [{"role": "user", "content": "First turn"}])

        with patch("utils.agent.stream_completion", return_value=reply()) as model:
            list(stream_turn(messages, arxiv_enabled=False, indexing=indexing))
        self.assertIn('"status": "failed"', str(model.call_args.args[0]))
        self.assertEqual(indexing.completed(), {})
        with patch("utils.agent.stream_completion", return_value=reply()) as model:
            list(stream_turn([{"role": "user", "content": "A separate conversation"}], arxiv_enabled=False))
        self.assertNotIn("same-job", str(model.call_args.args[0]))


if __name__ == "__main__":
    unittest.main()
