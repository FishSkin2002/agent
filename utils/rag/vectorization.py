"""Background jobs for adding semantic vectors to saved paper passages."""

import hashlib
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import Context
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Lock

from filelock import FileLock

from ..config import RagConfig
from ..llm import JsonObject
from ..observability import emit_agent_event
from ..tools.retrieval import EMBEDDING_BATCH_SIZE, EmbeddingError, embed_texts
from .chunking import CHUNKER_VERSION
from .knowledge import open_knowledge
from .qdrant import QdrantError, QdrantFulltext


SYNC_WAIT_SECONDS = 20
EMBEDDING_TIMEOUT = 30
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="paper-vector")
_lock = Lock()
_active: dict[tuple[Path, str], "VectorizationJob"] = {}


@dataclass(eq=False, frozen=True)
class VectorizationJob:
    id: str
    paper_id: str
    future: Future[JsonObject]

    def pending(self) -> JsonObject:
        return {"job_id": self.id, "paper_id": self.paper_id, "status": "pending"}


class VectorizationSession:
    """Track the jobs whose results belong in a conversation."""

    def __init__(self) -> None:
        self._pending: dict[VectorizationJob, None] = {}

    def track(self, job: VectorizationJob) -> None:
        self._pending[job] = None

    def forget(self, job: VectorizationJob) -> None:
        self._pending.pop(job, None)

    def completed(self) -> dict[VectorizationJob, JsonObject]:
        return {job: job.future.result() for job in self._pending if job.future.done()}

    def unreported(self, notified: set[VectorizationJob]) -> list[VectorizationJob]:
        return [job for job in self._pending if job not in notified]

    def adopt(self, other: "VectorizationSession") -> None:
        self._pending.update(other._pending)

    def acknowledge(self, completed: set[VectorizationJob]) -> None:
        for job in completed:
            self.forget(job)

    def clear(self) -> None:
        self._pending.clear()


def _collection_key(options: RagConfig) -> str:
    return f"{options.qdrant_url.rstrip('/')}/{options.qdrant_collection}/{CHUNKER_VERSION}"


def _job_id(collection: str, version_id: str) -> str:
    return hashlib.sha256(f"{collection}\n{version_id}".encode()).hexdigest()


def _outcome(job_id: str, version_id: str, status: str, vectors_saved: int, error: str | None) -> JsonObject:
    result = {"job_id": job_id, "paper_id": version_id, "status": status, "vectors_saved": vectors_saved}
    if error:
        result["error"] = error
    return result


def _write_status(db_path: Path, collection: str, version_id: str, status: str, saved: int, error: str | None) -> None:
    with open_knowledge(db_path, writable=True) as db, db:
        db.execute(
            """UPDATE paper_vector_jobs SET status = ?, vectors_saved = ?, error = ?
               WHERE collection = ? AND version_id = ?""",
            (status, saved, error, collection, version_id),
        )


def _run_job(options: RagConfig, db_path: Path, collection: str, version_id: str, job_id: str) -> JsonObject:
    lock_path = db_path.parent / f".{db_path.name}.vector-locks" / f"{job_id}.lock"
    saved = 0
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(lock_path):
            with open_knowledge(db_path) as db:
                row = db.execute(
                    """SELECT j.status, j.vectors_saved, j.error, d.title
                       FROM paper_vector_jobs j JOIN documents d ON d.id = j.version_id
                       WHERE j.collection = ? AND j.version_id = ?""",
                    (collection, version_id),
                ).fetchone()
            if row is None:
                return _outcome(job_id, version_id, "failed", 0, "向量任务缺少已入库的论文记录。")
            # A worker from another process may have finished while we waited for the lock.
            if row["status"] in {"indexed", "failed"}:
                return _outcome(job_id, version_id, row["status"], row["vectors_saved"], row["error"])

            _write_status(db_path, collection, version_id, "running", 0, None)
            status = "indexed"
            error = None
            try:
                store = QdrantFulltext(options)
                pending = store.missing_vectors(version_id)
                while batch := list(islice(pending, EMBEDDING_BATCH_SIZE)):
                    texts = [
                        "\n".join(filter(None, (row["title"], point["payload"]["heading"], point["payload"]["text"])))
                        for point in batch
                    ]
                    vectors = embed_texts(texts, timeout=EMBEDDING_TIMEOUT)
                    store.save_vectors(batch, vectors)
                    saved += len(batch)
            except (EmbeddingError, QdrantError) as failure:
                status, error = "failed", str(failure)
                if failure.kind != "other":
                    error += f" [{failure.kind}]"
            except Exception as failure:
                status, error = "failed", f"向量化任务失败（{type(failure).__name__}）。"
            _write_status(db_path, collection, version_id, status, saved, error)
            return _outcome(job_id, version_id, status, saved, error)
    except (OSError, sqlite3.Error):
        # An interrupted status write leaves a recoverable queue row. Qdrant keeps committed batches.
        return _outcome(job_id, version_id, "failed", saved, "无法读取或保存向量任务状态。")
    except Exception as failure:
        return _outcome(job_id, version_id, "failed", saved, f"无法执行向量任务（{type(failure).__name__}）。")


def schedule_vectorization(
    options: RagConfig, version_id: str, *, recover: bool = False,
) -> tuple[VectorizationJob, bool]:
    db_path = options.db_path.resolve()
    collection = _collection_key(options)
    job_id = _job_id(collection, version_id)
    key = (db_path, job_id)
    created = False
    with _lock:
        if (existing := _active.get(key)) is not None and not existing.future.done():
            return existing, False
        if not recover:
            with open_knowledge(db_path, writable=True) as db, db:
                queued = db.execute(
                    """INSERT INTO paper_vector_jobs(collection, version_id, status) VALUES (?, ?, 'pending')
                       ON CONFLICT(collection, version_id) DO UPDATE
                       SET status = 'pending', vectors_saved = 0, error = NULL
                       WHERE paper_vector_jobs.status IN ('indexed', 'failed')""",
                    (collection, version_id),
                )
                created = queued.rowcount == 1
        # Do not carry event observers or terminal callbacks from the originating turn into a worker.
        future = _executor.submit(Context().run, _run_job, options, db_path, collection, version_id, job_id)
        job = VectorizationJob(job_id, version_id, future)
        _active[key] = job

    def remove(completed: Future[JsonObject]) -> None:
        with _lock:
            if _active.get(key) is job:
                del _active[key]

    future.add_done_callback(remove)
    return job, created


def resume_vectorization(options: RagConfig) -> None:
    """Restart persisted unfinished jobs when opening the configured knowledge base."""
    if not (options.enabled and options.paper_fulltext):
        return
    try:
        with open_knowledge(options.db_path) as db:
            if db is None or db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'paper_vector_jobs'",
            ).fetchone() is None:
                return
            pending = db.execute(
                """SELECT version_id FROM paper_vector_jobs
                   WHERE collection = ? AND status IN ('pending', 'running')""", (_collection_key(options),),
            ).fetchall()
        for row in pending:
            schedule_vectorization(options, row["version_id"], recover=True)
    except (OSError, sqlite3.Error) as error:
        emit_agent_event("paper_vectorization_recovery_error", error_type=type(error).__name__)
