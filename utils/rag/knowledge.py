import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ..config import RagConfig
from ..document import Passage
from ..llm import JsonObject
from .chunking import CHUNKER_VERSION
from ..tools.current_time import utc_now


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    series TEXT NOT NULL,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    url TEXT NOT NULL,
    published_at TEXT,
    source_updated_at TEXT,
    ingested_at TEXT NOT NULL,
    last_checked_at TEXT,
    metadata TEXT NOT NULL,
    content_hash TEXT
);
CREATE INDEX IF NOT EXISTS document_series ON documents(series, version);
CREATE VIRTUAL TABLE IF NOT EXISTS document_fts USING fts5(
    document_id UNINDEXED, title, summary, keywords
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    heading TEXT NOT NULL,
    locator TEXT NOT NULL,
    chunker_version TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(heading, text);
CREATE TABLE IF NOT EXISTS paper_vector_jobs (
    collection TEXT NOT NULL,
    version_id TEXT NOT NULL REFERENCES documents(id),
    status TEXT NOT NULL,
    vectors_saved INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    PRIMARY KEY(collection, version_id)
);
"""

_TERMS = re.compile(r"[\u3400-\u9fff]+|(?:(?![\u3400-\u9fff])[^\W_])+")
_CJK = re.compile(r"[\u3400-\u9fff]")
_STOP_WORDS = frozenset(
    "a an and are as at be by can did do does for from how i in is it of on or that the to was were what which with".split()
)


@dataclass(frozen=True)
class Document:
    id: str
    kind: str
    title: str
    summary: str
    url: str = ""
    series: str = ""
    version: int = 0
    published_at: str | None = None
    source_updated_at: str | None = None
    last_checked_at: str | None = None
    metadata: JsonObject = field(default_factory=dict)


def search_terms(text: str, *, for_query: bool = False) -> list[str]:
    terms = []
    for match in _TERMS.finditer(text.casefold()):
        word = match[0]
        if _CJK.fullmatch(word[0]):
            terms.extend(word[index:index + 2] for index in range(max(1, len(word) - 1)))
            if not for_query and len(word) > 1:
                terms.extend(word)
        else:
            terms.append(word)
    return terms


def query_expression(query: str) -> str:
    terms = list(dict.fromkeys(search_terms(query, for_query=True)))
    selected = [term for term in terms if term not in _STOP_WORDS] or terms
    return " OR ".join(f'"{term}"' for term in selected[:40])


@contextmanager
def open_knowledge(path: Path, *, writable: bool = False):
    if not writable and not path.is_file():
        yield None
        return
    if writable:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path)
    else:
        db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        db.row_factory = sqlite3.Row
        if writable:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
        yield db
    finally:
        db.close()


def save_document(db: sqlite3.Connection, document: Document, chunks: list[Passage] | None = None) -> str:
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")
    existing = db.execute(
        "SELECT rowid, ingested_at, title, summary, metadata, content_hash FROM documents WHERE id = ?", (document.id,),
    ).fetchone()
    ingested_at = existing["ingested_at"] if existing else utc_now().isoformat(timespec="seconds")
    old_hash = existing["content_hash"] if existing else None
    content_hash = (
        hashlib.sha256(json.dumps(
            [CHUNKER_VERSION, [(chunk.text, chunk.heading, chunk.locator) for chunk in chunks]], ensure_ascii=False,
        ).encode()).hexdigest() if chunks is not None else old_hash
    )
    metadata = json.dumps(document.metadata, ensure_ascii=False, sort_keys=True)
    saved = db.execute(
        """
        INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title, summary = excluded.summary, url = excluded.url,
            published_at = COALESCE(excluded.published_at, documents.published_at),
            source_updated_at = COALESCE(excluded.source_updated_at, documents.source_updated_at),
            last_checked_at = COALESCE(excluded.last_checked_at, documents.last_checked_at),
            metadata = excluded.metadata, content_hash = excluded.content_hash
        """,
        (
            document.id, document.kind, document.series or document.id, document.version, document.title,
            document.summary, document.url, document.published_at, document.source_updated_at,
            ingested_at, document.last_checked_at, metadata, content_hash,
        ),
    )
    if existing is None or (document.title, document.summary, metadata) != (
        existing["title"], existing["summary"], existing["metadata"],
    ):
        rowid = existing["rowid"] if existing else saved.lastrowid
        db.execute(
            "INSERT OR REPLACE INTO document_fts(rowid, document_id, title, summary, keywords) VALUES (?, ?, ?, ?, ?)",
            (
                rowid, document.id,
                " ".join(search_terms(document.title)),
                " ".join(search_terms(document.summary)),
                " ".join(search_terms(" ".join([
                    *document.metadata.get("keywords", []), *document.metadata.get("categories", []),
                ]))),
            ),
        )
    if chunks is not None and old_hash != content_hash:
        db.execute("DELETE FROM chunk_fts WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)", (document.id,))
        db.execute("DELETE FROM chunks WHERE document_id = ?", (document.id,))
        for index, chunk in enumerate(chunks):
            row_id = db.execute(
                "INSERT INTO chunks(document_id, ordinal, text, heading, locator, chunker_version) VALUES (?, ?, ?, ?, ?, ?)",
                (document.id, index, chunk.text, chunk.heading, chunk.locator, CHUNKER_VERSION),
            ).lastrowid
            db.execute(
                "INSERT INTO chunk_fts(rowid, heading, text) VALUES (?, ?, ?)",
                (row_id, " ".join(search_terms(chunk.heading)), " ".join(search_terms(chunk.text))),
            )
    return content_hash or ""


def find_paper(db: sqlite3.Connection, paper_id: str) -> sqlite3.Row | None:
    return db.execute(
        """SELECT d.* FROM documents d WHERE d.kind = 'paper' AND (d.id = ? OR d.series = ?)
           ORDER BY d.version DESC, d.id LIMIT 1""",
        (paper_id, paper_id),
    ).fetchone()


def resolve_paper_ids(db: sqlite3.Connection, paper_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(
        row["id"] for paper_id in paper_ids if (row := find_paper(db, paper_id))
    ))


def document_evidence(row: sqlite3.Row | JsonObject, options: RagConfig, now: datetime) -> JsonObject:
    metadata = json.loads(row["metadata"])
    checked = row["last_checked_at"]
    hours = options.paper_recheck_hours if row["kind"] == "paper" else (
        options.news_recheck_hours if metadata.get("news") else options.general_recheck_hours
    )
    freshness = "unknown" if not checked else (
        "recheck" if now - datetime.fromisoformat(checked) >= timedelta(hours=hours) else "checked"
    )
    return {
        **metadata,
        "id": row["id"],
        "paper_id": row["series"] if row["kind"] == "paper" else None,
        "version": row["version"] or None,
        "title": row["title"],
        "url": row["url"] or None,
        "published_at": row["published_at"],
        "source_updated_at": row["source_updated_at"],
        "ingested_at": row["ingested_at"],
        "last_checked_at": checked,
        "freshness": freshness,
    }


def document_scope(
    kind: str, record_ids: list[str] | None, after: str | None, before: str | None,
) -> tuple[str, list[str]]:
    conditions = ["d.kind = ?"]
    parameters = [kind]
    if record_ids is not None:
        if record_ids:
            marks = ", ".join("?" for _ in record_ids)
            conditions.append(f"d.id IN ({marks})")
            parameters.extend(record_ids)
        else:
            conditions.append("0")
    if after:
        conditions.append("SUBSTR(d.published_at, 1, 10) >= ?")
        parameters.append(after)
    if before:
        conditions.append("SUBSTR(d.published_at, 1, 10) <= ?")
        parameters.append(before)
    return " AND ".join(conditions), parameters


def search_documents(
    db: sqlite3.Connection, kind: str, query: str, after: str | None, before: str | None, limit: int,
    *, record_ids: list[str] | None = None,
) -> list[sqlite3.Row]:
    expression = query_expression(query)
    if not expression:
        return []
    predicate, args = document_scope(kind, record_ids, after, before)
    latest = """
        AND d.version = (SELECT MAX(version) FROM documents WHERE series = d.series)
    """ if kind == "paper" and record_ids is None else ""
    return db.execute(
        f"""
        WITH ranked AS (
            SELECT d.*, bm25(document_fts, 0.0, 4.0, 1.0, 2.0) AS score
            FROM document_fts JOIN documents d ON d.id = document_fts.document_id
            WHERE document_fts MATCH ? AND {predicate} {latest}
        ) SELECT * FROM ranked ORDER BY score, id LIMIT ?
        """,
        (expression, *args, limit),
    ).fetchall()


def paper_documents(
    db: sqlite3.Connection, record_ids: list[str], after: str | None, before: str | None, limit: int,
) -> list[sqlite3.Row]:
    predicate, args = document_scope("paper", record_ids, after, before)
    return db.execute(
        f"SELECT d.* FROM documents d WHERE {predicate} ORDER BY d.id LIMIT ?",
        (*args, limit),
    ).fetchall()


def general_excerpt(db: sqlite3.Connection, document_id: str, query: str) -> str | None:
    expression = query_expression(query)
    if not expression:
        return None
    row = db.execute(
        """SELECT c.text FROM chunk_fts JOIN chunks c ON c.id = chunk_fts.rowid
           WHERE chunk_fts MATCH ? AND c.document_id = ?
           ORDER BY bm25(chunk_fts, 2.0, 1.0), c.id LIMIT 1""",
        (expression, document_id),
    ).fetchone()
    return row["text"] if row is not None else None
