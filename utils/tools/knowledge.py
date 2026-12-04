import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import hypot
from pathlib import Path

from ..config import RagConfig
from ..document import Passage
from ..llm import JsonObject
from .chunking import CHUNKER_VERSION
from .current_time import utc_now
from .retrieval import EMBEDDING_MODEL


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
    vector_model TEXT,
    vector TEXT,
    UNIQUE(document_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(heading, text);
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


def find_paper(db: sqlite3.Connection, paper_id: str):
    return db.execute(
        "SELECT * FROM documents WHERE kind = 'paper' AND (id = ? OR series = ?) ORDER BY version DESC LIMIT 1",
        (paper_id, paper_id),
    ).fetchone()


def chunks_for(db: sqlite3.Connection, document_id: str) -> list[Passage]:
    rows = db.execute("SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal", (document_id,))
    return [Passage(row["text"], row["heading"], row["locator"]) for row in rows]


def missing_vectors(db: sqlite3.Connection, document_id: str) -> list[sqlite3.Row]:
    return db.execute(
        """
        SELECT c.id, c.text, c.heading, d.title FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.document_id = ? AND (c.vector_model IS NULL OR c.vector_model <> ?)
        ORDER BY c.ordinal
        """,
        (document_id, EMBEDDING_MODEL),
    ).fetchall()


def save_vectors(db: sqlite3.Connection, document_id: str, content_hash: str, vectors: list[tuple[int, list[float]]]):
    db.executemany(
        """UPDATE chunks SET vector = ?, vector_model = ?
           WHERE id = ? AND document_id = ?
             AND EXISTS (SELECT 1 FROM documents WHERE id = ? AND content_hash = ?)""",
        [
            (json.dumps(vector), EMBEDDING_MODEL, row_id, document_id, document_id, content_hash)
            for row_id, vector in vectors
        ],
    )


def document_evidence(row: sqlite3.Row, options: RagConfig, now: datetime) -> JsonObject:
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


def search_documents(
    db: sqlite3.Connection, kind: str, query: str, after: str | None, before: str | None, limit: int,
) -> list[sqlite3.Row]:
    expression = query_expression(query)
    if not expression:
        return []
    return db.execute(
        """
        WITH ranked AS (
            SELECT d.*, bm25(document_fts, 0.0, 4.0, 1.0, 2.0) AS score
            FROM document_fts JOIN documents d ON d.id = document_fts.document_id
            WHERE document_fts MATCH ? AND d.kind = ?
              AND (? IS NULL OR SUBSTR(d.published_at, 1, 10) >= ?)
              AND (? IS NULL OR SUBSTR(d.published_at, 1, 10) <= ?)
              AND (d.kind <> 'paper' OR d.version = (
                  SELECT MAX(version) FROM documents WHERE series = d.series
              ))
        ) SELECT * FROM ranked ORDER BY score, id LIMIT ?
        """,
        (expression, kind, after, after, before, before, limit),
    ).fetchall()


def _record_ids(db: sqlite3.Connection, paper_ids: list[str]) -> list[str]:
    ids = []
    for paper_id in paper_ids:
        row = db.execute(
            """SELECT d.id FROM documents d WHERE kind = 'paper' AND (id = ? OR series = ?)
               AND EXISTS (SELECT 1 FROM chunks c WHERE c.document_id = d.id)
               ORDER BY version DESC LIMIT 1""",
            (paper_id, paper_id),
        ).fetchone()
        if row is not None and row["id"] not in ids:
            ids.append(row["id"])
    return ids


def search_chunks(
    db: sqlite3.Connection, paper_ids: list[str], query: str, limit: int, query_vector: list[float] | None,
) -> list[tuple[sqlite3.Row, sqlite3.Row]]:
    ids = _record_ids(db, paper_ids)
    if not ids:
        return []
    marks = ", ".join("?" for _ in ids)
    expression = query_expression(query)
    lexical = db.execute(
        f"""SELECT c.id FROM chunk_fts JOIN chunks c ON c.id = chunk_fts.rowid
            WHERE chunk_fts MATCH ? AND c.document_id IN ({marks})
            ORDER BY bm25(chunk_fts, 2.0, 1.0), c.id LIMIT ?""",
        (expression, *ids, limit * 4),
    ).fetchall() if expression else []
    scores = {row["id"]: 1 / (60 + rank) for rank, row in enumerate(lexical, 1)}
    if query_vector and (query_norm := hypot(*query_vector)):
        rows = db.execute(
            f"""SELECT c.id, c.vector FROM chunks c WHERE c.document_id IN ({marks}) AND c.vector_model = ?
                AND NOT EXISTS (SELECT 1 FROM chunks p WHERE p.document_id = c.document_id
                                AND (p.vector_model IS NULL OR p.vector_model <> ?))""",
            (*ids, EMBEDDING_MODEL, EMBEDDING_MODEL),
        )
        similarities = []
        for row in rows:
            vector = json.loads(row["vector"])
            if len(vector) == len(query_vector) and (norm := hypot(*vector)):
                cosine = sum(a * b for a, b in zip(vector, query_vector)) / (norm * query_norm)
                similarities.append((cosine, row["id"]))
        for rank, (_, row_id) in enumerate(sorted(similarities, reverse=True)[:limit * 4], 1):
            scores[row_id] = scores.get(row_id, 0.0) + 1 / (60 + rank)
    results = []
    for row_id in sorted(scores, key=lambda key: (-scores[key], key))[:limit]:
        chunk = db.execute("SELECT * FROM chunks WHERE id = ?", (row_id,)).fetchone()
        document = db.execute("SELECT * FROM documents WHERE id = ?", (chunk["document_id"],)).fetchone()
        results.append((document, chunk))
    return results


def has_vectors(db: sqlite3.Connection, paper_ids: list[str]) -> bool:
    ids = _record_ids(db, paper_ids)
    if not ids:
        return False
    marks = ", ".join("?" for _ in ids)
    return db.execute(
        f"""SELECT 1 FROM chunks c WHERE c.document_id IN ({marks}) AND c.vector_model = ?
            AND NOT EXISTS (SELECT 1 FROM chunks p WHERE p.document_id = c.document_id
                            AND (p.vector_model IS NULL OR p.vector_model <> ?)) LIMIT 1""",
        (*ids, EMBEDDING_MODEL, EMBEDDING_MODEL),
    ).fetchone() is not None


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
