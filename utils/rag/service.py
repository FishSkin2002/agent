import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import TimeoutError
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote

from ..config import RagConfig, RetrievalOptions
from ..document import Passage
from ..llm import JsonObject
from ..observability import emit_agent_event, observing_agent
from ..tools.arxiv import ArxivSearchError
from ..tools.arxiv_fulltext import FulltextError, get_arxiv_fulltext, parse_arxiv_id, resolve_arxiv_paper, version_info
from ..tools.current_time import utc_now
from ..tools.google import parse_date, search_google
from ..tools.retrieval import (
    EMBEDDING_DIMENSIONS, EmbeddingError, RerankError, embed_texts, fulltext_queries,
    rerank_passages,
)
from . import vectorization
from .chunking import CHUNKER_VERSION, split_passages
from .knowledge import (
    Document, document_evidence, find_paper, general_excerpt, open_knowledge, paper_documents, resolve_paper_ids,
    save_document, search_documents, search_terms,
)
from .qdrant import QdrantError, QdrantFulltext, fulltext_filter


COLLECTIONS = ("general", "paper_metadata", "paper_fulltext")
_MAX_SNIPPET_CHARS = 1800


def _query(query: str, *, optional=False) -> str:
    if not isinstance(query, str) or not int(not optional) <= len(query.strip()) <= 400:
        raise ValueError("query 必须符合长度限制（最多 400 个字符）。")
    return query.strip()


def _citation(base: str | None, locator: str) -> str | None:
    if not base:
        return None
    return base + quote(locator, safe="#=-._:") if locator else base


def _indexed_versions(store: QdrantFulltext, paper_ids: list[str]) -> dict[str, list[JsonObject]]:
    by_series = {}
    for identifier, count in store.versions(paper_ids).items():
        series, number = version_info(identifier.removeprefix("arxiv:"))
        by_series.setdefault(f"arxiv:{series}", []).append({
            "id": identifier, "version": number, "chunk_count": count,
        })
    for versions in by_series.values():
        versions.sort(key=lambda version: version["version"], reverse=True)
    return by_series


def _search_fulltext(
    query: str | None, options: RagConfig, retrieval: RetrievalOptions, preparation: JsonObject,
    paper_ids: list[str] | None, after: date | None, before: date | None, offset: int, limit: int,
    result: JsonObject, now: datetime,
) -> JsonObject:
    store = QdrantFulltext(options)
    if not store.exists():
        return result
    identifiers = None
    if paper_ids is not None:
        versions = _indexed_versions(store, paper_ids)
        available = {version["id"] for entries in versions.values() for version in entries}
        identifiers = []
        for identifier in paper_ids:
            if identifier in available:
                identifiers.append(identifier)
            elif identifier in versions:
                identifiers.append(versions[identifier][0]["id"])
        if not identifiers:
            return result

    scope = fulltext_filter(identifiers, after, before)
    if query is None:
        hits = store.chunks(scope)
        result["retrieval"] = "linked"
        result["next_offset"] = offset + limit if len(hits) > offset + limit else None
        hits = hits[offset:offset + limit]
    else:
        lexical, hypothetical, steps = fulltext_queries(query, preparation, retrieval)
        embedding_inputs = [*lexical, hypothetical] if hypothetical else lexical
        notes = []
        vectors = []
        hyde_stage = "disabled" if not retrieval.hyde else "missing_hypothesis" if not hypothetical else "unavailable_vectors"
        if store.has_vectors(scope):
            try:
                if hypothetical:
                    emit_agent_event("embedding_query", source="rag:paper_fulltext", hypothetical_abstract=hypothetical)
                vectors = embed_texts(embedding_inputs, timeout=8)
                if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
                    vectors = []
                    raise EmbeddingError(f"正文查询向量必须为 {EMBEDDING_DIMENSIONS} 维。")
            except EmbeddingError as error:
                if hypothetical:
                    hyde_stage = "fallback"
                emit_agent_event("retrieval_degraded", source="rag:paper_fulltext", stage="embedding")
                notes.append(f"{error} 已用关键词检索。")
        if vectors and hypothetical:
            steps.append("hyde_recall")
            hyde_stage = "used"
        emit_agent_event("hyde_recall", source="rag:paper_fulltext", status=hyde_stage)
        for query_variant in lexical:
            emit_agent_event("search_query", source="rag:paper_fulltext", query=query_variant, channel="lexical")
        if vectors:
            for query_variant in embedding_inputs:
                emit_agent_event("search_query", source="rag:paper_fulltext", query=query_variant, channel="dense")
        hits = store.search(scope, lexical, vectors, max(20, 4 * limit))
        pool = None
        if observing_agent():
            pool = [hit["paper"].get("series") or hit["paper"].get("url") for hit in hits]
            emit_agent_event("search_candidates", source="rag:paper_fulltext", candidates=pool, raw_count=len(hits))
        if len(lexical) + len(vectors) > 1:
            steps.append("rrf")
        if len(hits) > 1:
            passages = ["\n".join(filter(None, (hit["paper"]["title"], hit["heading"], hit["text"]))) for hit in hits]
            try:
                order = rerank_passages(query, passages, limit)
            except RerankError as error:
                emit_agent_event(
                    "rerank", source="rag:paper_fulltext", method="passage_rerank", status="failed", before=pool,
                )
                notes.append(f"{error} 已沿用召回排名。")
            else:
                hits = [hits[index] for index in order]
                if pool is not None:
                    emit_agent_event(
                        "rerank", source="rag:paper_fulltext", method="passage_rerank", status="applied",
                        before=pool, after=[pool[index] for index in order], return_limit=limit,
                    )
                steps.append("rerank")
        result["retrieval"] = "hybrid" if vectors else "bm25"
        result["retrieval_steps"] = steps
        if notes:
            result["note"] = " ".join(notes)
        hits = hits[:limit]

    for chunk in hits:
        row = chunk["paper"]
        evidence = document_evidence(row, options, now)
        result["results"].append({
            **evidence,
            "abstract": row["summary"][:_MAX_SNIPPET_CHARS],
            "evidence_type": "paper_fulltext",
            "chunk_id": f"{row['id']}:{chunk['chunker_version']}:{chunk['ordinal']}",
            "ordinal": chunk["ordinal"],
            "heading": chunk["heading"],
            "location": chunk["locator"],
            "citation_url": _citation(evidence.get("fulltext_url"), chunk["locator"]),
            "text": chunk["text"] if query is None else chunk["text"][:_MAX_SNIPPET_CHARS],
        })
    if hits:
        result["status"] = "ok"
    return result


def search_knowledge(
    collection: str | None = None,
    query: str | None = None,
    *,
    options: RagConfig,
    paper_ids: list[str] | None = None,
    max_results: int = 5,
    published_after: str | None = None,
    published_before: str | None = None,
    offset: int = 0,
    level: str | None = None,
    retrieval: RetrievalOptions = RetrievalOptions(),
    preparation: JsonObject | None = None,
) -> JsonObject:
    """Search a collection directly, or follow a known paper ID across collections."""
    if collection is None:
        collection = level
    elif level is not None and collection != level:
        raise ValueError("collection 与旧参数 level 的值必须一致。")
    if collection not in COLLECTIONS or not options.enabled or not getattr(options, collection):
        raise ValueError("所选知识库未启用。")
    if query is not None:
        query = _query(query)
    if preparation is not None and not isinstance(preparation, dict):
        raise ValueError("preparation 必须是 JSON 对象。")
    if paper_ids is not None and (
        collection == "general" or not isinstance(paper_ids, list) or not 1 <= len(paper_ids) <= 20
        or any(not isinstance(item, str) or not 1 <= len(item) <= 100 for item in paper_ids)
    ):
        raise ValueError("paper_ids 仅用于论文知识库，须包含 1 至 20 个论文或版本 ID。")
    if query is None and not paper_ids:
        raise ValueError("请提供检索问题，或通过论文 ID 查找已关联的资料。")
    if type(max_results) is not int or not 1 <= max_results <= 10:
        raise ValueError("max_results 必须为 1 至 10 的整数。")
    if type(offset) is not int or not 0 <= offset <= 9_223_372_036_854_775_807:
        raise ValueError("offset 须为可用的非负整数。")
    browse_fulltext = collection == "paper_fulltext" and query is None
    if offset and not browse_fulltext:
        raise ValueError("offset 仅用于沿论文 ID 分页读取正文。")
    after, before = parse_date(published_after), parse_date(published_before)
    if after and before and after > before:
        raise ValueError("起始日期必须早于或等于截止日期。")

    now = utc_now()
    result = {"collection": collection, "as_of": now.isoformat(timespec="seconds"), "status": "no_match", "results": []}
    if collection == "paper_fulltext":
        try:
            return _search_fulltext(
                query, options, retrieval, preparation or {}, paper_ids, after, before, offset, max_results, result, now,
            )
        except QdrantError as error:
            return {**result, "status": "unavailable", "error": str(error)}

    with open_knowledge(options.db_path) as db:
        if db is None:
            return result
        record_ids = None if paper_ids is None else resolve_paper_ids(db, paper_ids)
        kind = "general" if collection == "general" else "paper"
        if query is None:
            rows = paper_documents(db, record_ids or [], published_after, published_before, max_results)
            result["retrieval"] = "linked"
        else:
            emit_agent_event("search_plan", source=f"rag:{collection}", base_query=query)
            emit_agent_event("search_query", source=f"rag:{collection}", query=query)
            rows = search_documents(
                db, kind, query, published_after, published_before, max_results, record_ids=record_ids,
            )
            result["retrieval"] = "bm25"
        versions = {}
        if kind == "paper" and options.paper_fulltext:
            try:
                versions = _indexed_versions(QdrantFulltext(options), list({row["series"] for row in rows}))
            except QdrantError as error:
                result["note"] = f"{error} 暂时无法核对正文版本。"
        for row in rows:
            evidence = document_evidence(row, options, now)
            if kind == "paper":
                evidence["abstract"] = row["summary"] if query is None else row["summary"][:_MAX_SNIPPET_CHARS]
                evidence["fulltext_versions"] = versions.get(row["series"], [])
                evidence["has_fulltext"] = any(version["id"] == row["id"] for version in evidence["fulltext_versions"])
            else:
                excerpt = general_excerpt(db, row["id"], query)
                evidence["text"] = (excerpt or row["summary"])[:_MAX_SNIPPET_CHARS]
            result["results"].append(evidence)
    if result["results"]:
        result["status"] = "ok"
    return result


def google_knowledge(
    query: str, *, options: RagConfig, save_to_kb: bool = False, **search_options,
) -> JsonObject:
    if not (options.enabled and options.general):
        raise ValueError("通用知识库未启用。")
    if type(save_to_kb) is not bool:
        raise ValueError("save_to_kb 必须是布尔值。")
    response = search_google(query, **search_options)
    if save_to_kb and response["results"]:
        with open_knowledge(options.db_path, writable=True) as db, db:
            for row in response["results"]:
                identifier = "google:" + hashlib.sha256(row["url"].encode()).hexdigest()
                document = Document(
                    id=identifier,
                    kind="general",
                    title=row["title"],
                    summary=row["snippet"],
                    url=row["url"],
                    published_at=row["published_at"],
                    last_checked_at=response["searched_at"],
                    metadata={
                        "evidence_type": response["evidence_type"],
                        "source": row["source"],
                        "news": search_options.get("news", False),
                        "date_text": row["date_text"],
                    },
                )
                passages = split_passages([Passage(document.summary)])
                save_document(db, document, passages)
                stored = db.execute("SELECT ingested_at FROM documents WHERE id = ?", (identifier,)).fetchone()
                row.update(id=identifier, ingested_at=stored["ingested_at"])
    response["saved"] = save_to_kb and bool(response["results"])
    return response


def save_local_document(path: Path, passages: list[Passage], *, options: RagConfig) -> str:
    identifier = "local-file:" + hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest()
    document = Document(
        id=identifier,
        kind="general",
        title=path.name,
        summary="\n\n".join(passage.text for passage in passages),
        metadata={"source": "local_file", "evidence_type": "document_text"},
    )
    with open_knowledge(options.db_path, writable=True) as db, db:
        save_document(db, document, split_passages(passages))
    return identifier


def _paper_from_row(row: sqlite3.Row) -> Document:
    metadata = json.loads(row["metadata"])
    return Document(
        id=row["id"],
        kind="paper",
        title=row["title"],
        summary=row["summary"],
        url=row["url"],
        series=row["series"],
        version=row["version"],
        published_at=row["published_at"],
        source_updated_at=row["source_updated_at"],
        last_checked_at=row["last_checked_at"],
        metadata=metadata,
    )


def _read_result(document: Document, chunks: list[Passage], query: str, *, state: str, notes: list[str]) -> JsonObject:
    terms = set(search_terms(query, for_query=True))
    scores = []
    for index, passage in enumerate(chunks):
        matches = Counter(search_terms(passage.text + " " + passage.heading, for_query=True))
        scores.append((sum(min(matches[term], 4) for term in terms), index))
    matches = [index for score, index in sorted(scores, key=lambda item: (-item[0], item[1])) if score]
    if chunks and query and not matches:
        notes.append("关键词未命中，返回开头片段供定位。")
    selected = matches[:4] if matches else range(min(len(chunks), 3))
    return {
        "status": "ok" if chunks else "unavailable",
        "mode": "passages",
        "paper": {
            **document.metadata,
            "id": document.id,
            "paper_id": document.series,
            "title": document.title,
            "abstract": document.summary[:_MAX_SNIPPET_CHARS],
            "url": document.url,
            "version": document.version,
            "published_at": document.published_at,
            "source_updated_at": document.source_updated_at,
            "last_checked_at": document.last_checked_at,
        },
        "ingest_status": state,
        "notes": notes,
        "results": [
            {
                "chunk_id": f"{document.id}:{CHUNKER_VERSION}:{index}",
                "heading": chunks[index].heading,
                "location": chunks[index].locator,
                "citation_url": _citation(document.metadata.get("fulltext_url"), chunks[index].locator),
                "text": chunks[index].text[:_MAX_SNIPPET_CHARS],
            }
            for index in selected
        ],
    }


def _ingest_paper(
    options: RagConfig, store: QdrantFulltext, document: Document, chunks: list[Passage], cached: bool,
    indexing: vectorization.VectorizationSession | None,
) -> tuple[str, str, list[str], JsonObject | None]:
    with open_knowledge(options.db_path, writable=True) as db, db:
        db.execute("BEGIN IMMEDIATE")
        save_document(db, document)
        stored = dict(find_paper(db, document.id))
    ingested_at = stored["ingested_at"]
    if not chunks:
        return "metadata_only", ingested_at, [], None

    try:
        if cached:
            store.update_paper(stored)
        else:
            store.save(stored, chunks)
    except QdrantError as error:
        return "metadata_only", ingested_at, [str(error)], None

    wait_until = time.monotonic() + vectorization.SYNC_WAIT_SECONDS
    try:
        job, created = vectorization.schedule_vectorization(options, document.id)
    except (OSError, sqlite3.Error):
        return "failed", ingested_at, ["未能登记向量任务。原文已保存，可按关键词查找。"], None
    try:
        wait_seconds = max(0, wait_until - time.monotonic()) if created else 0
        result = job.future.result(timeout=wait_seconds)
    except TimeoutError:
        if indexing is not None:
            indexing.track(job)
        return "pending", ingested_at, ["原文已保存。向量任务在后台继续，可先按关键词查找。"], job.pending()

    if indexing is not None:
        indexing.forget(job)
    notes = [f"{result['error']} 原文已保存，可按关键词查找。"] if result.get("error") else []
    return result["status"], ingested_at, notes, result


def read_arxiv_passages(
    arxiv_id: str, *, options: RagConfig, save_to_kb: bool,
    query: str = "", refresh: bool = False, indexing: vectorization.VectorizationSession | None = None,
) -> JsonObject:
    if not (options.enabled and options.paper_fulltext):
        raise ValueError("论文正文检索未启用。")
    identifier = parse_arxiv_id(arxiv_id)
    _, version = version_info(identifier)
    query = _query(query, optional=True)
    if type(save_to_kb) is not bool or type(refresh) is not bool:
        raise ValueError("save_to_kb 和 refresh 必须是布尔值。")

    now = utc_now()
    document = None
    chunks = []
    cached = False
    notes = []
    store = QdrantFulltext(options)
    cache_checked = set()

    def cached_passages(version_id: str) -> list[Passage]:
        cache_checked.add(version_id)
        try:
            points = store.chunks(fulltext_filter([version_id]))
        except QdrantError as error:
            notes.append(str(error))
            return []
        return [Passage(point["text"], point["heading"], point["locator"]) for point in points]

    with open_knowledge(options.db_path) as db:
        if db is not None and (row := find_paper(db, "arxiv:" + identifier)) is not None:
            document = _paper_from_row(row)
            chunks = cached_passages(document.id)
            refresh = refresh or (not version and document_evidence(row, options, now)["freshness"] != "checked")
            cached = bool(chunks)
    if document is None or refresh or not chunks:
        try:
            paper = resolve_arxiv_paper(identifier)
            resolved = paper["arxiv_id"]
            resolved_series, resolved_version = version_info(resolved)
        except (ArxivSearchError, FulltextError, ValueError) as error:
            if document is None:
                return {"status": "unavailable", "mode": "passages", "error": str(error), "results": []}
            notes.append(f"本次未能核验 arXiv：{error} 返回已有记录。")
        else:
            if document is None or document.id != "arxiv:" + resolved:
                cached = False
                chunks = []
            document = Document(
                id="arxiv:" + resolved,
                kind="paper",
                title=paper["title"],
                summary=paper["abstract"],
                url=paper["url"],
                series="arxiv:" + resolved_series,
                version=resolved_version,
                published_at=paper.get("published_at") or paper.get("submitted_date"),
                source_updated_at=paper.get("source_updated_at") or None,
                last_checked_at=utc_now().isoformat(timespec="seconds"),
                metadata={
                    "arxiv_id": resolved,
                    "authors": paper["authors"],
                    "categories": paper.get("categories", []),
                    **({"fulltext_url": document.metadata["fulltext_url"]} if cached else {}),
                },
            )
            if not cached:
                with open_knowledge(options.db_path) as db:
                    if db is not None and (row := find_paper(db, document.id)) is not None:
                        if document.id not in cache_checked:
                            chunks = cached_passages(document.id)
                        if chunks:
                            stored = _paper_from_row(row)
                            document = replace(document, metadata={**document.metadata, **stored.metadata})
                            cached = True
                if not cached:
                    try:
                        url, passages = get_arxiv_fulltext(resolved)
                        document = replace(document, metadata={**document.metadata, "fulltext_url": url})
                        chunks = split_passages(passages)
                    except FulltextError as error:
                        notes.append(str(error))

    state = "read_only"
    ingested_at = None
    vectorization_result = None
    if save_to_kb:
        state, ingested_at, ingest_notes, vectorization_result = _ingest_paper(
            options, store, document, chunks, cached, indexing,
        )
        notes.extend(ingest_notes)
    result = _read_result(document, chunks, query, state=state, notes=notes)
    if not chunks:
        emit_agent_event("paper_evidence_unavailable", identifier=document.series)
    if ingested_at:
        result["paper"]["ingested_at"] = ingested_at
    if vectorization_result is not None:
        result["vectorization"] = vectorization_result
    return result
