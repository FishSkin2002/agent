import json
from collections.abc import Iterator
from datetime import date
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

from ..config import ConfigError, RagConfig, read_env
from ..document import Passage
from ..llm import JsonObject
from ..observability import emit_agent_event, http_error_kind
from ..retry import RetryError, read_error_payload, retry_request, service_failure
from ..tools.retrieval import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from .chunking import CHUNKER_VERSION


_DENSE = EMBEDDING_MODEL
_TEXT = "lexical"
_CHUNK_FIELDS = ["paper", "version_id", "ordinal", "chunker_version", "heading", "locator", "text"]
_INDEXES = {
    _TEXT: {
        "type": "text", "tokenizer": "word", "lowercase": True, "scoring": True,
        "stemmer": {"type": "snowball", "language": "english"}, "stopwords": "english",
    },
    "paper_id": "keyword",
    "version_id": "keyword",
    "published_day": "integer",
}


class QdrantError(RetryError):
    """Qdrant 服务或正文集合不可用。"""


def _match(field: str, values: list[str]) -> JsonObject:
    return {"key": field, "match": {"any": values}}


def fulltext_filter(
    versions: list[str] | None = None, after: date | None = None, before: date | None = None,
) -> JsonObject:
    conditions = []
    if versions is not None:
        conditions.append(_match("version_id", versions))
    bounds = {}
    if after:
        bounds["gte"] = after.toordinal()
    if before:
        bounds["lte"] = before.toordinal()
    if bounds:
        conditions.append({"key": "published_day", "range": bounds})
    return {"must": conditions}


class QdrantFulltext:
    def __init__(self, options: RagConfig):
        self.url = f"{options.qdrant_url}/collections/{options.qdrant_collection}"
        self._collection = None

    def _request(
        self, method: str, path: str = "", body: JsonObject | None = None, *, allow_missing: bool = False,
    ):
        read = method == "GET" or (method == "POST" and path in {"/points/scroll", "/points/count", "/points/query", "/facet"})
        # Updating the same vector values on the same point IDs is idempotent.
        if read or (method == "PUT" and path == "/points/vectors?wait=true"):
            return retry_request(
                lambda: self._request_once(method, path, body, allow_missing=allow_missing), "qdrant",
            )
        try:
            return self._request_once(method, path, body, allow_missing=allow_missing)
        except QdrantError as error:
            emit_agent_event("service_error", service="qdrant", kind=error.kind, http_status=error.http_status)
            raise

    def _request_once(
        self, method: str, path: str, body: JsonObject | None, *, allow_missing: bool,
    ):
        try:
            key = read_env("QDRANT_API_KEY")
        except ConfigError as error:
            raise QdrantError(str(error)) from error
        request = Request(
            self.url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method=method,
        )
        if key:
            request.add_unredirected_header("api-key", key)
        try:
            emit_agent_event("retrieval_request", service="qdrant")
            with urlopen(request, timeout=8) as response:
                data = json.load(response)
        except HTTPError as error:
            if allow_missing and error.code == 404:
                error.close()
                return None
            hint = "请确认使用 Qdrant 1.20 或更新版本，并核对正文集合配置。" if error.code == 400 else ""
            raise service_failure(
                f"Qdrant 请求失败（HTTP {error.code}）。{hint}", read_error_payload(error),
                status=error.code, error_type=QdrantError,
            ) from None
        except (OSError, HTTPException, ValueError) as error:
            invalid = isinstance(error, ValueError)
            raise QdrantError(
                "无法访问 Qdrant，请检查服务地址和运行状态。", retryable=not invalid,
                kind="invalid_response" if invalid else http_error_kind(error),
            ) from error
        if not isinstance(data, dict) or data.get("status") != "ok" or "result" not in data:
            raise service_failure("Qdrant 返回了无效响应。", data, error_type=QdrantError)
        return data["result"]

    def exists(self) -> bool:
        if self._collection is None:
            self._collection = self._request("GET", allow_missing=True)
        return self._collection is not None

    def _ensure_schema(self) -> None:
        if not self.exists():
            try:
                self._request("PUT", body={
                    "vectors": {_DENSE: {"size": EMBEDDING_DIMENSIONS, "distance": "Cosine"}},
                })
            except QdrantError:
                if not self.exists():
                    raise
            if not self.exists():
                raise QdrantError("Qdrant 正文集合创建后暂不可读。")
        indexes = self._collection.get("payload_schema", {})
        for field, schema in _INDEXES.items():
            if field not in indexes:
                self._request("PUT", "/index?wait=true", {"field_name": field, "field_schema": schema})

    def save(self, paper: JsonObject, passages: list[Passage]) -> None:
        self._ensure_schema()
        published = paper["published_at"]
        day = date.fromisoformat(published[:10]).toordinal() if published else None
        points = []
        for ordinal, passage in enumerate(passages):
            identifier = f"{paper['id']}:{CHUNKER_VERSION}:{ordinal}"
            points.append({
                "id": str(uuid5(NAMESPACE_URL, identifier)),
                "vector": {},
                "payload": {
                    "paper": paper,
                    "paper_id": paper["series"],
                    "version_id": paper["id"],
                    "published_day": day,
                    "ordinal": ordinal,
                    "chunker_version": CHUNKER_VERSION,
                    "heading": passage.heading,
                    "locator": passage.locator,
                    "text": passage.text,
                    _TEXT: f"{passage.heading}\n{passage.text}",
                },
            })
        self._request("PUT", "/points?wait=true", {"points": points, "update_mode": "insert_only"})

    def _scroll(self, scope: JsonObject, fields: list[str]) -> Iterator[JsonObject]:
        body: JsonObject = {"filter": scope, "limit": 128, "with_payload": fields}
        while True:
            page = self._request("POST", "/points/scroll", body)
            yield from page["points"]
            if page["next_page_offset"] is None:
                break
            body["offset"] = page["next_page_offset"]

    def chunks(self, scope: JsonObject) -> list[JsonObject]:
        if not self.exists():
            return []
        hits = (point["payload"] for point in self._scroll(scope, _CHUNK_FIELDS))
        return sorted(hits, key=lambda hit: (hit["version_id"], hit["ordinal"]))

    def versions(self, paper_ids: list[str]) -> dict[str, int]:
        if not paper_ids or not self.exists():
            return {}
        result = self._request("POST", "/facet", {
            "key": "version_id", "exact": True, "limit": 1000,
            "filter": {"should": [_match("paper_id", paper_ids), _match("version_id", paper_ids)]},
        })
        return {hit["value"]: hit["count"] for hit in result["hits"]}

    def missing_vectors(self, version_id: str) -> Iterator[JsonObject]:
        scope = fulltext_filter([version_id])
        scope["must_not"] = [{"has_vector": _DENSE}]
        return self._scroll(scope, ["heading", "text"])

    def update_paper(self, paper: JsonObject) -> None:
        self._request("POST", "/points/payload?wait=true", {
            "payload": {"paper": paper}, "filter": fulltext_filter([paper["id"]]),
        })

    def save_vectors(self, points: list[JsonObject], vectors: list[list[float]]) -> None:
        if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
            raise QdrantError(f"正文向量必须为 {EMBEDDING_DIMENSIONS} 维。")
        self._request("PUT", "/points/vectors?wait=true", {"points": [
            {"id": point["id"], "vector": {_DENSE: vector}} for point, vector in zip(points, vectors, strict=True)
        ]})

    def has_vectors(self, scope: JsonObject) -> bool:
        scope = {"must": [*scope["must"], {"has_vector": _DENSE}]}
        result = self._request("POST", "/points/count", {"filter": scope, "exact": True})
        return bool(result["count"])

    def search(
        self, scope: JsonObject, lexical: list[str], vectors: list[list[float]], limit: int,
    ) -> list[JsonObject]:
        def leg(query, field: str) -> JsonObject:
            return {"query": query, "using": field, "limit": limit, "filter": scope}

        requests = [leg({"text": text}, _TEXT) for text in lexical]
        requests.extend(leg(vector, _DENSE) for vector in vectors)
        query = requests[0] if len(requests) == 1 else {
            "prefetch": requests, "query": {"fusion": "rrf"}, "limit": limit,
        }
        response = self._request("POST", "/points/query", {**query, "with_payload": _CHUNK_FIELDS})
        return [point["payload"] for point in response["points"]]
