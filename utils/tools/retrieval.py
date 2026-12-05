import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from math import hypot, isfinite
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ..config import ConfigError, RetrievalOptions, read_env
from ..llm import JsonObject
from ..observability import emit_agent_event, http_error_kind, observing_agent


EMBEDDING_MODEL = "text-embedding-v4"
EMBEDDING_DIMENSIONS = 1024
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_BATCH_SIZE = 10  # text-embedding-v4 的同步请求上限


@dataclass(frozen=True)
class SearchPlan:
    query: str
    hypothetical_abstract: str = ""
    query_steps: tuple[str, ...] = ()


class EmbeddingError(Exception):
    """嵌入模型不可用或推理失败。"""


class RerankError(Exception):
    """重排模型不可用或推理失败。"""


def _can_rewrite(query: str) -> bool:
    unquoted = re.sub(r'"(?:\\.|[^"\\])*"', "", query)
    fields = re.findall(r"\b([a-z][a-z0-9_]*)\s*:", unquoted, re.IGNORECASE)
    return all(field.lower() in {"all", "abs"} for field in fields) and not re.search(
        r"\b(?:ANDNOT|NOT)\b", unquoted, re.IGNORECASE
    )


def _arxiv_phrase(term: str, field: str) -> str:
    return f'{field}:"{term}"'


def _clean_terms(terms: object) -> list[str]:
    if not isinstance(terms, list):
        return []
    phrases = []
    for term in terms[:4]:
        if isinstance(term, str):
            cleaned = " ".join(re.sub(r'["\\]', " ", term).split())
            if 0 < len(cleaned) <= 80:
                phrases.append(cleaned)
    return list(dict.fromkeys(phrases))


def _terms_query(terms: object, field: str, format_phrase: Callable[[str, str], str]) -> str:
    phrases = (format_phrase(phrase, field) for phrase in _clean_terms(terms))
    return " AND ".join(dict.fromkeys(filter(None, phrases)))


def _hypothetical_abstract(preparation: JsonObject) -> str:
    raw = preparation.get("hypothetical_abstract")
    return " ".join(raw[:1500].split()[:120]) if isinstance(raw, str) else ""


def build_search_plan(
    query: str,
    preparation: JsonObject,
    options: RetrievalOptions,
    *,
    use_hyde: bool,
    format_phrase: Callable[[str, str], str] = _arxiv_phrase,
) -> SearchPlan:
    """Build a Boolean search query from the arguments the model prepared."""
    abstract = _hypothetical_abstract(preparation) if use_hyde else ""
    if not _can_rewrite(query):
        emit_agent_event("search_plan", source="arxiv", base_query=query, hypothetical_abstract=abstract or None)
        return SearchPlan(query, abstract)

    steps = []
    primary = _terms_query(preparation.get("rewrite"), "all", format_phrase) if options.rewrite else ""
    if primary and primary != query:
        steps.append("rewrite")
    variants = [primary or query]

    alternatives = preparation.get("expand") if options.expand else None
    if isinstance(alternatives, list):
        variants.extend(_terms_query(terms, "all", format_phrase) for terms in alternatives[:3])
        variants = list(dict.fromkeys(filter(None, variants)))
        if len(variants) > 1:
            steps.append("expand")

    search_query = " OR ".join(f"({variant})" for variant in variants) if len(variants) > 1 else variants[0]
    if observing_agent():
        emit_agent_event(
            "search_plan", source="arxiv", base_query=query, rewrite_query=primary or None,
            expansion_terms=[_clean_terms(terms) for terms in alternatives[:3]] if isinstance(alternatives, list) else [],
            hypothetical_abstract=abstract or None,
        )
    return SearchPlan(search_query, abstract, tuple(steps))


def fulltext_queries(
    query: str, preparation: JsonObject, options: RetrievalOptions,
) -> tuple[list[str], str, list[str]]:
    variants = [query]
    steps = []
    if options.rewrite:
        rewrite = " ".join(_clean_terms(preparation.get("rewrite")))
        if rewrite and rewrite.casefold() != query.casefold():
            variants.append(rewrite)
            steps.append("rewrite")
    expansion_start = len(variants)
    expansions = preparation.get("expand")
    if options.expand and isinstance(expansions, list):
        base_count = len(variants)
        seen = {text.casefold() for text in variants}
        for terms in expansions[:3]:
            expansion = " ".join(_clean_terms(terms))
            if expansion and expansion.casefold() not in seen:
                variants.append(expansion)
                seen.add(expansion.casefold())
        if len(variants) > base_count:
            steps.append("expand")
    emit_agent_event(
        "search_plan", source="rag:paper_fulltext", base_query=query,
        rewrite_query=variants[1] if expansion_start > 1 else None, expansion_terms=variants[expansion_start:],
    )
    return variants, _hypothetical_abstract(preparation) if options.hyde else "", steps


def preparation_properties(options: RetrievalOptions, hyde_description: str) -> JsonObject:
    terms = {
        "type": "array", "minItems": 1, "maxItems": 4,
        "items": {"type": "string", "maxLength": 80},
    }
    properties = {}
    if options.rewrite:
        properties["rewrite"] = {
            **terms,
            "description": "把研究主题改写为 1 到 4 个精炼的英文关键词或短语。",
        }
    if options.expand:
        properties["expand"] = {
            "type": "array", "maxItems": 3, "items": terms,
            "description": "补充最多三组英文替代表述，使用同义词、缩写或领域术语，每组保留主题的核心概念。",
        }
    if options.hyde:
        properties["hypothetical_abstract"] = {
            "type": "string", "maxLength": 1500,
            "description": (
                "主题明确但语义表述较模糊时，生成最多 120 词的英文假设论文摘要。"
                "省略作者、引文、链接、实验数值和事实性结论。" + hyde_description
            ),
        }
    return properties


def _embedding_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    message = "DASHSCOPE_BASE_URL 必须是百炼的 HTTPS 兼容 API 地址。"
    try:
        parts = urlsplit(base_url)
        port = parts.port
    except ValueError as error:
        raise EmbeddingError(message) from error
    if (
        parts.scheme != "https" or not parts.hostname or port == 0
        or parts.username is not None or parts.query or parts.fragment
    ):
        raise EmbeddingError(message)
    return f"{base_url}/embeddings"


def _embed_batch(texts: list[str], url: str, api_key: str, *, timeout: float = 30) -> list[list[float]]:
    payload = {"model": EMBEDDING_MODEL, "input": texts, "encoding_format": "float"}
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    try:
        emit_agent_event("retrieval_request", service="dashscope_embedding")
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        error.close()
        emit_agent_event("service_error", service="dashscope_embedding", kind=http_error_kind(error), http_status=error.code)
        raise EmbeddingError(f"百炼嵌入请求失败（HTTP {error.code}）。") from error
    except (OSError, HTTPException, ValueError) as error:
        emit_agent_event("service_error", service="dashscope_embedding",
                         kind="invalid_response" if isinstance(error, ValueError) else http_error_kind(error))
        raise EmbeddingError("百炼嵌入请求失败或响应无法解析。") from error

    data = result.get("data") if isinstance(result, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        raise EmbeddingError("百炼返回的嵌入向量数量不正确。")

    vectors = {}
    for item in data:
        index = item.get("index") if isinstance(item, dict) else None
        if type(index) is not int or not 0 <= index < len(texts) or index in vectors:
            raise EmbeddingError("百炼返回的嵌入向量索引不正确。")
        vector = item.get("embedding")
        if not isinstance(vector, list) or not vector or not all(
            type(value) in (int, float) and isfinite(value) for value in vector
        ):
            raise EmbeddingError("百炼返回了无效的嵌入向量。")
        vectors[index] = vector
    return [vectors[index] for index in range(len(texts))]


def embed_texts(texts: list[str], *, timeout: float = 30) -> list[list[float]]:
    if not texts:
        return []
    try:
        api_key = read_env("DASHSCOPE_API_KEY")
        base_url = read_env("DASHSCOPE_BASE_URL") or DEFAULT_DASHSCOPE_BASE_URL
    except ConfigError as error:
        raise EmbeddingError(str(error)) from error
    if not api_key:
        raise EmbeddingError("请在环境变量或项目根目录的 .env 中配置 DASHSCOPE_API_KEY。")

    url = _embedding_url(base_url)
    vectors = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]
        vectors.extend(_embed_batch(batch, url, api_key, timeout=timeout))
    if any(len(vector) != len(vectors[0]) for vector in vectors):
        raise EmbeddingError("百炼返回的嵌入向量维度不一致。")
    return vectors


def rank_passages(hypothetical_abstract: str, passages: list[str]) -> list[int]:
    if not passages:
        return []
    reference, *candidates = embed_texts([hypothetical_abstract, *passages])
    reference_norm = hypot(*reference)

    def score(index: int) -> float:
        candidate = candidates[index]
        norm = reference_norm * hypot(*candidate)
        return sum(a * b for a, b in zip(reference, candidate)) / norm if norm else 0.0

    return sorted(range(len(passages)), key=score, reverse=True)


def rerank_passages(query: str, passages: list[str], limit: int, *, timeout: float = 8) -> list[int]:
    try:
        api_key = read_env("DASHSCOPE_API_KEY")
        base_url = read_env("DASHSCOPE_BASE_URL") or DEFAULT_DASHSCOPE_BASE_URL
        host = urlsplit(_embedding_url(base_url)).netloc
    except (ConfigError, EmbeddingError) as error:
        raise RerankError(str(error)) from error
    if not api_key:
        raise RerankError("请在环境变量或项目根目录的 .env 中配置 DASHSCOPE_API_KEY。")

    payload = {
        "model": "qwen3-rerank",
        "input": {"query": query, "documents": passages},
        "parameters": {"top_n": limit, "return_documents": False},
    }
    url = f"https://{host}/api/v1/services/rerank/text-rerank/text-rerank"
    request = Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    try:
        emit_agent_event("retrieval_request", service="dashscope_rerank")
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        error.close()
        emit_agent_event("service_error", service="dashscope_rerank", kind=http_error_kind(error), http_status=error.code)
        raise RerankError(f"百炼重排请求失败（HTTP {error.code}）。") from None
    except (OSError, HTTPException, ValueError) as error:
        emit_agent_event("service_error", service="dashscope_rerank",
                         kind="invalid_response" if isinstance(error, ValueError) else http_error_kind(error))
        raise RerankError("百炼重排请求失败或响应无法解析。") from error

    output = result.get("output") if isinstance(result, dict) else None
    rows = output.get("results") if isinstance(output, dict) else None
    if not isinstance(rows, list) or len(rows) != min(limit, len(passages)):
        raise RerankError("百炼返回的重排结果数量不正确。")
    order = [row.get("index") if isinstance(row, dict) else None for row in rows]
    if any(type(index) is not int or not 0 <= index < len(passages) for index in order) or len(set(order)) != len(order):
        raise RerankError("百炼返回了无效的重排索引。")
    return order
