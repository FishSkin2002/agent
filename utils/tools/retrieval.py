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


EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBEDDING_BATCH_SIZE = 10  # text-embedding-v4 的同步请求上限


@dataclass(frozen=True)
class SearchPlan:
    query: str
    hypothetical_abstract: str = ""
    query_steps: tuple[str, ...] = ()


class EmbeddingError(Exception):
    """嵌入模型不可用或推理失败。"""


def _can_rewrite(query: str) -> bool:
    unquoted = re.sub(r'"(?:\\.|[^"\\])*"', "", query)
    fields = re.findall(r"\b([a-z][a-z0-9_]*)\s*:", unquoted, re.IGNORECASE)
    return all(field.lower() in {"all", "abs"} for field in fields) and not re.search(
        r"\b(?:ANDNOT|NOT)\b", unquoted, re.IGNORECASE
    )


def _arxiv_phrase(term: str, field: str) -> str:
    return f'{field}:"{term}"'


def _terms_query(terms: object, field: str, format_phrase: Callable[[str, str], str]) -> str:
    if not isinstance(terms, list):
        return ""
    phrases = []
    for term in terms[:4]:
        if isinstance(term, str):
            cleaned = " ".join(re.sub(r'["\\]', " ", term).split())
            if 0 < len(cleaned) <= 80:
                phrases.append(format_phrase(cleaned, field))
    return " AND ".join(dict.fromkeys(filter(None, phrases)))


def build_search_plan(
    query: str,
    preparation: JsonObject,
    options: RetrievalOptions,
    *,
    use_hyde: bool,
    format_phrase: Callable[[str, str], str] = _arxiv_phrase,
) -> SearchPlan:
    """Build a Boolean search query from the arguments the model prepared."""
    raw_abstract = preparation.get("hypothetical_abstract") if use_hyde else None
    abstract = " ".join(raw_abstract[:1500].split()[:120]) if isinstance(raw_abstract, str) else ""
    if not _can_rewrite(query):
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
    return SearchPlan(search_query, abstract, tuple(steps))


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
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        error.close()
        raise EmbeddingError(f"百炼嵌入请求失败（HTTP {error.code}）。") from error
    except (OSError, HTTPException, ValueError) as error:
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
