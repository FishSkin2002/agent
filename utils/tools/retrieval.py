import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import hypot
from pathlib import Path

from ..config import RetrievalOptions
from ..llm import JsonObject


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_CACHE_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass(frozen=True)
class SearchPlan:
    query: str
    hypothetical_abstract: str = ""
    query_steps: tuple[str, ...] = ()


class EmbeddingError(Exception):
    """HyDE 嵌入模型不可用或推理失败。"""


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

    abstract_query = _terms_query(preparation.get("hypothetical_terms"), "abs", format_phrase) if abstract else ""
    if abstract_query and abstract_query not in variants:
        variants.append(abstract_query)
        steps.append("hypothetical_terms")

    search_query = " OR ".join(f"({variant})" for variant in variants) if len(variants) > 1 else variants[0]
    return SearchPlan(search_query, abstract, tuple(steps))


@lru_cache(maxsize=1)
def _embedding_model():
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise EmbeddingError(
            "HyDE 需要 FastEmbed，请运行 python -m pip install -r requirements.txt。"
        ) from error
    return TextEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_dir=str(EMBEDDING_CACHE_DIR),
        providers=["CPUExecutionProvider"],
    )


def rank_passages(hypothetical_abstract: str, passages: list[str]) -> list[int]:
    try:
        vectors = list(_embedding_model().embed([hypothetical_abstract, *passages]))
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError("HyDE 本地模型加载或推理失败。") from error

    if len(vectors) != len(passages) + 1:
        raise EmbeddingError("HyDE 返回的向量数量不正确。")
    reference, *candidates = vectors
    reference_norm = hypot(*reference)

    def score(index: int) -> float:
        candidate = candidates[index]
        norm = reference_norm * hypot(*candidate)
        return sum(a * b for a, b in zip(reference, candidate)) / norm if norm else 0.0

    return sorted(range(len(passages)), key=score, reverse=True)
