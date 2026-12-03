import time
from http.client import HTTPException
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from ..config import ModelConfig, RetrievalOptions
from ..llm import JsonObject
from .retrieval import EmbeddingError, plan_search, rank_passages


API_URL = "https://export.arxiv.org/api/query"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}
SEARCH_ARXIV = "search_arxiv"
SORT_FIELDS = ("relevance", "submittedDate", "lastUpdatedDate")
MAX_RESULTS = 10
HYDE_CANDIDATES = 20
Paper = dict[str, str | list[str]]

ARXIV_TOOL = {
    "type": "function",
    "function": {
        "name": SEARCH_ARXIV,
        "description": (
            "在用户要求查找 arXiv 论文或了解相关研究时使用。"
            "返回论文标题、作者、首次提交日期、摘要和链接。"
            "根据返回的摘要整理结果，引用实际返回的论文链接，并明确说明无结果或检索失败。"
            "将主题写入 query，将用户指定的作者、分类、日期或必须匹配的标题写入 filters。"
            "如果结果中的 notes 提到检索降级，可在回答中简要说明。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        '使用英文关键词和 arXiv 检索语法表达主题，例如 all:"semantic search"。'
                    ),
                    "minLength": 1,
                    "maxLength": 1000,
                },
                "filters": {
                    "type": "string",
                    "description": (
                        "可选的 arXiv 筛选表达式，例如 cat:cs.IR AND au:Vaswani。"
                        "用于保留明确指定的作者、标题、分类、日期和排除条件。"
                    ),
                    "maxLength": 500,
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_RESULTS,
                    "default": 5,
                },
                "sort_by": {
                    "type": "string",
                    "enum": list(SORT_FIELDS),
                    "default": "relevance",
                    "description": "按相关性、首次提交日期或最后更新日期排序。",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

_request_lock = Lock()
_next_request_at = 0.0


class ArxivSearchError(Exception):
    """arXiv 请求失败或返回了无效数据。"""


def _fetch_atom(request: Request) -> bytes:
    global _next_request_at

    # arXiv 要求单连接，每次请求的开始时间至少间隔三秒。
    with _request_lock:
        delay = _next_request_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _next_request_at = time.monotonic() + 3
        try:
            with urlopen(request, timeout=20) as response:
                return response.read()
        except HTTPError as error:
            error.close()
            raise ArxivSearchError(f"arXiv 请求失败（HTTP {error.code}）。") from error
        except (OSError, HTTPException) as error:
            raise ArxivSearchError("连接 arXiv 失败或检索超时。") from error


def _text(element: ElementTree.Element, path: str) -> str:
    return " ".join(element.findtext(path, default="", namespaces=ATOM).split())


def _validate_search(query: str, max_results: int, sort_by: str, filters: str) -> None:
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000:
        raise ValueError("query 必须是 1 至 1000 个字符的检索式。")
    if type(max_results) is not int or not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results 必须是 1 至 {MAX_RESULTS} 的整数。")
    if sort_by not in SORT_FIELDS:
        raise ValueError("sort_by 必须是 relevance、submittedDate 或 lastUpdatedDate。")
    if not isinstance(filters, str) or len(filters) > 500:
        raise ValueError("filters 必须是至多 500 个字符的检索筛选式。")


def _with_filters(query: str, filters: str) -> str:
    return f"({query}) AND ({filters})" if filters else query


def _query_arxiv(query: str, count: int, sort_by: str) -> list[Paper]:
    params = urlencode({
        "search_query": query,
        "start": 0,
        "max_results": count,
        "sortBy": sort_by,
        "sortOrder": "descending",
    })
    request = Request(f"{API_URL}?{params}", headers={
        "Accept": "application/atom+xml",
        "User-Agent": "FishSkin2002-agent/1.0",
    })
    try:
        feed = ElementTree.fromstring(_fetch_atom(request))
    except ElementTree.ParseError as error:
        raise ArxivSearchError("arXiv 返回了无法解析的数据。") from error
    if feed.tag != f"{{{ATOM['atom']}}}feed":
        raise ArxivSearchError("arXiv 返回了非 Atom 响应。")

    papers = []
    for entry in feed.findall("atom:entry", ATOM):
        identifier = urlsplit(_text(entry, "atom:id"))
        if identifier.hostname != "arxiv.org" or not identifier.path.startswith("/abs/"):
            raise ArxivSearchError("arXiv 返回检索错误，请检查查询语法。")
        arxiv_id = identifier.path.removeprefix("/abs/")
        papers.append({
            "arxiv_id": arxiv_id,
            "title": _text(entry, "atom:title"),
            "authors": [_text(author, "atom:name") for author in entry.findall("atom:author", ATOM)],
            "submitted_date": _text(entry, "atom:published")[:10],
            "abstract": _text(entry, "atom:summary"),
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        })
    return papers


def search_arxiv(
    query: str, max_results: int = 5, sort_by: str = "relevance", filters: str = ""
) -> list[Paper]:
    _validate_search(query, max_results, sort_by, filters)
    return _query_arxiv(_with_filters(query.strip(), filters.strip()), max_results, sort_by)


def retrieve_arxiv(
    query: str,
    max_results: int = 5,
    sort_by: str = "relevance",
    filters: str = "",
    *,
    question: str,
    options: RetrievalOptions,
    model: ModelConfig = ModelConfig(),
) -> JsonObject:
    use_hyde = options.hyde and sort_by == "relevance"
    if not (options.rewrite or options.expand or use_hyde):
        return {"papers": search_arxiv(query, max_results, sort_by, filters)}

    _validate_search(query, max_results, sort_by, filters)
    query, filters = query.strip(), filters.strip()
    plan = plan_search(query, question, options, use_hyde=use_hyde, model=model)
    count = HYDE_CANDIDATES if plan.hypothetical_abstract else max_results
    papers = _query_arxiv(_with_filters(plan.query, filters), count, sort_by)
    if not papers and plan.query != query:
        papers = _query_arxiv(_with_filters(query, filters), count, sort_by)

    notes = [plan.note] if plan.note else []
    if plan.hypothetical_abstract and len(papers) > 1:
        passages = [f"{paper['title']}\n{paper['abstract']}" for paper in papers]
        try:
            order = rank_passages(plan.hypothetical_abstract, passages)
        except EmbeddingError as error:
            notes.append(f"{error} 已按 arXiv 检索顺序返回。")
        else:
            papers = [papers[index] for index in order]

    result: JsonObject = {"papers": papers[:max_results]}
    if notes:
        result["notes"] = notes
    return result
