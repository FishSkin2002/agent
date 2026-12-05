import time
from collections.abc import Generator
from copy import deepcopy
from http.client import HTTPException
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from ..config import RetrievalOptions
from ..llm import JsonObject
from ..observability import emit_agent_event, http_error_kind, observing_agent
from .retrieval import EmbeddingError, build_search_plan, preparation_properties, rank_passages
from .search import RETRYABLE_HTTP_STATUSES, SEARCH_RETRY_INSTRUCTION, SearchError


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
            "使用免费的 arXiv API，可能因网络问题或调用限制失败。"
            f"{SEARCH_RETRY_INSTRUCTION}"
            "先根据候选的标题和摘要判断能否回答用户的问题。"
            "结果不足且仍可调用工具时，调整检索式再查，保留用户明确指定的筛选条件。"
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
                    "default": MAX_RESULTS,
                    "description": "返回的论文数，默认取前 10 篇。用户明确要求更少时可降低。",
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


def arxiv_tool(options: RetrievalOptions) -> JsonObject:
    """Expose the enabled retrieval instructions before the model prepares a tool call."""
    properties = preparation_properties(
        options, "仅在按相关性排序时提供，使用假设摘要的向量对 arXiv 召回结果重排。",
    )
    if not properties:
        return ARXIV_TOOL

    tool = deepcopy(ARXIV_TOOL)
    function = tool["function"]
    function["description"] += (
        "在生成工具调用参数前，按 preparation 中提供的字段说明准备检索。"
        "保留基础检索式 query。缺少可检索的主题时，先询问用户。"
        "retrieval_steps 列出本次结果实际采用的检索步骤。"
    )
    function["parameters"]["properties"]["preparation"] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    return tool


_request_lock = Lock()
_next_request_at = 0.0


class ArxivSearchError(SearchError):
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
            emit_agent_event("retrieval_request", service="arxiv_metadata")
            with urlopen(request, timeout=20) as response:
                return response.read()
        except HTTPError as error:
            error.close()
            message = f"arXiv 请求失败（HTTP {error.code}）。"
            if error.code == 429:
                message += "已达到服务调用限制。"
            raise ArxivSearchError(
                message, retryable=error.code in RETRYABLE_HTTP_STATUSES,
                kind=http_error_kind(error), http_status=error.code,
            ) from error
        except (OSError, HTTPException) as error:
            raise ArxivSearchError(
                "连接 arXiv 失败或检索超时。", retryable=True, kind=http_error_kind(error),
            ) from error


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
    emit_agent_event("search_query", source="arxiv", query=query, limit=count, sort_by=sort_by)
    papers = _fetch_papers({
        "search_query": query,
        "start": 0,
        "max_results": count,
        "sortBy": sort_by,
        "sortOrder": "descending",
    })
    if observing_agent():
        emit_agent_event("search_candidates", source="arxiv", candidates=[p["arxiv_id"] for p in papers],
                         raw_count=len(papers))
    return papers


def lookup_arxiv_paper(arxiv_id: str) -> Paper | None:
    papers = _fetch_papers({"id_list": arxiv_id, "max_results": 1}, include_dates=True)
    return papers[0] if papers else None


def _fetch_papers(params: dict[str, int | str], *, include_dates: bool = False) -> list[Paper]:
    request = Request(f"{API_URL}?{urlencode(params)}", headers={
        "Accept": "application/atom+xml",
        "User-Agent": "FishSkin2002-agent/1.0",
    })
    try:
        feed = ElementTree.fromstring(_fetch_atom(request))
    except ElementTree.ParseError as error:
        raise ArxivSearchError("arXiv 返回了无法解析的数据。", kind="invalid_response") from error
    if feed.tag != f"{{{ATOM['atom']}}}feed":
        raise ArxivSearchError("arXiv 返回了非 Atom 响应。", kind="invalid_response")

    papers = []
    for entry in feed.findall("atom:entry", ATOM):
        identifier = urlsplit(_text(entry, "atom:id"))
        if identifier.hostname != "arxiv.org" or not identifier.path.startswith("/abs/"):
            raise ArxivSearchError("arXiv 返回检索错误，请检查查询语法。", kind="invalid_response")
        arxiv_id = identifier.path.removeprefix("/abs/")
        paper = {
            "arxiv_id": arxiv_id,
            "title": _text(entry, "atom:title"),
            "authors": [_text(author, "atom:name") for author in entry.findall("atom:author", ATOM)],
            "submitted_date": _text(entry, "atom:published")[:10],
            "abstract": _text(entry, "atom:summary"),
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        }
        if include_dates:
            paper["published_at"] = _text(entry, "atom:published")
            paper["source_updated_at"] = _text(entry, "atom:updated")
            paper["categories"] = [item.attrib["term"] for item in entry.findall("atom:category", ATOM)
                                   if item.attrib.get("term")]
        papers.append(paper)
    return papers


def search_arxiv(
    query: str, max_results: int = MAX_RESULTS, sort_by: str = "relevance", filters: str = ""
) -> list[Paper]:
    return retrieve_arxiv(query, max_results, sort_by, filters, options=RetrievalOptions())["papers"]


def retrieve_arxiv(
    query: str,
    max_results: int = MAX_RESULTS,
    sort_by: str = "relevance",
    filters: str = "",
    *,
    options: RetrievalOptions,
    preparation: JsonObject | None = None,
) -> JsonObject:
    search = iter_arxiv_search(query, max_results, sort_by, filters, options=options, preparation=preparation)
    try:
        while True:
            next(search)
    except StopIteration as completed:
        return completed.value


def _request_papers(query: str, count: int, sort_by: str) -> Generator[str, None, list[Paper]]:
    yield query
    return _query_arxiv(query, count, sort_by)


def iter_arxiv_search(
    query: str,
    max_results: int = MAX_RESULTS,
    sort_by: str = "relevance",
    filters: str = "",
    *,
    options: RetrievalOptions,
    preparation: JsonObject | None = None,
) -> Generator[str, None, JsonObject]:
    """Yield each outgoing arXiv query before issuing its request."""
    _validate_search(query, max_results, sort_by, filters)
    query, filters = query.strip(), filters.strip()
    if not (options.rewrite or options.expand or options.hyde):
        emit_agent_event("search_plan", source="arxiv", base_query=query)
        emit_agent_event("rerank", source="arxiv", method="hyde", status="disabled")
        papers = yield from _request_papers(_with_filters(query, filters), max_results, sort_by)
        return {"papers": papers}

    if preparation is not None and not isinstance(preparation, dict):
        raise ValueError("preparation 必须是 JSON 对象。")
    use_hyde = options.hyde and sort_by == "relevance"
    emit_agent_event("rerank_setup", source="arxiv", method="hyde", enabled=options.hyde, applicable=use_hyde)
    plan = build_search_plan(
        query, preparation or {}, options, use_hyde=use_hyde,
    )
    count = HYDE_CANDIDATES if use_hyde else max_results
    papers = yield from _request_papers(_with_filters(plan.query, filters), count, sort_by)
    steps = list(plan.query_steps)
    if not papers and plan.query != query:
        papers = yield from _request_papers(_with_filters(query, filters), count, sort_by)
        steps.clear()

    notes = []
    pre_rerank = [paper["arxiv_id"] for paper in papers] if use_hyde and observing_agent() else None
    rerank_status = "disabled" if not options.hyde else "inapplicable"
    if use_hyde:
        rerank_status = "missing_hypothesis" if not plan.hypothetical_abstract else "insufficient_candidates"
    if plan.hypothetical_abstract and len(papers) > 1:
        passages = [f"{paper['title']}\n{paper['abstract']}" for paper in papers]
        try:
            order = rank_passages(plan.hypothetical_abstract, passages)
        except EmbeddingError as error:
            rerank_status = "failed"
            notes.append(f"{error} 已按 arXiv 检索顺序返回。")
        else:
            papers = [papers[index] for index in order]
            rerank_status = "applied"
            steps.append("hyde_rerank")

    if observing_agent():
        emit_agent_event(
            "rerank", source="arxiv", method="hyde", status=rerank_status, before=pre_rerank,
            after=[p["arxiv_id"] for p in papers] if rerank_status == "applied" else None,
            return_limit=max_results,
        )
    result: JsonObject = {"papers": papers[:max_results], "retrieval_steps": steps}
    if notes:
        result["notes"] = notes
    return result
