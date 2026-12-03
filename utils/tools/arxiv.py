import time
from http.client import HTTPException
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree


API_URL = "https://export.arxiv.org/api/query"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}
SEARCH_ARXIV = "search_arxiv"
SORT_FIELDS = ("relevance", "submittedDate", "lastUpdatedDate")
MAX_RESULTS = 10

ARXIV_TOOL = {
    "type": "function",
    "function": {
        "name": SEARCH_ARXIV,
        "description": (
            "在用户要求查找 arXiv 论文或了解相关研究时使用。"
            "返回论文标题、作者、首次提交日期、摘要和链接。"
            "根据返回的摘要整理结果，引用实际返回的论文链接，并明确说明无结果或检索失败。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        '使用英文关键词和 arXiv 检索语法，例如 all:"semantic search" '
                        "AND cat:cs.IR。可用 ti:、au:、abs: 和 submittedDate 等字段。"
                    ),
                    "minLength": 1,
                    "maxLength": 1000,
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


def search_arxiv(
    query: str, max_results: int = 5, sort_by: str = "relevance"
) -> list[dict[str, str | list[str]]]:
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000:
        raise ValueError("query 必须是 1 至 1000 个字符的检索式。")
    if type(max_results) is not int or not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results 必须是 1 至 {MAX_RESULTS} 的整数。")
    if sort_by not in SORT_FIELDS:
        raise ValueError("sort_by 必须是 relevance、submittedDate 或 lastUpdatedDate。")

    params = urlencode({
        "search_query": query.strip(),
        "start": 0,
        "max_results": max_results,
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
