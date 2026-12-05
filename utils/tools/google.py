import json
from collections.abc import Callable
from datetime import date, datetime
from functools import partial
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..config import ConfigError, RagConfig, read_env
from ..llm import JsonObject
from ..observability import emit_agent_event, http_error_kind, observing_agent
from .current_time import utc_now
from .search import RETRYABLE_HTTP_STATUSES, SEARCH_RETRY_INSTRUCTION, SearchError


SEARCH_GOOGLE = "search_google"
SERPAPI_URL = "https://serpapi.com/search"
RESPONSE_LIMIT = 2 * 1024 * 1024
PERIODS = {"day": "d", "week": "w", "month": "m", "year": "y"}


class GoogleSearchError(SearchError):
    """SerpApi is unconfigured or the search could not complete."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def parse_date(value: str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        except ValueError:
            pass
    raise ValueError("日期必须为有效的 YYYY-MM-DD。")


def _request_google(params: dict[str, str]) -> JsonObject:
    try:
        api_key = read_env("SERPAPI_API_KEY")
    except ConfigError as error:
        raise GoogleSearchError(str(error), kind="configuration_error") from error
    if not api_key:
        raise GoogleSearchError("请在环境变量或项目根目录的 .env 中配置 SERPAPI_API_KEY。", kind="configuration_error")
    url = f"{SERPAPI_URL}?{urlencode({**params, 'api_key': api_key})}"
    request = Request(url, headers={"Accept": "application/json"})
    try:
        emit_agent_event("search_query", source="google", query=params["q"], parameters=params)
        emit_agent_event("retrieval_request", service="serpapi")
        with build_opener(_NoRedirect()).open(request, timeout=15) as response:
            raw = response.read(RESPONSE_LIMIT + 1)
        if len(raw) > RESPONSE_LIMIT:
            raise GoogleSearchError("SerpApi 响应超过大小上限。", kind="invalid_response")
        payload = json.loads(raw)
    except HTTPError as error:
        error.close()
        message = f"SerpApi 请求失败（HTTP {error.code}）。"
        if error.code == 429:
            message += "已达到调用限制或账户搜索配额。"
        raise GoogleSearchError(
            message, retryable=error.code in RETRYABLE_HTTP_STATUSES, kind=http_error_kind(error), http_status=error.code,
        ) from None
    except (HTTPException, OSError) as error:
        raise GoogleSearchError(
            "连接 SerpApi 失败或搜索超时。", retryable=True, kind=http_error_kind(error),
        ) from None
    except ValueError:
        raise GoogleSearchError("SerpApi 返回了无效响应。", kind="invalid_response") from None
    if not isinstance(payload, dict) or payload.get("error"):
        detail = str(payload.get("error", "")).casefold() if isinstance(payload, dict) else ""
        kind = "quota" if any(s in detail for s in ("quota", "run out of searches", "search credits")) else (
            "rate_limit" if "rate limit" in detail else "service_error"
        )
        raise GoogleSearchError("SerpApi 未完成搜索，请检查服务配置或配额。", kind=kind)
    return payload


def _field(row: JsonObject, field: str, limit: int) -> str:
    value = row.get(field)
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _parse_date_label(value: str) -> str | None:
    for pattern in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y"):
        try:
            return datetime.strptime(value, pattern).date().isoformat()
        except ValueError:
            continue
    return None


def _result(row: object) -> JsonObject | None:
    if not isinstance(row, dict):
        return None
    link = row.get("link")
    title = _field(row, "title", 300)
    if not title or not isinstance(link, str) or not 1 <= len(link) <= 2048:
        return None
    if any(char.isspace() or ord(char) < 32 for char in link):
        return None
    try:
        parts = urlsplit(link)
    except ValueError:
        return None
    if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username is not None:
        return None
    published = _field(row, "date", 80)
    source = row.get("source")
    if isinstance(source, dict):
        source = source.get("name")
    return {
        "title": title,
        "url": link,
        "snippet": _field(row, "snippet", 1000),
        "source": source[:120] if isinstance(source, str) else parts.hostname,
        "date_text": published or None,
        "published_at": _parse_date_label(published),
    }


def search_google(
    query: str,
    *,
    news: bool = False,
    period: str = "any",
    published_after: str | None = None,
    published_before: str | None = None,
    refresh: bool = False,
    max_results: int = 5,
) -> JsonObject:
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 400:
        raise ValueError("query 必须为 1 至 400 个字符。")
    if type(news) is not bool or type(refresh) is not bool:
        raise ValueError("news 和 refresh 必须是布尔值。")
    if not isinstance(period, str) or period not in {"any", *PERIODS}:
        raise ValueError("period 仅支持 any、day、week、month、year。")
    if type(max_results) is not int or not 1 <= max_results <= 10:
        raise ValueError("max_results 必须为 1 至 10 的整数。")
    after, before = parse_date(published_after), parse_date(published_before)
    if after and before and after > before:
        raise ValueError("起始日期必须早于或等于截止日期。")
    if period != "any" and (after or before):
        raise ValueError("period 和指定日期范围请选择其一。")

    params = {"engine": "google", "q": query.strip(), "hl": "zh-cn"}
    emit_agent_event("search_plan", source="google", base_query=params["q"])
    if news:
        params["tbm"] = "nws"
    if refresh or period != "any" or after or before:
        params["no_cache"] = "true"
    if period != "any":
        params["tbs"] = f"qdr:{PERIODS[period]}"
    if after or before:
        params["tbs"] = "cdr:1"
        if after:
            params["tbs"] += f",cd_min:{after:%m/%d/%Y}"
        if before:
            params["tbs"] += f",cd_max:{before:%m/%d/%Y}"

    payload = _request_google(params)
    rows = payload.get("news_results" if news else "organic_results", [])
    if not isinstance(rows, list):
        raise GoogleSearchError("SerpApi 返回了无效的搜索结果。", kind="invalid_response")
    if observing_agent():
        links = [row.get("link") if isinstance(row, dict) else None for row in rows]
        emit_agent_event("search_candidates", source="google", raw_count=len(rows),
                         candidates=[link if isinstance(link, str) else None for link in links])
    results = []
    seen = set()
    for row in rows:
        result = _result(row)
        if result is None or result["url"] in seen:
            continue
        published = result["published_at"]
        if published and ((after and published < after.isoformat()) or (before and published > before.isoformat())):
            continue
        results.append(result)
        seen.add(result["url"])
        if len(results) == max_results:
            break
    return {
        "source": "serpapi_google",
        "evidence_type": "search_snippet",
        "status": "ok" if results else "no_match",
        "searched_at": utc_now().isoformat(timespec="seconds"),
        "results": results,
    }


def google_tool(options: RagConfig) -> tuple[JsonObject, Callable[..., JsonObject]]:
    description = (
        "在线查找通用知识、新闻或复核本地资料。只发送公开检索词。结果为 Google 搜索摘要，"
        "引用实际返回的链接，区分搜索摘要和原文。日期缺失时说明无法核实发布日期。"
        "使用 SerpApi 的免费额度，可能因网络问题或调用限制失败。"
        f"{SEARCH_RETRY_INSTRUCTION}"
    )
    properties: JsonObject = {
        "query": {"type": "string", "maxLength": 400},
        "news": {"type": "boolean", "description": "true 时使用 Google 新闻搜索。"},
        "published_after": {"type": "string", "description": "起始日期 YYYY-MM-DD，含当天。"},
        "published_before": {"type": "string", "description": "截止日期 YYYY-MM-DD，含当天。"},
        "period": {"type": "string", "enum": ["any", *PERIODS]},
        "refresh": {"type": "boolean", "description": "需要核验最新资料时绕过服务缓存。"},
        "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
    }
    handler: Callable[..., JsonObject] = search_google
    if options.enabled and options.general:
        from ..rag.service import google_knowledge

        properties["save_to_kb"] = {
            "type": "boolean",
            "description": "用户希望长期保存时设为 true。省略时仅搜索。",
        }
        handler = partial(google_knowledge, options=options)

    return {
        "type": "function",
        "function": {
            "name": SEARCH_GOOGLE,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }, handler
