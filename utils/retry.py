"""Shared retry schedule for recoverable tool and service failures."""

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from http.client import HTTPException
from typing import TypeVar
from urllib.error import HTTPError

from .observability import emit_agent_event


ATTEMPTS_PER_BATCH = 3
BATCH_DELAYS = (0, 60, 300)
MAX_ATTEMPTS = ATTEMPTS_PER_BATCH * len(BATCH_DELAYS)
RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
T = TypeVar("T")
_notice: ContextVar[Callable[[str], None] | None] = ContextVar("retry_notice", default=None)


class RetryError(Exception):
    def __init__(
        self, message: str, *, retryable: bool = False, kind: str = "other", http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind
        self.http_status = http_status


@contextmanager
def retry_notices(notify: Callable[[str], None]) -> Iterator[None]:
    token = _notice.set(notify)
    try:
        yield
    finally:
        _notice.reset(token)


def report_retry_wait(message: str) -> None:
    if notify := _notice.get():
        notify(message)


def read_error_payload(error: HTTPError) -> object:
    try:
        return json.loads(error.read(8192))
    except (OSError, HTTPException, ValueError):
        return None
    finally:
        error.close()


def service_failure(message: str, payload: object, *, status: int | None = None,
                    error_type: type[RetryError] = RetryError) -> RetryError:
    fields = payload if isinstance(payload, dict) else {}
    detail = fields.get("error") or fields.get("status") or fields
    nested = detail if isinstance(detail, dict) else {}
    description = " ".join(str(value).casefold() for value in (
        fields.get("code"), nested.get("code"), nested.get("type"),
        nested.get("message"), nested.get("error"), fields.get("message"), detail if isinstance(detail, str) else "",
    ) if value is not None)
    if status in {401, 402, 404, 413, 422} or any(part in description for part in (
        "insufficient balance", "insufficient_balance", "payment required", "invalid api key", "invalid_api_key",
        "invalid credentials", "permission denied", "access denied", "not authorized", "commoditynotpurchased",
        "billoverdue", "budgetlimitexceeded",
    )):
        kind, retryable = "http_error" if status is not None else "service_error", False
    elif any(part in description for part in (
        "throttling.allocationquota", "insufficient_quota", "quota exceeded", "quota exhausted",
        "run out of searches", "daily quota", "monthly quota", "search credits", "配额耗尽", "配额已耗尽", "超过配额",
    )):
        kind, retryable = "quota", True
    elif status == 503 or any(part in description for part in (
        "serviceoverloaded", "serviceunavailable", "service_unavailable", "server is overloaded",
        "service overloaded", "server busy", "server is busy", "service busy", "temporarily unavailable",
        "maintenance in progress", "try again later", "temporarily locked", "resource busy", "resource is busy",
        "database is locked", "服务繁忙", "稍后重试",
    )):
        kind, retryable = "service_busy", True
    elif status == 429 or any(part in description for part in (
        "rate limit", "rate_limit", "ratelimit", "too many requests", "throttling", "concurrency limit",
        "resourceexhausted", "limit_requests", "限流", "并发限制",
    )):
        kind, retryable = "rate_limit", True
    elif status in {408, 504}:
        kind, retryable = "timeout", True
    else:
        kind, retryable = ("http_error" if status is not None else "service_error"), status in RETRYABLE_HTTP_STATUSES
    return error_type(message, retryable=retryable, kind=kind, http_status=status)


class RetrySchedule:
    def __init__(self, source: str, *, scope: str) -> None:
        self.source = source
        self.scope = scope
        self.attempts = 0

    def start_attempt(self) -> None:
        self.attempts += 1
        if self.attempts > 1:
            emit_agent_event("search_retry" if self.scope == "tool" else "request_retry",
                             service=self.source, scope=self.scope, attempt=self.attempts)

    def after_failure(self, error: RetryError) -> int | None:
        emit_agent_event(
            "search_error" if self.scope == "tool" else "service_error",
            service=self.source, scope=self.scope, kind=error.kind, retryable=error.retryable,
            http_status=error.http_status,
        )
        if not error.retryable:
            return None
        if self.attempts == MAX_ATTEMPTS:
            if self.scope != "tool":
                emit_agent_event("request_retries_exhausted", service=self.source, scope=self.scope)
            return None
        batch, offset = divmod(self.attempts, ATTEMPTS_PER_BATCH)
        return BATCH_DELAYS[batch] if not offset else 0

    def notice(self, seconds: int) -> str:
        return f"{self.source} 连续请求失败，等待 {seconds // 60} 分钟后再试。"

    def wait(self, seconds: int) -> None:
        start = time.monotonic()
        time.sleep(seconds)
        emit_agent_event("retry_wait", service=self.source, scope=self.scope, seconds=time.monotonic() - start,
                         scheduled_seconds=seconds)


def retry_request(run: Callable[[], T], service: str) -> T:
    schedule = RetrySchedule(service, scope="request")
    while True:
        schedule.start_attempt()
        try:
            return run()
        except RetryError as error:
            delay = schedule.after_failure(error)
            if delay is None:
                raise
            if delay:
                report_retry_wait(schedule.notice(delay))
                schedule.wait(delay)
