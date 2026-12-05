from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import Any
from urllib.error import HTTPError, URLError


_observer: ContextVar[Callable[[str, dict[str, Any]], None] | None] = ContextVar("agent_observer", default=None)


@contextmanager
def observe_agent(observer: Callable[[str, dict[str, Any]], None]) -> Iterator[None]:
    """Capture structured events while consuming an Agent turn in this context."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


def emit_agent_event(event: str, **details) -> None:
    if observer := _observer.get():
        observer(event, details)


def observing_agent() -> bool:
    return _observer.get() is not None


def tool_content_digest(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def http_error_kind(error: Exception) -> str:
    if isinstance(error, HTTPError):
        return "rate_limit" if error.code == 429 else "http_error"
    cause = error.reason if isinstance(error, URLError) else error
    return "timeout" if isinstance(cause, TimeoutError) else "connection_error"
