from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .llm import JsonObject


_observer: ContextVar[Callable[[str, JsonObject], None] | None] = ContextVar("agent_observer", default=None)


@contextmanager
def observe_agent(observer: Callable[[str, JsonObject], None]) -> Iterator[None]:
    """Capture structured events while consuming an Agent turn in this context."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


def emit_agent_event(event: str, **details) -> None:
    if observer := _observer.get():
        observer(event, details)
