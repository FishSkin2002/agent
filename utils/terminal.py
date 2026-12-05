import os
import re
import sys
import traceback
from collections.abc import Callable, Iterator
from io import StringIO
from typing import NoReturn

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import SegmentLines
from rich.text import Text

from .agent import Activity
from .retry import retry_notices


ARXIV_FIELD_LABELS = {
    "all": "全部",
    "cat": "学科",
    "ti": "标题",
    "au": "作者",
    "abs": "摘要",
    "co": "备注",
    "jr": "期刊出处",
    "rn": "报告编号",
    "id": "论文编号",
    "submitteddate": "提交日期",
}
ARXIV_OPERATOR_LABELS = {"AND": "    ", "OR": " 或 ", "ANDNOT": " 排除 "}
ARXIV_QUERY_TOKEN = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r'|\b(?P<field>[a-z]+)\s*:'
    r'|(?:\s+|(?<=\)))(?P<operator>ANDNOT|AND|OR)(?=[\s(])\s*'
    r'|(?P<grouping>\(\s*|\s*\))',
    re.IGNORECASE,
)


def run_cli(main: Callable[[], int]) -> NoReturn:
    """Run the CLI and exit after its resources have been closed."""
    try:
        status = main()
    except KeyboardInterrupt:
        status = 130
    except Exception:
        traceback.print_exc()
        status = 1
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        # The executor shutdown hook would wait for running network requests and retry sleeps.
        os._exit(status)


def print_message_header(role: str, *, context: tuple[int | None, int | None] | None = None) -> None:
    console = Console()
    background = "bright_magenta" if role == "智能体" else "bright_cyan"
    console.print()
    header = Text()
    header.append(f" {role} ", style=f"bold black on {background}")
    if context is not None:
        used, limit = context
        percent = f"{used / limit:.0%} " if used is not None and limit is not None and limit > 0 else ""
        used_text, limit_text = (f"{value:,}" if value is not None else "未知" for value in context)
        header.append(f"  当前上下文占用 {percent}{used_text} / {limit_text} tokens", style="dim")
    console.print(header)


def _print_text(chunks: Iterator[str | Activity]) -> str:
    parts = []
    diagnostics = Console(stderr=True)
    try:
        for chunk in chunks:
            if isinstance(chunk, str):
                print(chunk, end="", flush=True)
                parts.append(chunk)
            elif chunk.kind == "query":
                diagnostics.print(_query_text(chunk.text))
            elif chunk.kind in {"retry", "background"}:
                diagnostics.print(Text(chunk.text, style="dim"))
            elif chunk.kind == "tool" and "（读取" in chunk.text:
                diagnostics.print(Text(f"调用工具 · {chunk.text}", style="dim"))
    finally:
        if parts:
            print(flush=True)
    return "".join(parts)


def _localize_query_token(token: re.Match[str]) -> str:
    field = token["field"]
    if field and (label := ARXIV_FIELD_LABELS.get(field.lower())):
        return f"{label}："
    if operator := token["operator"]:
        return ARXIV_OPERATOR_LABELS[operator.upper()]
    if token["grouping"]:
        return ""
    return token[0]


def _query_text(query: str) -> Text:
    localized = ARXIV_QUERY_TOKEN.sub(_localize_query_token, query)
    printable = "".join(char if char.isprintable() else repr(char)[1:-1] for char in localized)
    return Text(f"检索式 · {printable}", style="dim")


class _ReplyDisplay:
    def __init__(self) -> None:
        self.reply = StringIO()
        self.blocks: list[tuple[str, StringIO]] = []

    def add(self, chunk: str | Activity) -> None:
        if isinstance(chunk, str):
            self.reply.write(chunk)
            kind, text = "reply", chunk
        else:
            kind, text = chunk.kind, chunk.text

        if kind in {"tool", "query", "retry", "background"} or not self.blocks or self.blocks[-1][0] != kind:
            self.blocks.append((kind, StringIO()))
        self.blocks[-1][1].write(text)

    def render(self) -> Group:
        items = []
        for kind, content in self.blocks:
            text = content.getvalue()
            if kind == "reply":
                if text.strip():
                    if items:
                        items.append(Text())
                    items.append(Markdown(text))
            elif kind == "tool":
                items.append(Text(f"调用工具 · {text}", style="dim", no_wrap=True, overflow="ellipsis"))
            elif kind == "query":
                items.append(_query_text(text))
            elif kind in {"retry", "background"}:
                items.append(Text(text, style="dim"))
            elif thought := text.strip("\r\n"):
                label = "思考" if kind == "reasoning" else "思路"
                items.append(Text(f"{label}\n{thought}", style="dim"))
        return Group(*items)


def print_reply(chunks: Iterator[str | Activity]) -> str:
    console = Console()
    with retry_notices(lambda message: console.print(Text(message, style="dim"))):
        return _print_reply(chunks, console)


def _print_reply(chunks: Iterator[str | Activity], console: Console) -> str:
    if not sys.stdout.isatty() or not console.is_interactive:
        return _print_text(chunks)

    first = next(chunks, None)
    if first is None:
        return ""

    display = _ReplyDisplay()
    display.add(first)

    def preview() -> SegmentLines:
        lines = console.render_lines(display.render(), pad=False)
        height = max(1, console.height - 1)
        return SegmentLines(lines[-height:], new_lines=True)

    try:
        with Live(
            console=console,
            get_renderable=preview,
            refresh_per_second=8,
            transient=True,
            redirect_stdout=False,
            redirect_stderr=False,
        ) as live:
            for chunk in chunks:
                display.add(chunk)
                if isinstance(chunk, Activity) and chunk.kind in {"query", "retry", "background"}:
                    live.refresh()
    finally:
        console.print(display.render())

    return display.reply.getvalue()
