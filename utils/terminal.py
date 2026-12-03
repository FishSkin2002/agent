import sys
from collections.abc import Iterator
from io import StringIO

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import SegmentLines
from rich.text import Text

from .agent import Activity


THOUGHT_PREVIEW_CHARS = 160


def print_message_header(role: str) -> None:
    console = Console()
    background = "bright_magenta" if role == "智能体" else "bright_cyan"
    console.print()
    console.print(Text(f" {role} ", style=f"bold black on {background}"))


def _print_text(chunks: Iterator[str | Activity]) -> str:
    parts = []
    try:
        for chunk in chunks:
            if isinstance(chunk, str):
                print(chunk, end="", flush=True)
                parts.append(chunk)
    finally:
        if parts:
            print(flush=True)
    return "".join(parts)


class _ReplyDisplay:
    def __init__(self) -> None:
        self.reply = StringIO()
        self.thought: tuple[str, str] = ("", "")
        self.tools: list[str] = []

    def add(self, chunk: str | Activity) -> None:
        if isinstance(chunk, str):
            self.reply.write(chunk)
        elif chunk.kind == "tool":
            self.tools.append(chunk.text)
        else:
            label, text = self.thought
            next_label = "思考" if chunk.kind == "reasoning" else "思路"
            if next_label != label:
                text = ""
            self.thought = (next_label, (text + chunk.text)[-THOUGHT_PREVIEW_CHARS:])

    def render(self) -> Group:
        label, thought = self.thought
        items = []
        if preview := " ".join(thought.split()):
            items.append(Text(f"{label} · {preview}", style="dim", no_wrap=True, overflow="ellipsis"))
        for tool in self.tools:
            items.append(Text(f"调用工具 · {tool}", style="dim", no_wrap=True, overflow="ellipsis"))
        if reply := self.reply.getvalue():
            if items:
                items.append(Text())
            items.append(Markdown(reply))
        return Group(*items)


def print_reply(chunks: Iterator[str | Activity]) -> str:
    console = Console()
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
        ):
            for chunk in chunks:
                display.add(chunk)
    finally:
        console.print(display.render())

    return display.reply.getvalue()
