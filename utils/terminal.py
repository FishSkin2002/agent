import sys
from collections.abc import Iterator
from io import StringIO

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import SegmentLines
from rich.text import Text


def print_message_header(role: str) -> None:
    console = Console()
    background = "bright_magenta" if role == "智能体" else "bright_cyan"
    console.print()
    console.print(Text(f" {role} ", style=f"bold black on {background}"))


def _print_text(chunks: Iterator[str]) -> str:
    parts = []
    try:
        for text in chunks:
            print(text, end="", flush=True)
            parts.append(text)
    finally:
        if parts:
            print(flush=True)
    return "".join(parts)


def print_reply(chunks: Iterator[str]) -> str:
    console = Console()
    if not sys.stdout.isatty() or not console.is_interactive:
        return _print_text(chunks)

    first = next(chunks, None)
    if first is None:
        return ""

    reply = StringIO()
    reply.write(first)

    def preview() -> SegmentLines:
        lines = console.render_lines(Markdown(reply.getvalue()), pad=False)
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
            for text in chunks:
                reply.write(text)
    finally:
        console.print(Markdown(reply.getvalue()))

    return reply.getvalue()
