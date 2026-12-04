from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    """Document text with its optional heading, source location, and table header."""

    text: str
    heading: str = ""
    locator: str = ""
    table_header: str = ""
