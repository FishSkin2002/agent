import re
from dataclasses import dataclass
from itertools import pairwise


CHUNKER_VERSION = "recursive-v1"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

_TOKENS = re.compile(r"[A-Za-z0-9]+|[^\s]")
_BOUNDARIES = (
    re.compile(r"\n[ \t]*\n+"),
    re.compile(r"\n+"),
    re.compile(r"(?<=[。！？])|(?<=[!?])\s+|(?<!et al\.)(?<!Fig\.)(?<!Dr\.)(?<=\.)\s+(?=[A-Z])"),
    re.compile(r"(?<=[，、；])|(?<=[,;])\s+"),
    re.compile(r"\s+"),
)


@dataclass(frozen=True)
class Passage:
    text: str
    heading: str = ""
    locator: str = ""
    table_header: str = ""


def _token_cost(token: re.Match[str]) -> int:
    return (len(token[0]) + 3) // 4


def estimated_tokens(text: str) -> int:
    return sum(_token_cost(token) for token in _TOKENS.finditer(text))


def _hard_split(text: str, limit: int):
    start = count = 0
    for token in _TOKENS.finditer(text):
        cost = _token_cost(token)
        if count and count + cost > limit:
            yield text[start:token.start()]
            start, count = token.start(), 0
        if cost > limit:
            for end in range(token.start() + 4 * limit, token.end(), 4 * limit):
                yield text[start:end]
                start = end
            cost = (token.end() - start + 3) // 4
        count += cost
    if start < len(text):
        yield text[start:]


def _units(text: str, limit: int, depth: int = 0):
    if estimated_tokens(text) <= limit:
        yield text
        return
    if depth == len(_BOUNDARIES):
        yield from _hard_split(text, limit)
        return
    breaks = [0, *[match.end() for match in _BOUNDARIES[depth].finditer(text)], len(text)]
    for start, end in pairwise(dict.fromkeys(breaks)):
        yield from _units(text[start:end], limit, depth + 1)


def _tail(text: str, limit: int) -> str:
    count = 0
    start = len(text)
    for token in reversed(list(_TOKENS.finditer(text))):
        count += _token_cost(token)
        if count > limit:
            break
        start = token.start()
    return text[start:].strip()


def _split_table(passage: Passage, size: int) -> list[Passage]:
    header = passage.table_header.strip()
    prefix = header + "\n"
    if estimated_tokens(header) >= size // 2:
        return split_passages([Passage(passage.text, passage.heading, passage.locator)], size=size, overlap=0)
    budget = size - estimated_tokens(header)
    rows = []
    current = ""
    for unit in _units(passage.text, budget):
        if current and estimated_tokens(current + unit) > budget:
            rows.append(Passage(prefix + current.strip(), passage.heading, passage.locator))
            current = ""
        current += unit
    if current.strip():
        rows.append(Passage(prefix + current.strip(), passage.heading, passage.locator))
    return rows or [Passage(header, passage.heading, passage.locator)]


def split_passages(
    passages: list[Passage], *, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
) -> list[Passage]:
    if not 0 <= overlap < size:
        raise ValueError("切片重叠长度必须小于块大小。")
    chunks = []
    for passage in passages:
        text = passage.text.strip()
        if passage.table_header:
            chunks.extend(_split_table(passage, size))
            continue
        if not text:
            continue
        if estimated_tokens(text) <= size:
            chunks.append(Passage(text, passage.heading, passage.locator))
            continue
        current = ""
        for unit in _units(text, size - overlap):
            if current and estimated_tokens(current + unit) > size:
                chunks.append(Passage(current.strip(), passage.heading, passage.locator))
                tail = _tail(current, overlap)
                current = tail + " " if tail else ""
            current += unit
        if current.strip():
            chunks.append(Passage(current.strip(), passage.heading, passage.locator))
    return chunks
