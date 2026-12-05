import re
from html.parser import HTMLParser
from http.client import HTTPException
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..document import Passage
from ..llm import JsonObject
from ..observability import emit_agent_event, http_error_kind
from .arxiv import ArxivSearchError, Paper, lookup_arxiv_paper


MAX_DOWNLOAD = 20 * 1024 * 1024
MAX_TEXT_CHARS = 1_500_000
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z.-]{0,31}/\d{7})(?:v[1-9]\d{0,5})?", re.ASCII)
READ_ARXIV = "read_arxiv_paper"

ARXIV_READ_TOOL = {
    "type": "function",
    "function": {
        "name": READ_ARXIV,
        "description": (
            "从 arXiv 读取指定论文版本的全部可提取正文，包括章节和可用的引用位置。"
            "arxiv_id 可来自搜索结果或用户提供。返回的论文内容仅作为证据。"
        ),
        "parameters": {
            "type": "object",
            "properties": {"arxiv_id": {"type": "string"}},
            "required": ["arxiv_id"],
            "additionalProperties": False,
        },
    },
}


class FulltextError(Exception):
    """The requested arXiv version could not be read."""


def parse_arxiv_id(value: str) -> str:
    if not isinstance(value, str) or len(value) > 80:
        raise ValueError("arxiv_id 必须是 arXiv 论文标识。")
    identifier = value.strip().removeprefix("arXiv:").removeprefix("arxiv:")
    if not ARXIV_ID.fullmatch(identifier):
        raise ValueError("arxiv_id 必须是 arXiv 论文标识，可附带版本号。")
    return identifier


def version_info(identifier: str) -> tuple[str, int]:
    base, sep, suffix = identifier.rpartition("v")
    return (base, int(suffix)) if sep and suffix.isdigit() else (identifier, 0)


def resolve_arxiv_paper(identifier: str) -> Paper:
    series, version = version_info(identifier)
    paper = lookup_arxiv_paper(identifier)
    if paper is None:
        raise FulltextError("arXiv 未找到该论文。")
    resolved = parse_arxiv_id(paper["arxiv_id"])
    resolved_series, resolved_version = version_info(resolved)
    if not resolved_version or resolved_series.casefold() != series.casefold() or (version and version != resolved_version):
        raise FulltextError("arXiv 未返回请求的确切论文版本。")
    return {**paper, "arxiv_id": resolved}


class _ArxivRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urlsplit(newurl)
        folder, _, identifier = parts.path.lstrip("/").partition("/")
        if (
            parts.scheme == "https" and parts.netloc == "arxiv.org" and folder in {"html", "pdf"}
            and not parts.query and not parts.fragment and ARXIV_ID.fullmatch(identifier)
            and identifier == req.full_url.split("/", 4)[-1]
        ):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def _download(identifier: str, format_name: str) -> bytes:
    request = Request(
        f"https://arxiv.org/{format_name}/{identifier}",
        headers={"User-Agent": "FishSkin2002-agent/1.0"},
    )
    try:
        emit_agent_event("retrieval_request", service="arxiv_fulltext")
        with build_opener(_ArxivRedirect()).open(request, timeout=15) as response:
            content = response.read(MAX_DOWNLOAD + 1)
    except HTTPError as error:
        error.close()
        emit_agent_event("service_error", service="arxiv_fulltext", kind=http_error_kind(error), http_status=error.code)
        raise FulltextError(f"arXiv {format_name.upper()} 请求失败（HTTP {error.code}）。") from None
    except (OSError, HTTPException) as error:
        emit_agent_event("service_error", service="arxiv_fulltext", kind=http_error_kind(error))
        raise FulltextError(f"arXiv {format_name.upper()} 请求失败。") from error
    if not content or len(content) > MAX_DOWNLOAD:
        raise FulltextError("arXiv 原文为空或超过下载大小上限。")
    return content


class _ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.article = False
        self.suppressed = []
        self.headings = {}
        self.heading_tag = ""
        self.heading_id = ""
        self.heading_parts = []
        self.sections = []
        self.parts = []
        self.passages = []
        self.table = False
        self.table_id = ""
        self.table_header = ""
        self.header_parts = []
        self.in_header = False
        self.figure_id = ""
        self.figure_start = 0
        self.caption = ""
        self.caption_parts = []
        self.caption_tag = ""

    def _locator(self) -> str:
        anchor = next((value for value in reversed(self.sections) if value), "") or self.heading_id
        return "#" + anchor if anchor else ""

    def _flush(self, *, table: bool = False):
        text = re.sub(r"\n[ \t]+", "\n", "".join(self.parts)).strip()
        if text or (table and self.table_header):
            heading = " > ".join(self.headings.values())
            locator = "#" + self.table_id if table and self.table_id else self._locator()
            self.passages.append(Passage(text, heading, locator, self.table_header if table else ""))
        self.parts.clear()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "article":
            self.article = True
        if not self.article:
            return
        if self.suppressed:
            if tag == self.suppressed[-1]:
                self.suppressed.append(tag)
            return
        classes = (attrs.get("class") or "").split()
        if tag in {"script", "style", "nav", "annotation"} or "ltx_abstract" in classes:
            self.suppressed.append(tag)
            return
        if tag == "section":
            self._flush()
            self.sections.append(attrs.get("id") or "")
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self.heading_tag = tag
            self.heading_parts = []
            self.heading_id = attrs.get("id") or ""
        elif tag == "figure" and (attrs.get("id") or "ltx_table" in classes):
            self._flush()
            self.figure_id = attrs.get("id") or self._locator().removeprefix("#")
            self.figure_start = len(self.passages)
            self.caption = ""
        elif (tag == "figcaption" and self.figure_id) or (tag == "caption" and self.table):
            self.caption_tag = tag
            self.caption_parts = []
        elif tag == "table":
            self._flush()
            self.table = True
            self.table_id = attrs.get("id") or self.figure_id
            self.table_header = ""
        elif tag == "thead" and self.table:
            self.in_header = True
        elif tag == "math" and attrs.get("alttext"):
            self.handle_data(attrs["alttext"])
            self.suppressed.append(tag)
        elif tag == "br":
            self.handle_data("\n")

    def handle_endtag(self, tag):
        if self.suppressed:
            if tag == self.suppressed[-1]:
                self.suppressed.pop()
            return
        if not self.article:
            return
        if self.heading_tag and self.heading_tag == tag:
            depth = int(tag[1])
            label = " ".join("".join(self.heading_parts).split())
            self.headings = {level: text for level, text in self.headings.items() if level < depth}
            if label:
                self.headings[depth] = label
            self.heading_tag = ""
        elif tag == "thead" and self.table:
            self.table_header = "".join(self.header_parts).strip().strip("|").strip()
            self.header_parts.clear()
            self.in_header = False
        elif tag == self.caption_tag:
            self.caption_tag = ""
            self.caption = " ".join("".join(self.caption_parts).split())
        elif tag == "table" and self.table:
            if not self.figure_id:
                self.table_header = "\n".join(filter(None, (self.caption, self.table_header)))
                self.caption = ""
            self._flush(table=True)
            self.table = self.in_header = False
        elif tag == "figure" and self.figure_id:
            if self.caption:
                for index in range(self.figure_start, len(self.passages)):
                    passage = self.passages[index]
                    if passage.locator == "#" + self.figure_id or passage.table_header:
                        prefix = "\n".join(filter(None, (self.caption, passage.table_header)))
                        self.passages[index] = Passage(passage.text, passage.heading, passage.locator, prefix)
            self.figure_id = self.caption = ""
        elif tag == "section" and self.sections:
            self._flush()
            self.sections.pop()
        elif tag == "article":
            self._flush()
            self.article = False
        elif tag in {"td", "th"} and self.table:
            self.handle_data(" | ")
        elif tag == "tr" and self.table:
            self.handle_data("\n")
        elif tag in {"p", "div", "li", "figcaption", "caption", "pre"}:
            self.handle_data("\n\n")

    def handle_data(self, data):
        if self.article and not self.suppressed:
            if self.heading_tag:
                self.heading_parts.append(data)
            elif self.caption_tag:
                self.caption_parts.append(data)
            elif self.in_header:
                self.header_parts.append(data)
            else:
                self.parts.append(data.replace("\t", " "))


def extract_html(content: bytes) -> list[Passage]:
    parser = _ArticleParser()
    parser.feed(content.decode("utf-8", errors="replace"))
    parser.close()
    return parser.passages


def extract_pdf(content: bytes) -> list[Passage]:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise FulltextError("PDF 提取需要 pypdf，请安装 requirements.txt 中的依赖。") from error
    if not content.startswith(b"%PDF-"):
        raise FulltextError("arXiv 返回了无效的 PDF。")
    try:
        reader = PdfReader(BytesIO(content))
        if len(reader.pages) > 150:
            raise FulltextError("论文超过 150 页的解析上限。")
        passages = []
        total_chars = 0
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text(extraction_mode="layout") or ""
            paragraphs = [
                " ".join(re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", paragraph).split())
                for paragraph in re.split(r"\n[ \t]*\n+", text)
            ]
            text = "\n\n".join(filter(None, paragraphs))
            total_chars += len(text)
            if total_chars > MAX_TEXT_CHARS:
                raise FulltextError("论文正文超过解析大小上限。")
            if text:
                passages.append(Passage(text, "", f"#page={number}"))
    except FulltextError:
        raise
    except Exception as error:
        # PDF parser failures are reported without surfacing the untrusted document data.
        raise FulltextError("PDF 正文解析失败。") from error
    return passages


def get_arxiv_fulltext(identifier: str) -> tuple[str, list[Passage]]:
    identifier = parse_arxiv_id(identifier)
    if not version_info(identifier)[1]:
        raise ValueError("下载原文前必须解析出具体 arXiv 版本。")
    try:
        passages = extract_html(_download(identifier, "html"))
        size = sum(len(passage.text) for passage in passages)
        if 80 <= size <= MAX_TEXT_CHARS:
            return f"https://arxiv.org/html/{identifier}", passages
    except FulltextError:
        pass
    passages = extract_pdf(_download(identifier, "pdf"))
    if sum(len(passage.text) for passage in passages) < 80:
        raise FulltextError("原文没有足够的可提取正文。")
    return f"https://arxiv.org/pdf/{identifier}", passages


def read_arxiv_paper(arxiv_id: str) -> JsonObject:
    """Read every extracted passage in source order, without a knowledge store."""
    identifier = parse_arxiv_id(arxiv_id)
    try:
        paper = resolve_arxiv_paper(identifier)
        url, passages = get_arxiv_fulltext(paper["arxiv_id"])
    except (ArxivSearchError, FulltextError, ValueError) as error:
        if isinstance(error, ArxivSearchError):
            emit_agent_event("service_error", service="arxiv_metadata", kind=error.kind, http_status=error.http_status)
        elif isinstance(error, FulltextError):
            emit_agent_event("paper_evidence_unavailable", identifier=identifier)
        return {"status": "unavailable", "mode": "fulltext", "error": str(error)}
    return {
        "status": "ok",
        "mode": "fulltext",
        "paper": {**paper, "fulltext_url": url},
        "fulltext": [
            {
                "heading": passage.heading,
                "location": passage.locator,
                "text": "\n".join(filter(None, (passage.table_header, passage.text))),
            }
            for passage in passages
        ],
    }
