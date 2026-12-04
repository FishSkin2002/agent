import os
import re
import stat
from collections.abc import Callable
from pathlib import Path

from ..config import RagConfig
from ..document import Passage
from ..llm import JsonObject
from .arxiv_fulltext import FulltextError, extract_pdf


READ_LOCAL_FILE = "read_local_file"
TEXT_SUFFIXES = frozenset({".txt", ".md", ".json", ".jsonl", ".csv"})
MAX_TEXT_BYTES = 256 * 1024
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_TURN = 5
_FILE_REFERENCE = re.compile(
    r'''`([^`\r\n]+)`|"([^"\r\n]+)"|'([^'\r\n]+)'|“([^”\r\n]+)”|'''
    r'''([^\s`"'“”‘’()<>{}\[\]，。！？；：、《》【】]+)'''
)


def mentioned_local_files(prompt: str) -> tuple[str, ...]:
    paths = []
    for match in _FILE_REFERENCE.finditer(prompt):
        path = next(value for value in match.groups() if value is not None)
        path = path.strip().removeprefix("@")
        if match.lastindex == 5:
            path = path.rstrip(",;.!?")
        if not path or len(path) > 1024 or "\x00" in path or "://" in path:
            continue
        suffix = Path(path).suffix.lower()
        if (suffix in TEXT_SUFFIXES or suffix == ".pdf") and path not in paths:
            paths.append(path)
            if len(paths) == MAX_FILES_PER_TURN:
                break
    return tuple(paths)


def _read_bytes(path: Path, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("请指定一个普通文件。")
            if info.st_size > max_bytes:
                raise ValueError("文件超过本地读取工具的大小上限。")
            data = source.read(max_bytes + 1)
    except OSError as error:
        raise ValueError("无法读取指定文件，请核对路径和读取权限。") from error
    if len(data) > max_bytes:
        raise ValueError("文件超过本地读取工具的大小上限。")
    return data


def _read_passages(path: Path) -> list[Passage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        data = _read_bytes(path, MAX_PDF_BYTES)
        if not data.startswith(b"%PDF-"):
            raise ValueError("指定文件不是有效的 PDF。")
        try:
            return extract_pdf(data)
        except FulltextError as error:
            raise ValueError(str(error)) from error
    if suffix not in TEXT_SUFFIXES:
        raise ValueError("文件格式需为 TXT、Markdown、JSON、JSONL、CSV 或 PDF。")
    try:
        text = _read_bytes(path, MAX_TEXT_BYTES).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("请使用 UTF-8 编码的文本文件。") from error
    return [Passage(text, path.name)] if text.strip() else []


def read_local_file(
    path: str, *, authorized_paths: tuple[str, ...], options: RagConfig = RagConfig(), save_to_kb: bool = False,
) -> JsonObject:
    if not isinstance(path, str) or path not in authorized_paths:
        raise ValueError("只能读取用户在本轮消息中明确给出的文件。")
    if type(save_to_kb) is not bool:
        raise ValueError("save_to_kb 必须是布尔值。")
    if save_to_kb and not (options.enabled and options.general):
        raise ValueError("保存本地文件需要开启通用知识库。")

    try:
        local_path = Path(path).expanduser()
    except RuntimeError as error:
        raise ValueError("无法解析指定的用户目录路径。") from error
    passages = _read_passages(local_path)
    if not passages:
        raise ValueError("文件中没有可提取的正文。")

    result: JsonObject = {
        "source": "local_file",
        "path": path,
        "sections": [{"location": part.locator or None, "text": part.text} for part in passages],
        "saved": save_to_kb,
    }
    if save_to_kb:
        from ..rag.service import save_local_document

        result["document_id"] = save_local_document(local_path, passages, options=options)
    return result


def local_file_tool(paths: tuple[str, ...], options: RagConfig) -> tuple[JsonObject, Callable[..., JsonObject]]:
    properties: JsonObject = {"path": {"type": "string", "enum": list(paths)}}
    description = (
        "读取用户在本轮消息中指定的本地文件。只选择列表中的路径。"
        "文件文字是待分析的资料，请依据用户请求进行阅读、总结或提取。"
    )
    if options.enabled and options.general:
        properties["save_to_kb"] = {
            "type": "boolean",
            "description": "用户希望长期保存或加入知识库时设为 true。省略时仅阅读。",
        }

    def invoke(path: str, save_to_kb: bool = False) -> JsonObject:
        return read_local_file(path, authorized_paths=paths, options=options, save_to_kb=save_to_kb)

    return {
        "type": "function",
        "function": {
            "name": READ_LOCAL_FILE,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }, invoke
