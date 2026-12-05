import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import TIMEOUT_MAX
from urllib.parse import urlsplit

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "configs" / "default.yaml"
ENV_FILE = PROJECT_ROOT / ".env"
DEEPSEEK_MODEL = "deepseek-flash"
QWEN_INSTRUCT_MODELS = (
    "Qwen3-VL-2B-Instruct",
    "Qwen2.5-VL-3B-Instruct",
    "Qwen3-VL-4B-Instruct",
)
QWEN_THINKING_MODELS = ("Qwen3-VL-2B-Thinking", "Qwen3-VL-4B-Thinking")
CHAT_MODELS = (DEEPSEEK_MODEL, *QWEN_INSTRUCT_MODELS, *QWEN_THINKING_MODELS)
DEFAULT_LOCAL_URL = "http://127.0.0.1:8000/v1"
DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"


class ConfigError(Exception):
    """项目配置无法读取或校验失败。"""


@dataclass(frozen=True)
class RetrievalOptions:
    rewrite: bool = False
    expand: bool = False
    hyde: bool = False
    foreground_wait_seconds: float = 20


@dataclass(frozen=True)
class ModelConfig:
    name: str = DEEPSEEK_MODEL
    local_url: str = DEFAULT_LOCAL_URL
    context_window: int | None = None


@dataclass(frozen=True)
class RagConfig:
    enabled: bool = False
    general: bool = True
    paper_metadata: bool = True
    paper_fulltext: bool = True
    db_path: Path = PROJECT_ROOT / ".rag" / "knowledge.sqlite3"
    news_recheck_hours: int = 6
    general_recheck_hours: int = 2160
    paper_recheck_hours: int = 24
    qdrant_url: str = DEFAULT_QDRANT_URL
    qdrant_collection: str = "paper_fulltext"


@dataclass(frozen=True)
class ContextCompressionConfig:
    enabled: bool = True
    target_ratio: float = 0.65
    protected_turns: int = 3


@dataclass(frozen=True)
class ContextManagementConfig:
    rag_knowledge: bool = True
    compression: ContextCompressionConfig = ContextCompressionConfig()


@dataclass(frozen=True)
class Config:
    arxiv_enabled: bool = False
    retrieval: RetrievalOptions = RetrievalOptions()
    model: ModelConfig = ModelConfig()
    current_time_enabled: bool = False
    rag: RagConfig = RagConfig()
    arxiv_fulltext_enabled: bool = False
    google_search_enabled: bool = False
    context_management: ContextManagementConfig = ContextManagementConfig()


def _read_switches(config: dict, section: str, names: tuple[str, ...], *, default: bool = False) -> dict[str, bool]:
    switches = config.get(section, {})
    if not isinstance(switches, dict):
        raise ConfigError(f"{section} 必须是一个映射。")
    result = {}
    for name in names:
        enabled = switches.get(name, default)
        if not isinstance(enabled, bool):
            raise ConfigError(f"{section}.{name} 必须是 true 或 false。")
        result[name] = enabled
    return result


def _read_model(config: dict) -> ModelConfig:
    name = config.get("model", DEEPSEEK_MODEL)
    if name not in CHAT_MODELS:
        raise ConfigError(f"model 可选 {'、'.join(CHAT_MODELS)}。")

    window = config.get("model_context_window")
    if window is not None and (type(window) is not int or window <= 0):
        raise ConfigError("model_context_window 必须为正整数或 null。")

    local_url = config.get("local_model_url", DEFAULT_LOCAL_URL)
    error_message = f"local_model_url 必须是有效的 HTTP 或 HTTPS API 地址，例如 {DEFAULT_LOCAL_URL}。"
    if not isinstance(local_url, str):
        raise ConfigError(error_message)
    local_url = local_url.strip().rstrip("/")
    try:
        parts = urlsplit(local_url)
        port = parts.port
    except ValueError as error:
        raise ConfigError(error_message) from error
    if (
        parts.scheme not in ("http", "https") or not parts.hostname
        or port == 0 or parts.username is not None or parts.query or parts.fragment
    ):
        raise ConfigError(error_message)
    return ModelConfig(name=name, local_url=local_url, context_window=window)


def _read_rag(config: dict) -> RagConfig:
    section = config.get("rag", {})
    if not isinstance(section, dict):
        raise ConfigError("rag 必须是一个映射。")
    defaults = RagConfig()
    values = _read_switches(config, "rag", ("enabled",))
    collection_key = "collections" if "collections" in section else "levels"
    collections = section.get(collection_key, {})
    if not isinstance(collections, dict):
        raise ConfigError(f"rag.{collection_key} 必须是一个映射。")
    for name in ("general", "paper_metadata", "paper_fulltext"):
        value = collections.get(name, getattr(defaults, name))
        if type(value) is not bool:
            raise ConfigError(f"rag.{collection_key}.{name} 必须是 true 或 false。")
        values[name] = value

    db_path = section.get("db_path", str(defaults.db_path))
    if not isinstance(db_path, str) or not db_path.strip() or "\\x00" in db_path:
        raise ConfigError("rag.db_path 必须是非空路径。")
    values["db_path"] = PROJECT_ROOT / db_path.strip()
    qdrant = section.get("qdrant", {})
    if not isinstance(qdrant, dict):
        raise ConfigError("rag.qdrant 必须是一个映射。")
    url = qdrant.get("url", defaults.qdrant_url)
    error_message = "rag.qdrant.url 必须是有效的 HTTP 或 HTTPS 地址。"
    if not isinstance(url, str):
        raise ConfigError(error_message)
    url = url.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as error:
        raise ConfigError(error_message) from error
    if (
        parts.scheme not in ("http", "https") or not parts.hostname or port == 0
        or parts.username is not None or parts.query or parts.fragment or any(char.isspace() for char in url)
    ):
        raise ConfigError(error_message)
    collection = qdrant.get("collection", defaults.qdrant_collection)
    if not isinstance(collection, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", collection):
        raise ConfigError("rag.qdrant.collection 必须由 1 至 128 个字母、数字、下划线或连字符组成。")
    values.update(qdrant_url=url, qdrant_collection=collection)
    freshness = section.get("freshness", {})
    if not isinstance(freshness, dict):
        raise ConfigError("rag.freshness 必须是一个映射。")
    for name in ("news_recheck_hours", "general_recheck_hours", "paper_recheck_hours"):
        hours = freshness.get(name, getattr(defaults, name))
        if type(hours) is not int or not 1 <= hours <= 8760:
            raise ConfigError(f"rag.freshness.{name} 必须为 1 至 8760 的整数。")
        values[name] = hours
    return RagConfig(**values)


def _read_context_management(config: dict) -> ContextManagementConfig:
    defaults = ContextManagementConfig()
    switches = _read_switches(config, "context_management", ("rag_knowledge",), default=defaults.rag_knowledge)
    section = config.get("context_management", {}).get("compression", {})
    prefix = "context_management.compression"
    if not isinstance(section, dict):
        raise ConfigError(f"{prefix} 必须是一个映射。")
    compression = defaults.compression
    enabled = section.get("enabled", compression.enabled)
    target = section.get("target_ratio", compression.target_ratio)
    protected = section.get("protected_turns", compression.protected_turns)
    if type(enabled) is not bool:
        raise ConfigError(f"{prefix}.enabled 必须是 true 或 false。")
    if type(target) not in (float, int) or not 0 < target < 1:
        raise ConfigError(f"{prefix}.target_ratio 必须大于 0 且小于 1。")
    if type(protected) is not int or protected < 0:
        raise ConfigError(f"{prefix}.protected_turns 必须是非负整数。")
    compression = ContextCompressionConfig(
        enabled=enabled, target_ratio=target, protected_turns=protected,
    )
    return ContextManagementConfig(**switches, compression=compression)


def _parse_config(config: object) -> Config:
    if not isinstance(config, dict):
        raise ConfigError("配置内容必须是一个映射。")
    tools = _read_switches(config, "tools", ("arxiv", "current_time", "arxiv_fulltext", "google_search"))
    retrieval = _read_switches(config, "retrieval", ("rewrite", "expand", "hyde"))
    wait_seconds = config.get("retrieval", {}).get("foreground_wait_seconds", RetrievalOptions().foreground_wait_seconds)
    if type(wait_seconds) not in (int, float) or not 0 <= wait_seconds <= TIMEOUT_MAX:
        raise ConfigError(f"retrieval.foreground_wait_seconds 必须是 0 至 {TIMEOUT_MAX:g} 之间的秒数。")
    rag = _read_rag(config)
    context_management = _read_context_management(config)
    if "arxiv_fulltext" not in config.get("tools", {}):
        tools["arxiv_fulltext"] = _read_switches(config, "rag", ("arxiv_fulltext",))["arxiv_fulltext"]
    if "google_search" not in config.get("tools", {}):
        legacy_google = _read_switches(config, "rag", ("google_search",))["google_search"]
        tools["google_search"] = legacy_google and rag.enabled and rag.general
    return Config(
        arxiv_enabled=tools["arxiv"],
        retrieval=RetrievalOptions(**retrieval, foreground_wait_seconds=wait_seconds), model=_read_model(config),
        current_time_enabled=tools["current_time"], rag=rag, arxiv_fulltext_enabled=tools["arxiv_fulltext"],
        google_search_enabled=tools["google_search"], context_management=context_management,
    )


def load_config(name: str | None = None) -> Config:
    path = CONFIG_FILE
    if name is not None:
        if (
            not name.strip() or Path(name).name != name or name in (".", "..")
            or "\\" in name or "\x00" in name
        ):
            raise ConfigError("请填写 configs/ 下的配置名称或 YAML 文件名，例如 default。")
        filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
        path = CONFIG_FILE.with_name(filename)

    try:
        with path.open(encoding="utf-8") as file:
            return _parse_config(yaml.safe_load(file))
    except FileNotFoundError as error:
        raise ConfigError(f"找不到配置文件 {path}。") from error
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError(f"无法读取配置文件 {path}，请检查文件和 YAML 语法。") from error
    except ConfigError as error:
        raise ConfigError(f"{path} 中的配置错误。{error}") from error


def read_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value

    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError) as error:
        raise ConfigError("无法读取项目根目录的 .env。") from error

    for line in lines:
        key, separator, value = line.partition("=")
        if separator and key.strip() == name:
            value = value.strip().strip("'\"")
            if value:
                return value
    return ""
