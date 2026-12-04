import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"
ENV_FILE = CONFIG_FILE.with_name(".env")
DEEPSEEK_MODEL = "deepseek-flash"
QWEN_INSTRUCT_MODELS = (
    "Qwen3-VL-2B-Instruct",
    "Qwen2.5-VL-3B-Instruct",
    "Qwen3-VL-4B-Instruct",
)
QWEN_THINKING_MODELS = ("Qwen3-VL-2B-Thinking", "Qwen3-VL-4B-Thinking")
CHAT_MODELS = (DEEPSEEK_MODEL, *QWEN_INSTRUCT_MODELS, *QWEN_THINKING_MODELS)
DEFAULT_LOCAL_URL = "http://127.0.0.1:8000/v1"


class ConfigError(Exception):
    """项目配置无法读取或校验失败。"""


@dataclass(frozen=True)
class RetrievalOptions:
    rewrite: bool = False
    expand: bool = False
    hyde: bool = False


@dataclass(frozen=True)
class ModelConfig:
    name: str = DEEPSEEK_MODEL
    local_url: str = DEFAULT_LOCAL_URL


@dataclass(frozen=True)
class Config:
    arxiv_enabled: bool = False
    retrieval: RetrievalOptions = RetrievalOptions()
    model: ModelConfig = ModelConfig()


def _read_switches(config: dict, section: str, names: tuple[str, ...]) -> dict[str, bool]:
    switches = config.get(section, {})
    if not isinstance(switches, dict):
        raise ConfigError(f"config.yaml 中的 {section} 必须是一个映射。")
    result = {}
    for name in names:
        enabled = switches.get(name, False)
        if not isinstance(enabled, bool):
            raise ConfigError(f"config.yaml 中的 {section}.{name} 必须是 true 或 false。")
        result[name] = enabled
    return result


def _read_model(config: dict) -> ModelConfig:
    name = config.get("model", DEEPSEEK_MODEL)
    if name not in CHAT_MODELS:
        raise ConfigError(f"config.yaml 中的 model 可选 {'、'.join(CHAT_MODELS)}。")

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
    return ModelConfig(name=name, local_url=local_url)


def load_config() -> Config:
    try:
        with CONFIG_FILE.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        return Config()
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError("无法读取 config.yaml，请检查文件和 YAML 语法。") from error

    if not isinstance(config, dict):
        raise ConfigError("config.yaml 必须是一个映射。")
    tools = _read_switches(config, "tools", ("arxiv",))
    retrieval = _read_switches(config, "retrieval", ("rewrite", "expand", "hyde"))
    return Config(
        arxiv_enabled=tools["arxiv"], retrieval=RetrievalOptions(**retrieval), model=_read_model(config)
    )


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
