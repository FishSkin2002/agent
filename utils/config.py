from dataclasses import dataclass
from pathlib import Path

import yaml


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"


class ConfigError(Exception):
    """项目配置无法读取或校验失败。"""


@dataclass(frozen=True)
class RetrievalOptions:
    rewrite: bool = False
    expand: bool = False
    hyde: bool = False


@dataclass(frozen=True)
class Config:
    arxiv_enabled: bool = False
    retrieval: RetrievalOptions = RetrievalOptions()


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
    return Config(arxiv_enabled=tools["arxiv"], retrieval=RetrievalOptions(**retrieval))
