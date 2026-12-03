from pathlib import Path

import yaml


CONFIG_FILE = Path(__file__).resolve().parents[1] / "config.yaml"


class ConfigError(Exception):
    """项目配置无法读取或校验失败。"""


def load_arxiv_enabled() -> bool:
    try:
        with CONFIG_FILE.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError("无法读取 config.yaml，请检查文件和 YAML 语法。") from error

    if not isinstance(config, dict):
        raise ConfigError("config.yaml 必须是一个映射。")
    tools = config.get("tools", {})
    if not isinstance(tools, dict):
        raise ConfigError("config.yaml 中的 tools 必须是一个映射。")
    enabled = tools.get("arxiv", False)
    if not isinstance(enabled, bool):
        raise ConfigError("config.yaml 中的 tools.arxiv 必须是 true 或 false。")
    return enabled
