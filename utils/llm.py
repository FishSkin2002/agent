import json
import os
from collections.abc import Iterator
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import DEEPSEEK_MODEL, ModelConfig

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
JsonObject = dict[str, Any]


class ModelError(Exception):
    """模型配置、连接或响应错误。"""


def _load_api_key() -> str:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key

    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError) as error:
        raise ModelError("无法读取项目根目录的 .env。") from error

    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "DEEPSEEK_API_KEY":
            key = value.strip().strip("'\"")
            if key:
                return key

    raise ModelError("请在项目根目录的 .env 中填写 DEEPSEEK_API_KEY。")


def stream_completion(
    messages: list[JsonObject],
    tools: list[JsonObject],
    *,
    tool_choice: str,
    json_output: bool = False,
    model: ModelConfig = ModelConfig(),
) -> Iterator[JsonObject]:
    is_deepseek = model.name == DEEPSEEK_MODEL
    backend = "DeepSeek" if is_deepseek else f"本地模型 {model.name}"
    endpoint = DEEPSEEK_URL if is_deepseek else f"{model.local_url}/chat/completions"
    payload: JsonObject = {"model": model.name, "messages": messages, "stream": True}
    if is_deepseek:
        payload["thinking"] = {"type": "disabled"}
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice)
    if json_output:
        payload.update(response_format={"type": "json_object"}, max_tokens=700)

    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    if is_deepseek:
        request.add_unredirected_header("Authorization", f"Bearer {_load_api_key()}")

    try:
        with urlopen(request, timeout=60) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return

                chunk = json.loads(data)
                if chunk.get("error"):
                    raise ModelError(f"{backend}在生成回答时返回了错误。")
                choices = chunk.get("choices", [])
                if choices:
                    yield choices[0]
    except HTTPError as error:
        error.close()
        if not is_deepseek and error.code == 404:
            raise ModelError(
                f"{backend}请求失败（HTTP 404）。请检查 local_model_url 和服务端模型名。"
            ) from error
        raise ModelError(f"{backend}请求失败（HTTP {error.code}）。") from error
    except (OSError, HTTPException) as error:
        message = f"连接{backend}失败，或连接在生成过程中中断。"
        if not is_deepseek:
            message += "请检查本地模型服务和 local_model_url。"
        raise ModelError(message) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ModelError(f"{backend}返回了无法解析的流式数据。") from error

    raise ModelError(f"{backend}的流式响应提前结束。")
