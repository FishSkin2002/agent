import json
import os
from collections.abc import Iterator
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
CHAT_COMPLETIONS_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
JsonObject = dict[str, Any]


class DeepSeekError(Exception):
    """DeepSeek 配置、连接或响应错误。"""


def _load_api_key() -> str:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key

    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError) as error:
        raise DeepSeekError("无法读取项目根目录的 .env。") from error

    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "DEEPSEEK_API_KEY":
            key = value.strip().strip("'\"")
            if key:
                return key

    raise DeepSeekError("请在项目根目录的 .env 中填写 DEEPSEEK_API_KEY。")


def stream_completion(
    messages: list[JsonObject], tools: list[JsonObject], *, tool_choice: str, json_output: bool = False
) -> Iterator[JsonObject]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice)
    if json_output:
        payload.update(response_format={"type": "json_object"}, max_tokens=700)

    request = Request(
        CHAT_COMPLETIONS_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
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
                    raise DeepSeekError("DeepSeek 在生成回答时返回了错误。")
                choices = chunk.get("choices", [])
                if choices:
                    yield choices[0]
    except HTTPError as error:
        error.close()
        raise DeepSeekError(f"DeepSeek 请求失败（HTTP {error.code}）。") from error
    except (OSError, HTTPException) as error:
        raise DeepSeekError("连接 DeepSeek 失败，或连接在生成过程中中断。") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise DeepSeekError("DeepSeek 返回了无法解析的流式数据。") from error

    raise DeepSeekError("DeepSeek 流式响应提前结束。")
