import json
from collections.abc import Iterator
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import DEEPSEEK_MODEL, QWEN_INSTRUCT_MODELS, ConfigError, ModelConfig, read_env
from .reasoning import SUMMARY_INSTRUCTION, SummaryStream

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_CONTEXT_WINDOW = 1_048_576
JsonObject = dict[str, Any]


class ModelError(Exception):
    """模型配置、连接或响应错误。"""


def merge_tool_call(calls: dict[int, JsonObject], fragment: JsonObject) -> None:
    call = calls.setdefault(fragment["index"], {
        "id": "",
        "type": "function",
        "function": {"name": "", "arguments": ""},
    })
    if fragment.get("id"):
        call["id"] = fragment["id"]

    for key, value in (fragment.get("function") or {}).items():
        if key in ("name", "arguments") and value:
            call["function"][key] += value


def context_window(model: ModelConfig) -> int | None:
    if model.name == DEEPSEEK_MODEL:
        return DEEPSEEK_CONTEXT_WINDOW

    try:
        with urlopen(f"{model.local_url}/models", timeout=2) as response:
            payload = json.load(response)
    except HTTPError as error:
        error.close()
        return None
    except (OSError, HTTPException, ValueError):
        return None

    models = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and entry.get("id") == model.name:
                limit = entry.get("max_model_len")
                if type(limit) is int and limit > 0:
                    return limit
    return None


def _load_api_key() -> str:
    try:
        key = read_env("DEEPSEEK_API_KEY")
    except ConfigError as error:
        raise ModelError(str(error)) from error
    if key:
        return key
    raise ModelError("请在项目根目录的 .env 中填写 DEEPSEEK_API_KEY。")


def _context_limit_error(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    error = payload.get("error", payload)
    if not isinstance(error, dict):
        return False
    if error.get("code") == "context_length_exceeded":
        return True
    message = error.get("message")
    return isinstance(message, str) and any(
        fragment in message.lower()
        for fragment in (
            "maximum context length", "context length exceeded",
            "exceeds the model's context", "exceeds the model's maximum context",
        )
    )


def stream_completion(
    messages: list[JsonObject],
    tools: list[JsonObject],
    *,
    tool_choice: str,
    include_usage: bool = False,
    model: ModelConfig = ModelConfig(),
) -> Iterator[JsonObject]:
    """流式输出选项，并在请求用量时额外输出包含 usage 的事件。"""
    is_deepseek = model.name == DEEPSEEK_MODEL
    backend = "DeepSeek" if is_deepseek else f"本地模型 {model.name}"
    endpoint = DEEPSEEK_URL if is_deepseek else f"{model.local_url}/chat/completions"

    summary = None
    if model.name in QWEN_INSTRUCT_MODELS:
        summary = SummaryStream()
        system_message = {"role": "system", "content": SUMMARY_INSTRUCTION}
        if messages and messages[0]["role"] == "system":
            system_message["content"] = f"{messages[0]['content']}\n\n{SUMMARY_INSTRUCTION}"
            messages = [system_message, *messages[1:]]
        else:
            messages = [system_message, *messages]

    payload: JsonObject = {"model": model.name, "messages": messages, "stream": True}
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    if is_deepseek:
        payload["thinking"] = {"type": "enabled"}
    if tools:
        payload.update(tools=tools, tool_choice=tool_choice)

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
    context_error = f"{backend}报告输入超出上下文上限。可缩短对话或减少同一对话中读取的论文数量。"

    try:
        with urlopen(request, timeout=60) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if summary and (tail := summary.finish()):
                        yield {"delta": {"content": tail}}
                    return

                chunk = json.loads(data)
                if chunk.get("error"):
                    if _context_limit_error(chunk):
                        raise ModelError(context_error)
                    raise ModelError(f"{backend}在生成回答时返回了错误。")
                choices = chunk.get("choices", [])
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    if summary and (text := delta.get("content")):
                        thought, answer = summary.feed(text)
                        choice = {**choice, "delta": {
                            **delta, "content": answer, "analysis_summary": thought,
                        }}
                    yield choice
                if include_usage and isinstance(usage := chunk.get("usage"), dict):
                    yield {"usage": usage}
    except HTTPError as error:
        try:
            payload = json.loads(error.read(8192)) if error.code in {400, 413, 422} else None
        except (OSError, HTTPException, ValueError):
            payload = None
        finally:
            error.close()
        if _context_limit_error(payload):
            raise ModelError(context_error) from error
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
