import json
from collections.abc import Iterator
from http.client import HTTPException
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import DEEPSEEK_MODEL, QWEN_INSTRUCT_MODELS, ConfigError, ModelConfig, read_env
from .observability import emit_agent_event, http_error_kind, observing_agent, tool_content_digest
from .rag.chunking import estimated_tokens
from .reasoning import SUMMARY_INSTRUCTION, SummaryStream
from .retry import RetryError, RetrySchedule, read_error_payload, report_retry_wait, service_failure

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_CONTEXT_WINDOW = 1_048_576
DEEPSEEK_THINKING_OUTPUT = 65_536
DEEPSEEK_DEFAULT_OUTPUT = 8_192
JsonObject = dict[str, Any]


class ModelError(Exception):
    """模型配置、连接或响应错误。"""


class ContextLimitError(ModelError):
    """模型拒绝超过上下文容量的输入。"""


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
        return min(model.context_window or DEEPSEEK_CONTEXT_WINDOW, DEEPSEEK_CONTEXT_WINDOW)

    try:
        emit_agent_event("http_request", service="model_metadata")
        with urlopen(f"{model.local_url}/models", timeout=2) as response:
            payload = json.load(response)
    except HTTPError as error:
        error.close()
        emit_agent_event("service_error", service="model_metadata", kind=http_error_kind(error), http_status=error.code)
        return None
    except (OSError, HTTPException, ValueError) as error:
        emit_agent_event("service_error", service="model_metadata",
                         kind="invalid_response" if isinstance(error, ValueError) else http_error_kind(error))
        return None

    models = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, dict) and entry.get("id") == model.name:
                limit = entry.get("max_model_len")
                if type(limit) is int and limit > 0:
                    return limit
    return None


def _with_summary_instruction(messages: list[JsonObject]) -> list[JsonObject]:
    system = {"role": "system", "content": SUMMARY_INSTRUCTION}
    if messages and messages[0]["role"] == "system":
        system["content"] = f"{messages[0]['content']}\n\n{SUMMARY_INSTRUCTION}"
        return [system, *messages[1:]]
    return [system, *messages]


def prompt_token_usage(
    messages: list[JsonObject], tools: list[JsonObject], model: ModelConfig, *, thinking: bool = True,
) -> tuple[int, int | None]:
    """返回请求的输入 Token 数和分词接口报告的容量。"""
    if thinking and model.name in QWEN_INSTRUCT_MODELS:
        messages = _with_summary_instruction(messages)
    payload = {"messages": messages}
    if tools:
        payload["tools"] = tools
    if model.name != DEEPSEEK_MODEL:
        request = Request(
            f"{model.local_url.removesuffix('/v1')}/tokenize",
            data=json.dumps({"model": model.name, **payload}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            emit_agent_event("http_request", service="tokenizer")
            with urlopen(request, timeout=2) as response:
                result = json.load(response)
        except HTTPError as error:
            error.close()
            emit_agent_event("service_error", service="tokenizer", kind=http_error_kind(error), http_status=error.code)
        except (OSError, HTTPException, ValueError) as error:
            emit_agent_event("service_error", service="tokenizer",
                             kind="invalid_response" if isinstance(error, ValueError) else http_error_kind(error))
        else:
            if isinstance(result, dict) and type(count := result.get("count")) is int and count > 0:
                limit = result.get("max_model_len")
                emit_agent_event("token_count", count=count, source="tokenizer")
                return count, limit if type(limit) is int and limit > 0 else None
    estimate = estimated_tokens(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    emit_agent_event("token_count", count=estimate, source="estimate")
    return estimate, None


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
            "please reduce the length of the input prompt",
        )
    )


def stream_completion(
    messages: list[JsonObject],
    tools: list[JsonObject],
    *,
    tool_choice: str,
    include_usage: bool = False,
    model: ModelConfig = ModelConfig(),
    thinking: bool = True,
) -> Iterator[JsonObject]:
    """流式输出选项，并在请求用量时额外输出包含 usage 的事件。"""
    schedule = RetrySchedule("model_completion", scope="model")
    while True:
        schedule.start_attempt()
        started = False
        try:
            for event in _stream_completion_once(
                messages, tools, tool_choice=tool_choice, include_usage=include_usage, model=model, thinking=thinking,
            ):
                delta = event.get("delta") or {}
                started = started or bool(event.get("usage") or event.get("finish_reason") or any(
                    delta.get(key) for key in ("content", "reasoning_content", "reasoning", "analysis_summary", "tool_calls")
                ))
                yield event
            return
        except RetryError as error:
            if started:
                emit_agent_event(
                    "service_error", service="model_completion", kind=error.kind, http_status=error.http_status,
                )
                raise ModelError(str(error)) from error
            delay = schedule.after_failure(error)
            if delay is None:
                raise ModelError(str(error)) from error
            if delay:
                report_retry_wait(schedule.notice(delay))
                schedule.wait(delay)


def _stream_completion_once(
    messages: list[JsonObject], tools: list[JsonObject], *, tool_choice: str, include_usage: bool,
    model: ModelConfig, thinking: bool,
) -> Iterator[JsonObject]:
    is_deepseek = model.name == DEEPSEEK_MODEL
    backend = "DeepSeek" if is_deepseek else f"本地模型 {model.name}"
    endpoint = DEEPSEEK_URL if is_deepseek else f"{model.local_url}/chat/completions"

    summary = None
    if thinking and model.name in QWEN_INSTRUCT_MODELS:
        summary = SummaryStream()
        messages = _with_summary_instruction(messages)

    payload: JsonObject = {"model": model.name, "messages": messages, "stream": True}
    output_limited_by_context = False
    observed = observing_agent()
    if include_usage or observed:
        payload["stream_options"] = {"include_usage": True}
    if is_deepseek:
        payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if model.context_window is not None:
            used, _ = prompt_token_usage(messages, tools, model)
            window = min(model.context_window, DEEPSEEK_CONTEXT_WINDOW)
            available = window - used
            if available <= 0:
                raise ContextLimitError(f"当前输入已占满配置的上下文预算（{window:,} tokens）。")
            default_output = DEEPSEEK_THINKING_OUTPUT if thinking else DEEPSEEK_DEFAULT_OUTPUT
            if available < default_output:
                payload["max_tokens"] = available
                output_limited_by_context = True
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
        if observed:
            emitted_tools = [
                {"id": item["tool_call_id"], "digest": tool_content_digest(item["content"])}
                for item in messages if item["role"] == "tool"
            ] if thinking else []
            emit_agent_event("model_request", phase="agent" if thinking else "compression", tool_inputs=emitted_tools)
        emit_agent_event("http_request", service="model_completion")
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
                        raise ContextLimitError(context_error)
                    raise service_failure(f"{backend}在生成回答时返回了错误。", chunk)
                choices = chunk.get("choices", [])
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    if summary and (text := delta.get("content")):
                        thought, answer = summary.feed(text)
                        choice = {**choice, "delta": {
                            **delta, "content": answer, "analysis_summary": thought,
                        }}
                    if output_limited_by_context and choice.get("finish_reason") == "length":
                        choice = {**choice, "context_exhausted": True}
                    yield choice
                if isinstance(usage := chunk.get("usage"), dict):
                    if observed:
                        emit_agent_event("model_usage", **{
                            key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                            if type(usage.get(key)) is int and usage[key] >= 0
                        })
                    if include_usage:
                        yield {"usage": usage}
    except HTTPError as error:
        payload = read_error_payload(error)
        if _context_limit_error(payload):
            emit_agent_event("service_error", service="model_completion", kind="http_error", http_status=error.code)
            raise ContextLimitError(context_error) from error
        hint = "请检查 local_model_url 和服务端模型名。" if not is_deepseek and error.code == 404 else ""
        raise service_failure(f"{backend}请求失败（HTTP {error.code}）。{hint}", payload, status=error.code) from error
    except (OSError, HTTPException) as error:
        message = f"连接{backend}失败，或连接在生成过程中中断。"
        if not is_deepseek:
            message += "请检查本地模型服务和 local_model_url。"
        raise RetryError(message, retryable=True, kind=http_error_kind(error)) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        emit_agent_event("service_error", service="model_completion", kind="invalid_response")
        raise ModelError(f"{backend}返回了无法解析的流式数据。") from error

    raise RetryError(f"{backend}的流式响应提前结束。", retryable=True, kind="connection_error")
