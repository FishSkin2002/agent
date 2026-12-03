import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

from .config import DEEPSEEK_MODEL, ModelConfig, RetrievalOptions
from .llm import JsonObject, ModelError, stream_completion
from .tools.arxiv import ARXIV_TOOL, SEARCH_ARXIV, ArxivSearchError, retrieve_arxiv


MAX_SEARCHES_PER_TURN = 3


@dataclass(frozen=True)
class Activity:
    kind: Literal["reasoning", "summary", "tool"]
    text: str


def _merge_tool_call(calls: dict[int, JsonObject], fragment: JsonObject) -> None:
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


def _run_search(
    function: JsonObject, question: str, options: RetrievalOptions, model: ModelConfig
) -> JsonObject:
    if function["name"] != SEARCH_ARXIV:
        return {"error": "未知的检索工具。"}
    try:
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("检索参数必须是 JSON 对象。")
        return retrieve_arxiv(**arguments, question=question, options=options, model=model)
    except json.JSONDecodeError:
        return {"error": "检索参数不是有效的 JSON。"}
    except TypeError:
        return {"error": "请提供 query，可选参数为 max_results、sort_by 和 filters。"}
    except (ArxivSearchError, ValueError) as error:
        return {"error": str(error)}


def stream_turn(
    messages: list[JsonObject],
    *,
    arxiv_enabled: bool,
    retrieval: RetrievalOptions = RetrievalOptions(),
    model: ModelConfig = ModelConfig(),
    on_context_usage: Callable[[int | None], None] | None = None,
) -> Iterator[str | Activity]:
    """流式输出回答和活动，成功结束后保存完整的对话与工具消息。"""
    history = messages.copy()
    tools = [ARXIV_TOOL] if arxiv_enabled else []
    question = next(
        (message["content"] for message in reversed(messages) if message["role"] == "user"), ""
    )
    searches_left = MAX_SEARCHES_PER_TURN
    has_text = False

    while True:
        can_search = arxiv_enabled and searches_left > 0
        parts = []
        reasoning_parts = []
        reasoning_field = "reasoning_content" if model.name == DEEPSEEK_MODEL else None
        calls: dict[int, JsonObject] = {}
        finish_reason = None
        context_tokens = None

        choices = stream_completion(
            history, tools, tool_choice="auto" if can_search else "none", model=model,
            include_usage=on_context_usage is not None,
        )
        for choice in choices:
            if "usage" in choice:
                total = choice["usage"].get("total_tokens")
                if type(total) is int and total >= 0:
                    context_tokens = total
                continue
            delta = choice.get("delta") or {}
            if reasoning := delta.get("reasoning_content") or delta.get("reasoning"):
                reasoning_field = reasoning_field or (
                    "reasoning_content" if delta.get("reasoning_content") else "reasoning"
                )
                reasoning_parts.append(reasoning)
                yield Activity("reasoning", reasoning)
            if summary := delta.get("analysis_summary"):
                yield Activity("summary", summary)
            if text := delta.get("content"):
                if not parts and has_text:
                    yield "\n\n"
                parts.append(text)
                has_text = True
                yield text

            for fragment in delta.get("tool_calls") or ():
                _merge_tool_call(calls, fragment)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

        assistant: JsonObject = {"role": "assistant", "content": "".join(parts)}
        if reasoning_field and (reasoning_parts or tools):
            assistant[reasoning_field] = "".join(reasoning_parts)
        if not calls and finish_reason != "tool_calls":
            messages[:] = [*history, assistant]
            if on_context_usage is not None:
                on_context_usage(context_tokens)
            return

        tool_calls = [calls[index] for index in sorted(calls)]
        if not can_search or finish_reason != "tool_calls" or not tool_calls:
            raise ModelError("模型返回了意外或未完成的工具调用。")
        if any(not call["id"] or not call["function"]["name"] for call in tool_calls):
            raise ModelError("模型返回的工具调用缺少标识或名称。")

        assistant["tool_calls"] = tool_calls
        history.append(assistant)
        for call in tool_calls:
            if searches_left:
                searches_left -= 1
                function = call["function"]
                if function["name"] == SEARCH_ARXIV:
                    yield Activity("tool", f"{SEARCH_ARXIV}（arXiv 论文检索）")
                result = _run_search(function, question, retrieval, model)
            else:
                result = {"error": "本轮已达到 arXiv 检索次数上限。"}
            history.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })
