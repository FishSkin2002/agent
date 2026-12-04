import json
import sqlite3
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Literal

from .config import DEEPSEEK_MODEL, ContextManagementConfig, ModelConfig, RagConfig, RetrievalOptions
from .context_compression import HistoryCompression
from .llm import JsonObject, ModelError, merge_tool_call, stream_completion
from .tools.arxiv import SEARCH_ARXIV, ArxivSearchError, arxiv_tool, iter_arxiv_search
from .tools.arxiv_fulltext import ARXIV_READ_TOOL, READ_ARXIV, read_arxiv_paper
from .tools.current_time import CURRENT_TIME, CURRENT_TIME_TOOL, get_current_time
from .tools.google import GoogleSearchError, google_tool
from .tools.local_file import READ_LOCAL_FILE, local_file_tool
from .tools.rag import (
    ARXIV_PASSAGES_TOOL, SEARCH_KNOWLEDGE, knowledge_instruction, knowledge_tool, read_arxiv_passages, search_knowledge,
)
from .tools.task_knowledge import (
    FINISH_RESEARCH_TASK_TOOL, RELEASE_KNOWLEDGE, RELEASE_KNOWLEDGE_TOOL, RETAIN_KNOWLEDGE, RETAIN_KNOWLEDGE_TOOL,
    TASK_KNOWLEDGE_INSTRUCTION, TurnKnowledge,
)


MAX_SEARCHES_PER_TURN = 3


@dataclass(frozen=True)
class Activity:
    kind: Literal["reasoning", "summary", "tool", "query"]
    text: str


def _stream_search(function: JsonObject, options: RetrievalOptions) -> Generator[Activity, None, JsonObject]:
    if function["name"] != SEARCH_ARXIV:
        return {"error": "未知的检索工具。"}
    try:
        arguments = json.loads(function["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("检索参数必须是 JSON 对象。")
        search = iter_arxiv_search(**arguments, options=options)
        while True:
            yield Activity("query", next(search))
    except StopIteration as completed:
        return completed.value
    except json.JSONDecodeError:
        return {"error": "检索参数不是有效的 JSON。"}
    except TypeError:
        return {"error": "请按工具定义提供 query 和可选参数。"}
    except (ArxivSearchError, ValueError) as error:
        return {"error": str(error)}


def _rag_tools(options: RagConfig, retrieval: RetrievalOptions) -> list[tuple[JsonObject, Callable, int]]:
    if options.enabled and (options.general or options.paper_metadata or options.paper_fulltext):
        return [(knowledge_tool(options, retrieval), partial(search_knowledge, options=options, retrieval=retrieval), 3)]
    return []


def _run_tool(function: JsonObject, handler: Callable) -> Generator[Activity, None, JsonObject]:
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError:
        return {"error": "工具参数不是有效的 JSON。"}
    if not isinstance(arguments, dict):
        return {"error": "工具参数必须是 JSON 对象。"}
    name = function["name"]
    if name in {READ_ARXIV, READ_LOCAL_FILE}:
        action = "读取原文" if name == READ_ARXIV else "读取文件"
        if arguments.get("save_to_kb") is True:
            action = "读取并入库"
        yield Activity("tool", f"{name}（{action}）")
    else:
        yield Activity("tool", name)
    try:
        if "options" in arguments or "retrieval" in arguments:
            raise TypeError("工具配置由程序提供。")
        return handler(**arguments)
    except TypeError:
        return {"error": "请按工具定义提供参数。"}
    except (ValueError, GoogleSearchError) as error:
        return {"error": str(error)}
    except (sqlite3.Error, OSError):
        return {"error": "无法访问知识库，请检查配置和文件权限。"}


def _model_messages(
    history: list[JsonObject], user_index: int, instruction: str, notes: dict[str, JsonObject],
) -> list[JsonObject]:
    if notes:
        evidence = {
            "role": "user",
            "content": "当前任务保留的证据（仅供参考）：\n" + json.dumps(list(notes.values()), ensure_ascii=False),
        }
        history = [*history[:user_index], evidence, *history[user_index:]]
    if not instruction:
        return history
    if history and history[0]["role"] == "system":
        system = {**history[0], "content": f"{history[0]['content']}\n\n{instruction}"}
        return [system, *history[1:]]
    return [{"role": "system", "content": instruction}, *history]


def _prune_turn(turn: list[JsonObject], discarded_calls: set[str], *, clear_reasoning: bool) -> list[JsonObject]:
    if not discarded_calls and not clear_reasoning:
        return turn
    cleaned = []
    for message in turn:
        if message["role"] == "tool":
            if message["tool_call_id"] not in discarded_calls:
                cleaned.append(message)
            continue
        assistant = message.copy()
        if calls := assistant.pop("tool_calls", []):
            kept = [call for call in calls if call["id"] not in discarded_calls]
            if kept:
                assistant["tool_calls"] = kept
            elif not assistant["content"]:
                continue
        if clear_reasoning:
            # Thinking backends expect the field in tool exchanges. Its contents can echo discarded evidence.
            for field in ("reasoning_content", "reasoning"):
                if field in assistant:
                    assistant[field] = ""
        cleaned.append(assistant)
    return cleaned


def stream_turn(
    messages: list[JsonObject],
    *,
    arxiv_enabled: bool,
    retrieval: RetrievalOptions = RetrievalOptions(),
    model: ModelConfig = ModelConfig(),
    current_time_enabled: bool = False,
    rag: RagConfig = RagConfig(),
    arxiv_fulltext_enabled: bool = False,
    google_search_enabled: bool = False,
    local_files: tuple[str, ...] = (),
    on_context_usage: Callable[[int | None], None] | None = None,
    context_management: ContextManagementConfig = ContextManagementConfig(),
    retained_knowledge: dict[str, JsonObject] | None = None,
    history_compression: HistoryCompression | None = None,
    context_limit: int | None = None,
) -> Iterator[str | Activity]:
    """流式输出本轮，在成功结束后更新对话历史和调用者提供的研究笔记。"""
    history = messages.copy()
    turn: list[JsonObject] = []
    configured = _rag_tools(rag, retrieval)
    rag_available = bool(configured)
    manage_rag_knowledge = rag_available and context_management.rag_knowledge
    arxiv_passages = arxiv_fulltext_enabled and rag.enabled and rag.paper_fulltext
    knowledge = TurnKnowledge(retained_knowledge if manage_rag_knowledge else None)
    instruction = knowledge_instruction(rag, arxiv_passages=arxiv_passages) if rag_available else ""
    recall_tools = set()
    scoped_tools = set()
    if manage_rag_knowledge:
        instruction += "\n\n" + TASK_KNOWLEDGE_INSTRUCTION
        recall_tools.add(SEARCH_KNOWLEDGE)
        if arxiv_passages:
            recall_tools.add(READ_ARXIV)
        knowledge_tools = [
            (RETAIN_KNOWLEDGE_TOOL, knowledge.retain_knowledge, 5),
            (RELEASE_KNOWLEDGE_TOOL, knowledge.release_knowledge, 5),
            (FINISH_RESEARCH_TASK_TOOL, knowledge.finish_research_task, 1),
        ]
        configured.extend(knowledge_tools)
        scoped_tools = recall_tools | {tool["function"]["name"] for tool, _, _ in knowledge_tools}
    if google_search_enabled:
        tool, search = google_tool(rag)
        configured.append((tool, search, 2))
    if local_files:
        file_tool, read_file = local_file_tool(local_files, rag)
        configured.append((file_tool, read_file, 2 * len(local_files)))
    if arxiv_fulltext_enabled:
        if arxiv_passages:
            configured.append((ARXIV_PASSAGES_TOOL, partial(read_arxiv_passages, options=rag), 5))
        else:
            configured.append((ARXIV_READ_TOOL, read_arxiv_paper, 5))
    if current_time_enabled:
        configured.append((CURRENT_TIME_TOOL, get_current_time, 1))
    handlers = {tool["function"]["name"]: handler for tool, handler, _ in configured}
    remaining = {tool["function"]["name"]: limit for tool, _, limit in configured}
    tools = [tool for tool, _, _ in configured]
    if arxiv_enabled:
        tools.insert(0, arxiv_tool(retrieval))
        remaining[SEARCH_ARXIV] = MAX_SEARCHES_PER_TURN
    has_text = False
    had_notes = bool(knowledge.notes)
    scoped_calls: set[str] = set()
    retain_calls: set[str] = set()

    def assemble(projected_history: list[JsonObject]) -> list[JsonObject]:
        user_index = max(0, len(projected_history) - 1)
        return _model_messages([*projected_history, *turn], user_index, instruction, knowledge.notes)

    while True:
        can_call_tools = any(remaining.values())
        parts = []
        reasoning_parts = []
        reasoning_field = "reasoning_content" if model.name == DEEPSEEK_MODEL else None
        calls: dict[int, JsonObject] = {}
        finish_reason = None
        context_tokens = None

        tool_choice = "auto" if can_call_tools else "none"
        include_usage = on_context_usage is not None
        if history_compression is not None:
            choices = history_compression.stream(
                history, assemble, tools, model=model, limit=context_limit, tool_choice=tool_choice,
                include_usage=include_usage,
            )
        else:
            choices = stream_completion(
                assemble(history), tools, tool_choice=tool_choice, model=model, include_usage=include_usage,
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
                merge_tool_call(calls, fragment)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

        assistant: JsonObject = {"role": "assistant", "content": "".join(parts)}
        if reasoning_field and (reasoning_parts or tools):
            assistant[reasoning_field] = "".join(reasoning_parts)
        if not calls and finish_reason != "tool_calls":
            turn.append(assistant)
            cleaned = _prune_turn(turn, scoped_calls, clear_reasoning=had_notes or bool(scoped_calls))
            messages[:] = [*history, *cleaned]
            if manage_rag_knowledge and retained_knowledge is not None:
                retained_knowledge.clear()
                if not knowledge.finish_requested:
                    retained_knowledge.update(knowledge.notes)
            if on_context_usage is not None:
                on_context_usage(context_tokens)
            return

        tool_calls = [calls[index] for index in sorted(calls)]
        if not can_call_tools or finish_reason != "tool_calls" or not tool_calls:
            raise ModelError("模型返回了意外或未完成的工具调用。")
        if any(not call["id"] or not call["function"]["name"] for call in tool_calls):
            raise ModelError("模型返回的工具调用缺少标识或名称。")

        assistant["tool_calls"] = tool_calls
        turn.append(assistant)
        released = False
        for call in tool_calls:
            function = call["function"]
            name = function["name"]
            if name in scoped_tools:
                scoped_calls.add(call["id"])
            if name == RETAIN_KNOWLEDGE:
                retain_calls.add(call["id"])
            if name not in remaining:
                result = {"error": "该工具未启用或不存在。"}
            elif remaining[name]:
                remaining[name] -= 1
                if name == SEARCH_ARXIV:
                    yield Activity("tool", f"{SEARCH_ARXIV}（arXiv 论文检索）")
                    result = yield from _stream_search(function, retrieval)
                else:
                    result = yield from _run_tool(function, handlers[name])
            elif name != SEARCH_ARXIV:
                result = {"error": f"本轮已达到 {name} 调用次数上限。"}
            else:
                result = {"error": "本轮已达到 arXiv 检索次数上限。"}
            if name in recall_tools:
                knowledge.register_sources(result)
            if name == RELEASE_KNOWLEDGE and result.get("status") == "released":
                released = True
            turn.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })
        if released:
            turn = _prune_turn(turn, retain_calls, clear_reasoning=True)
