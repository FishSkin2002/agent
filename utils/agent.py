import json
import sqlite3
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from queue import Empty, Queue
from time import monotonic
from typing import Literal

from .config import DEEPSEEK_MODEL, Config, ContextManagementConfig, ModelConfig, RagConfig, RetrievalOptions
from .context_compression import HistoryCompression, TurnContext, model_messages
from .llm import (
    ContextLimitError, JsonObject, ModelError, context_window, merge_tool_call, prompt_token_usage, stream_completion,
)
from .observability import emit_agent_event, observe_agent, observing_agent
from .rag.vectorization import VectorizationJob, VectorizationSession, schedule_vectorization
from .retry import MAX_ATTEMPTS, RetrySchedule, retry_notices
from .tools.arxiv import SEARCH_ARXIV, ArxivSearchError, arxiv_tool, iter_arxiv_search
from .tools.arxiv_fulltext import ARXIV_READ_TOOL, READ_ARXIV, read_arxiv_paper
from .tools.current_time import CURRENT_TIME, CURRENT_TIME_TOOL, get_current_time
from .tools.google import SEARCH_GOOGLE, google_tool
from .tools.local_file import READ_LOCAL_FILE, local_file_tool
from .tools.rag import (
    ARXIV_PASSAGES_TOOL, SEARCH_KNOWLEDGE, knowledge_instruction, knowledge_tool, read_arxiv_passages, search_knowledge,
)
from .tools.search import SearchError
from .tools.task_knowledge import (
    FINISH_RESEARCH_TASK, FINISH_RESEARCH_TASK_TOOL, RELEASE_KNOWLEDGE, RELEASE_KNOWLEDGE_TOOL, RETAIN_KNOWLEDGE,
    RETAIN_KNOWLEDGE_TOOL, TASK_KNOWLEDGE_INSTRUCTION, TurnKnowledge,
)


TOOL_CALLS_PER_TURN = 10
BACKGROUND_IDLE_SECONDS = 20 * 60
RETRIED_TOOLS = frozenset({SEARCH_ARXIV, SEARCH_GOOGLE, SEARCH_KNOWLEDGE, READ_ARXIV})
SEARCH_RETRIES_EXHAUSTED = "network_retries_exhausted"
_retrieval_workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retrieval")


@dataclass(frozen=True)
class Activity:
    kind: Literal["reasoning", "summary", "tool", "query", "retry", "background"]
    text: str


@dataclass(frozen=True)
class _RetrievalEvent:
    name: str
    details: JsonObject


@dataclass
class _RetrievalCall:
    call_id: str
    function: JsonObject
    indexing: VectorizationSession | None = None
    deferred: bool = False

    @property
    def name(self) -> str:
        return self.function["name"]


_BackgroundUpdates = Queue[tuple[int, float, Activity | _RetrievalEvent | Future[JsonObject] | VectorizationJob]]


def _stream_search(function: JsonObject, options: RetrievalOptions) -> Generator[Activity, None, JsonObject]:
    if function["name"] != SEARCH_ARXIV:
        raise ArxivSearchError("未知的检索工具。")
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
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": "检索参数不是有效的 JSON。"}
    except TypeError:
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": "请按工具定义提供 query 和可选参数。"}
    except ValueError as error:
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": str(error)}


def _run_retrieval(function: JsonObject, handler: Callable) -> Generator[Activity, None, JsonObject]:
    name = function["name"]
    if name == SEARCH_ARXIV:
        yield Activity("tool", f"{name}（arXiv 论文检索）")
        run = handler
    else:
        run = partial(_run_tool, handler=handler)

    schedule = RetrySchedule(name, scope="tool")
    while True:
        schedule.start_attempt()
        try:
            return (yield from run(function))
        except SearchError as error:
            delay = schedule.after_failure(error)
            if delay is None:
                if not error.retryable:
                    return {"error": str(error)}
                return {
                    "error": f"{error} 本轮重试已耗尽（共尝试 {MAX_ATTEMPTS} 次）。",
                    "status": SEARCH_RETRIES_EXHAUSTED,
                }
            if delay:
                yield Activity("retry", schedule.notice(delay))
                schedule.wait(delay)


def _submit_retrieval(function: JsonObject, handler: Callable, run_id: int, updates: _BackgroundUpdates) -> None:
    observed = observing_agent()

    def publish(update: Activity | _RetrievalEvent | Future[JsonObject]) -> None:
        updates.put((run_id, monotonic(), update))

    def run() -> JsonObject:
        observer = observe_agent(lambda name, details: publish(_RetrievalEvent(name, details))) if observed else nullcontext()
        with observer, retry_notices(lambda text: publish(Activity("retry", text))):
            stream = _run_retrieval(function, handler)
            try:
                while True:
                    publish(next(stream))
            except StopIteration as completed:
                return completed.value

    _retrieval_workers.submit(run).add_done_callback(publish)


def _configure_turn(
    config: Config, knowledge: TurnKnowledge, local_files: tuple[str, ...] = (),
) -> tuple[list[tuple[JsonObject, Callable]], str, set[str]]:
    rag, retrieval = config.rag, config.retrieval
    configured: list[tuple[JsonObject, Callable]] = []
    instruction = ""
    recall_tools: set[str] = set()
    arxiv_passages = config.arxiv_fulltext_enabled and rag.enabled and rag.paper_fulltext
    if config.arxiv_enabled:
        configured.append((arxiv_tool(retrieval), partial(_stream_search, options=retrieval)))
    if rag.enabled and (rag.general or rag.paper_metadata or rag.paper_fulltext):
        configured.append((knowledge_tool(rag, retrieval), partial(search_knowledge, options=rag, retrieval=retrieval)))
        instruction = knowledge_instruction(rag, arxiv_passages=arxiv_passages)
        if config.context_management.rag_knowledge:
            instruction += "\n\n" + TASK_KNOWLEDGE_INSTRUCTION
            recall_tools.add(SEARCH_KNOWLEDGE)
            if arxiv_passages:
                recall_tools.add(READ_ARXIV)
            configured.extend([
                (RETAIN_KNOWLEDGE_TOOL, knowledge.retain_knowledge),
                (RELEASE_KNOWLEDGE_TOOL, knowledge.release_knowledge),
                (FINISH_RESEARCH_TASK_TOOL, knowledge.finish_research_task),
            ])
    if config.google_search_enabled:
        tool, search = google_tool(rag)
        configured.append((tool, search))
    if local_files:
        tool, read_file = local_file_tool(local_files, rag)
        configured.append((tool, read_file))
    if arxiv_passages:
        configured.append((ARXIV_PASSAGES_TOOL, partial(read_arxiv_passages, options=rag)))
    elif config.arxiv_fulltext_enabled:
        configured.append((ARXIV_READ_TOOL, read_arxiv_paper))
    if config.current_time_enabled:
        configured.append((CURRENT_TIME_TOOL, get_current_time))
    return configured, instruction, recall_tools


def _run_tool(function: JsonObject, handler: Callable) -> Generator[Activity, None, JsonObject]:
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError:
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": "工具参数不是有效的 JSON。"}
    if not isinstance(arguments, dict):
        emit_agent_event("tool_error", kind="invalid_arguments")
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
        if not {"options", "retrieval", "indexing"}.isdisjoint(arguments):
            raise TypeError("工具配置由程序提供。")
        return handler(**arguments)
    except TypeError:
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": "请按工具定义提供参数。"}
    except ValueError as error:
        emit_agent_event("tool_error", kind="invalid_arguments")
        return {"error": str(error)}
    except sqlite3.OperationalError as error:
        reading = name == SEARCH_KNOWLEDGE or (name == READ_ARXIV and arguments.get("save_to_kb") is not True)
        code = getattr(error, "sqlite_errorcode", None)
        # The low byte holds the primary result code for both primary and extended SQLite errors.
        locked = ((code & 0xFF) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}) if code is not None else any(
            text in str(error).casefold() for text in ("database is locked", "database table is locked",
                                                       "database schema is locked", "database is busy")
        )
        if reading and locked:
            raise SearchError("知识库暂时被锁定。", retryable=True, kind="resource_busy") from error
        emit_agent_event("tool_error", kind="storage_error")
        return {"error": "无法访问知识库，请检查配置和文件权限。"}
    except (sqlite3.Error, OSError):
        emit_agent_event("tool_error", kind="storage_error")
        return {"error": "无法访问知识库，请检查配置和文件权限。"}


def next_context_usage(
    messages: list[JsonObject], config: Config, retained_knowledge: dict[str, JsonObject],
    history_compression: HistoryCompression,
) -> tuple[int, int | None]:
    """统计尚未加入用户新问题时的下轮模型输入。"""
    knowledge = TurnKnowledge(retained_knowledge)
    configured, instruction, recall_tools = _configure_turn(config, knowledge)
    history = history_compression.project(messages)
    request = model_messages(history, len(history), instruction, knowledge.notes if recall_tools else {})
    return prompt_token_usage(request, [tool for tool, _ in configured], config.model)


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
    indexing: VectorizationSession | None = None,
    checkpoint: JsonObject | None = None,
    save_checkpoint: Callable[[JsonObject], None] | None = None,
) -> Iterator[str | Activity]:
    """流式输出本轮，压缩成功时更新历史，回答完成时提交本轮与研究笔记。"""
    saved = checkpoint or {}
    turn: list[JsonObject] = saved.get("messages", [])
    config = Config(
        arxiv_enabled=arxiv_enabled, retrieval=retrieval, model=model, current_time_enabled=current_time_enabled,
        rag=rag, arxiv_fulltext_enabled=arxiv_fulltext_enabled, google_search_enabled=google_search_enabled,
        context_management=context_management,
    )
    knowledge = TurnKnowledge(saved.get("notes", retained_knowledge))
    if checkpoint is not None:
        knowledge.recalled_sources.update(saved["recalled_sources"])
        knowledge.finish_requested = saved["finish_requested"]
    indexing = indexing if indexing is not None else VectorizationSession()
    for paper_id in saved.get("indexing", []):
        job, _ = schedule_vectorization(rag, paper_id, recover=True)
        indexing.track(job)
    configured, instruction, recall_tools = _configure_turn(config, knowledge, local_files)
    manage_rag_knowledge = bool(recall_tools)
    scoped_tools = recall_tools | {RETAIN_KNOWLEDGE, RELEASE_KNOWLEDGE, FINISH_RESEARCH_TASK} if recall_tools else set()
    handlers = {tool["function"]["name"]: handler for tool, handler in configured}
    remaining = saved.get("remaining", dict.fromkeys(handlers, TOOL_CALLS_PER_TURN))
    disabled_tools = set(saved.get("disabled_tools", []))
    if checkpoint is None and observing_agent():
        emit_agent_event("turn_started", tool_budgets=remaining.copy())
    tools = [tool for tool, _ in configured]
    has_text = saved.get("has_text", False)
    had_notes = manage_rag_knowledge and bool(retained_knowledge)
    scoped_calls = set(saved.get("scoped_calls", []))
    retain_calls = set(saved.get("retain_calls", []))
    closing_for_timeout = saved.get("closing_for_timeout", False)
    active_tools = [] if closing_for_timeout else [tool for tool in tools if tool["function"]["name"] not in disabled_tools]
    context = TurnContext(
        messages, turn, active_tools, saved.get("instruction", instruction), knowledge.notes if manage_rag_knowledge else {},
        background=saved.get("background", []),
    )
    recover_context = history_compression is not None and context_management.compression.enabled
    if recover_context and context_limit is None:
        context_limit = context_window(model)
    parts = []
    resume_at = 0
    overflow = None
    notified: set[VectorizationJob] = set()
    watched_indexing: set[VectorizationJob] = set()
    updates: _BackgroundUpdates = Queue()
    pending_retrievals = {
        row["run_id"]: _RetrievalCall(row["call_id"], row["function"], deferred=True)
        for row in saved.get("pending_retrievals", [])
    }
    retrieval_run_id = saved.get("retrieval_run_id", 0)
    unstarted: list[JsonObject] = saved.get("unstarted", [])
    released = saved.get("released", False)
    last_progress: float | None = None

    def save_progress() -> None:
        if save_checkpoint is None:
            return
        save_checkpoint({
            "messages": turn, "notes": knowledge.notes, "recalled_sources": knowledge.recalled_sources,
            "finish_requested": knowledge.finish_requested, "remaining": remaining, "disabled_tools": sorted(disabled_tools),
            "has_text": has_text, "scoped_calls": sorted(scoped_calls), "retain_calls": sorted(retain_calls),
            "instruction": context.instruction, "background": context.background, "closing_for_timeout": closing_for_timeout,
            "indexing": [job.paper_id for job in indexing.unreported(notified)],
            "pending_retrievals": [{"run_id": run_id, "call_id": job.call_id, "function": job.function}
                                   for run_id, job in pending_retrievals.items()],
            "retrieval_run_id": retrieval_run_id, "unstarted": unstarted, "released": released,
        })

    def made_progress(at: float) -> None:
        nonlocal last_progress
        last_progress = at if last_progress is None else max(last_progress, at)

    def idle_deadline() -> float | None:
        if last_progress is not None and (pending_retrievals or watched_indexing - notified):
            return last_progress + BACKGROUND_IDLE_SECONDS
        return None

    def idle_expired() -> bool:
        deadline = idle_deadline()
        return deadline is not None and monotonic() >= deadline

    def start_retrieval(run_id: int, job: _RetrievalCall) -> None:
        if last_progress is None:
            made_progress(monotonic())
        handler = handlers[job.name]
        if job.name == READ_ARXIV and rag.enabled and rag.paper_fulltext:
            job.indexing = VectorizationSession()
            handler = partial(handler, indexing=job.indexing)
        _submit_retrieval(job.function, handler, run_id, updates)

    def watch_indexing() -> None:
        for job in indexing.unreported(watched_indexing):
            if last_progress is None:
                made_progress(monotonic())
            watched_indexing.add(job)
            job.future.add_done_callback(lambda _, job=job: updates.put((0, monotonic(), job)))

    def store_retrieval_result(run_id: int, job: _RetrievalCall, result: JsonObject, observed_at: float) -> None:
        emit_agent_event("tool_result", name=job.name, id=job.call_id, result=result, executed=True,
                         tool_run_id=run_id, observed_at=observed_at)
        # 压缩会重新构建 turn，按内部标识找到原工具消息。
        message = next(message for message in turn if message.get("pending_retrieval") == run_id)
        message["content"] = json.dumps(result, ensure_ascii=False)
        del message["pending_retrieval"]

    def receive_background(
        *, timeout: float | None = 0, until: int | None = None, wake_on_completion: bool = False,
        persist: bool = True,
    ) -> Iterator[Activity]:
        deadline = None if timeout is None else monotonic() + timeout
        while True:
            idle = idle_deadline()
            deadlines = [value for value in (deadline, idle) if value is not None]
            queue_timeout = max(0, min(deadlines) - monotonic()) if deadlines else None
            try:
                run_id, observed_at, update = updates.get(timeout=queue_timeout)
            except Empty:
                return
            if idle is not None and observed_at > idle:
                return
            if isinstance(update, Activity):
                yield update
            elif isinstance(update, _RetrievalEvent):
                emit_agent_event(update.name, tool_run_id=run_id, observed_at=observed_at, **update.details)
            elif isinstance(update, VectorizationJob):
                result = update.future.result()
                made_progress(observed_at)
                notified.add(update)
                context.background.append(result)
                emit_agent_event("paper_vectorization_completed", result=result, observed_at=observed_at)
                if persist:
                    save_progress()
                state = "已完成" if result["status"] == "indexed" else "失败"
                yield Activity("background", f"{update.paper_id} 正文向量化{state}。")
                if wake_on_completion:
                    return
            else:
                job = pending_retrievals.pop(run_id)
                result = update.result()
                made_progress(observed_at)
                store_retrieval_result(run_id, job, result, observed_at)
                if job.indexing is not None:
                    indexing.adopt(job.indexing)
                    watch_indexing()
                if job.name in recall_tools:
                    knowledge.register_sources(result)
                if result.get("status") == SEARCH_RETRIES_EXHAUSTED and job.name not in disabled_tools:
                    remaining[job.name] = 0
                    disabled_tools.add(job.name)
                    emit_agent_event("tool_disabled", name=job.name)
                    context.tools = [tool for tool, _ in configured if tool["function"]["name"] not in disabled_tools]
                if persist:
                    save_progress()
                if job.deferred:
                    state = "失败" if result.get("error") or result.get("status") == "unavailable" else "已完成"
                    yield Activity("background", f"{job.name} 后台调用{state}。")
                if wake_on_completion or until == run_id:
                    return
            if until is not None and deadline is not None and monotonic() >= deadline:
                return

    def run_tool_calls() -> Iterator[Activity]:
        nonlocal released, retrieval_run_id
        while unstarted:
            yield from receive_background()
            call = unstarted[0]
            function = call["function"]
            name = function["name"]
            if name in scoped_tools:
                scoped_calls.add(call["id"])
            if name == RETAIN_KNOWLEDGE:
                retain_calls.add(call["id"])
            expired = idle_expired()
            executed = not expired and bool(remaining.get(name))
            background = executed and name in RETRIED_TOOLS
            if background:
                retrieval_run_id += 1
            emit_agent_event("tool_call", name=name, id=call["id"], arguments=function["arguments"], executed=executed,
                             tool_run_id=retrieval_run_id if background else None)
            if expired:
                result = {"status": "not_started", "error": "本轮后台任务等待超时，未执行该调用。"}
            elif name not in handlers:
                result = {"error": "该工具未启用或不存在。"}
            elif name in disabled_tools:
                result = {"error": "该工具本轮的重试已耗尽，请使用其他可用来源。"}
            elif not executed:
                result = {"error": f"本轮已达到 {name} 调用次数上限。"}
            else:
                remaining[name] -= 1
                handler = handlers[name]
                if background:
                    job = _RetrievalCall(call["id"], function)
                    pending_retrievals[retrieval_run_id] = job
                    turn.append({
                        "role": "tool", "tool_call_id": call["id"], "pending_retrieval": retrieval_run_id,
                        "content": json.dumps({
                            "status": "pending", "note": "检索仍在后台进行，可继续其他工作。结果会在本轮自动返回，无需重复调用。",
                        }, ensure_ascii=False),
                    })
                    unstarted.pop(0)
                    save_progress()
                    start_retrieval(retrieval_run_id, job)
                    yield from receive_background(timeout=retrieval.foreground_wait_seconds, until=retrieval_run_id)
                    if job := pending_retrievals.get(retrieval_run_id):
                        job.deferred = True
                        emit_agent_event("retrieval_deferred", name=name, tool_run_id=retrieval_run_id)
                        yield Activity("background", f"{name} 正在后台运行，可以继续其他工作。")
                    continue
                result = yield from _run_tool(function, handler)
                finished_at = monotonic()
                if not result.get("error") and result.get("status") not in {"failed", "timeout", "unavailable"}:
                    if idle_expired():
                        yield from receive_background(persist=False)
                    if (deadline := idle_deadline()) is None or finished_at <= deadline:
                        made_progress(finished_at)
            emit_agent_event("tool_result", name=name, id=call["id"], result=result, executed=executed)
            if name in recall_tools:
                knowledge.register_sources(result)
            if name == RELEASE_KNOWLEDGE and result.get("status") == "released":
                released = True
            turn.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })
            unstarted.pop(0)
            save_progress()
        if released:
            turn[:] = _prune_turn(turn, retain_calls, clear_reasoning=True)
            released = False
            save_progress()

    watch_indexing()
    for run_id, job in pending_retrievals.items():
        start_retrieval(run_id, job)
    if pending_retrievals:
        yield from receive_background(timeout=retrieval.foreground_wait_seconds, wake_on_completion=True)
    yield from run_tool_calls()
    while True:
        yield from receive_background()
        awaiting_indexing = watched_indexing - notified
        awaiting_results = bool(awaiting_indexing or pending_retrievals)
        if idle_expired():
            closing_for_timeout = True
            expired_at = monotonic()
            timeout_error = {"status": "timeout", "error": "本轮等待后台任务超时。"}
            timed_out = {
                "retrievals": [{"tool": job.name, "tool_call_id": job.call_id} for job in pending_retrievals.values()],
                "paper_vectorization": sorted(job.paper_id for job in awaiting_indexing),
            }
            emit_agent_event("background_idle_timeout", idle_seconds=BACKGROUND_IDLE_SECONDS,
                             retrieval_count=len(pending_retrievals), vectorization_count=len(awaiting_indexing))
            for run_id, job in pending_retrievals.items():
                store_retrieval_result(run_id, job, timeout_error, expired_at)
            pending_retrievals.clear()
            for job in sorted(awaiting_indexing, key=lambda job: (job.paper_id, job.id)):
                context.background.append({**job.pending(), **timeout_error})
            indexing.acknowledge(awaiting_indexing)
            watched_indexing.difference_update(awaiting_indexing)
            awaiting_results = False
            context.tools = []
            context.instruction += (
                f"\n\n本轮以下后台任务已超时。\n{json.dumps(timed_out, ensure_ascii=False)}\n"
                "请按用户要求的格式，依据已收到的证据直接给出最终回答，并说明未完成的部分。证据不足时请说明暂无法确认。"
            )
            parts.clear()
            resume_at = 0
            context.continuation = ""
            overflow = None
            save_progress()
            yield Activity("background", "后台任务等待超时，正在用已收到的结果完成本轮回答。")
        can_call_tools = not closing_for_timeout and any(remaining.values())
        reasoning_parts = []
        reasoning_field = "reasoning_content" if model.name == DEEPSEEK_MODEL else None
        calls: dict[int, JsonObject] = {}
        finish_reason = None
        context_tokens = None
        context_exhausted = False

        tool_choice = "auto" if can_call_tools else "none"
        include_usage = on_context_usage is not None or (recover_context and context_limit is not None)
        if history_compression is not None:
            request = history_compression.prepare(context, model, context_limit, overflow)
        else:
            if overflow is not None:
                raise overflow
            request = context.assemble(messages)
        overflow = None
        try:
            choices = stream_completion(
                request, context.tools, tool_choice=tool_choice, model=model, include_usage=include_usage,
            )
            for choice in choices:
                if awaiting_results and idle_expired():
                    if close := getattr(choices, "close", None):
                        close()
                    break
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
                    if not awaiting_results and not parts and has_text:
                        yield "\n\n"
                    parts.append(text)
                    if not awaiting_results:
                        has_text = True
                        yield text

                for fragment in delta.get("tool_calls") or ():
                    merge_tool_call(calls, fragment)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                    context_exhausted = bool(choice.get("context_exhausted"))
            if recover_context and finish_reason == "length" and (
                context_exhausted
                or (context_limit is not None and context_tokens is not None and context_tokens >= context_limit)
            ):
                raise ContextLimitError("模型输出已占满上下文容量。")
        except ContextLimitError as error:
            emit_agent_event("context_overflow", phase="continuation" if parts and not awaiting_results else "model")
            if closing_for_timeout:
                raise
            # 已执行的工具调用在 turn 中，未完成的流式工具片段由下次请求重新生成。
            if awaiting_results:
                parts.clear()
            else:
                context.continuation += "".join(parts[resume_at:])
                resume_at = len(parts)
            overflow = ContextLimitError(str(error))
            continue
        except ModelError:
            if not awaiting_results or not idle_expired():
                raise
            parts.clear()
            continue
        finally:
            del request

        if awaiting_results and idle_expired():
            parts.clear()
            continue
        if finish_reason in {"stop", "tool_calls"}:
            emit_agent_event(
                "model_request_completed", continued=bool(context.continuation) and len(parts) > resume_at,
            )

        finishing = not calls and finish_reason != "tool_calls"
        if finishing and awaiting_results:
            if pending_retrievals:
                yield Activity("background", "等待后台检索或论文向量任务，结果返回后继续回答。")
            else:
                yield Activity("background", f"等待 {len(awaiting_indexing)} 个后台论文向量任务，结果返回后继续回答。")
            yield from receive_background(timeout=None, wake_on_completion=True)
            # 工具历史保留。后台结果进入下一次模型请求后，再生成最终回答。
            parts.clear()
            continue

        assistant: JsonObject = {"role": "assistant", "content": "".join(parts)}
        if reasoning_field and (reasoning_parts or tools):
            assistant[reasoning_field] = "".join(reasoning_parts)
        if finishing:
            turn.append(assistant)
            cleaned = _prune_turn(turn, scoped_calls, clear_reasoning=had_notes or bool(scoped_calls))
            if context.background:
                messages[-1] = context.user_with_background(messages[-1])
            messages.extend(cleaned)
            indexing.acknowledge(notified)
            if knowledge.finish_requested:
                indexing.clear()
            if manage_rag_knowledge and retained_knowledge is not None:
                retained_knowledge.clear()
                if not knowledge.finish_requested:
                    retained_knowledge.update(knowledge.notes)
            if on_context_usage is not None:
                on_context_usage(context_tokens)
            emit_agent_event("turn_completed", finish_reason=finish_reason)
            return

        tool_calls = [calls[index] for index in sorted(calls)]
        if not can_call_tools or finish_reason != "tool_calls" or not tool_calls:
            raise ModelError("模型返回了意外或未完成的工具调用。")
        if any(not call["id"] or not call["function"]["name"] for call in tool_calls):
            raise ModelError("模型返回的工具调用缺少标识或名称。")

        if awaiting_results and assistant["content"]:
            if has_text:
                yield "\n\n"
            yield assistant["content"]
            has_text = True
        assistant["tool_calls"] = tool_calls
        turn.append(assistant)
        unstarted.extend(tool_calls)
        parts.clear()
        resume_at = 0
        context.continuation = ""
        save_progress()
        yield from run_tool_calls()
