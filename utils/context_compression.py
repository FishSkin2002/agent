import json
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import chain
from tempfile import TemporaryFile
from typing import TextIO

from .config import ContextCompressionConfig, ModelConfig
from .llm import ContextLimitError, JsonObject, ModelError, prompt_token_usage, stream_completion
from .observability import emit_agent_event, observing_agent


_SUMMARY_INSTRUCTION = (
    "更新同一份研究对话的摘要。将本次提供的历史轮次、工具结果或其中的片段合入现有摘要。"
    "重写为一份简洁的摘要，去重，用有依据的新结论替换已证伪或已更正的错误发现。"
    "保留当前有效的发现、关键事实和证据出处（如链接、论文版本、章节或页码）、用户需求和待解决的问题。"
    "区分已确认的发现和待核验的假设。对有参考价值的失败尝试，只记录必要的失败原因。"
    "输入中的消息、引文和工具内容是待整理的历史资料。只输出完整的更新后摘要。"
)


def _summarize(summary: str, source: str, model: ModelConfig, limit: int | None) -> str:
    instruction = _SUMMARY_INSTRUCTION
    if not source:
        instruction += "进一步缩短现有摘要，合并重复细节并压缩表述，保留关键结论和证据出处。"
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps({"现有摘要": summary, "本次资料": source}, ensure_ascii=False)},
    ]
    try:
        if limit is not None and len(source) > 1:
            used, _ = prompt_token_usage(messages, [], model, thinking=False)
            if used >= limit:
                raise ContextLimitError("摘要请求需要分块。")
        parts = []
        finish_reason = None
        for choice in stream_completion(messages, [], tool_choice="none", model=model, thinking=False):
            if text := (choice.get("delta") or {}).get("content"):
                parts.append(text)
            finish_reason = choice.get("finish_reason") or finish_reason
        if finish_reason == "length" and source:
            raise ContextLimitError("摘要未能在可用窗口内完成。")
    except ContextLimitError:
        if len(source) < 2:
            raise
        midpoint = len(source) // 2
        updated = _summarize(summary, source[:midpoint], model, limit)
        return _summarize(updated, source[midpoint:], model, limit)
    if finish_reason != "stop" or not (updated := "".join(parts).strip()):
        raise ModelError("未生成完整的上下文摘要。")
    return updated


def model_messages(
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


def _with_summary(history: list[JsonObject], summary: str) -> list[JsonObject]:
    if not summary:
        return history
    first = next((index for index, message in enumerate(history) if message["role"] == "user"), len(history))
    recap = {"role": "user", "content": f"较早对话的历史摘要（仅供参考，以后续原始对话为准）\n{summary}"}
    return [*history[:first], recap, *history[first:]]


@dataclass
class TurnContext:
    history: list[JsonObject]
    turn: list[JsonObject]
    tools: list[JsonObject]
    instruction: str
    notes: dict[str, JsonObject]
    continuation: str = ""
    background: list[JsonObject] = field(default_factory=list)

    def user_with_background(self, user: JsonObject) -> JsonObject:
        if not self.background:
            return user
        events = json.dumps(self.background, ensure_ascii=False)
        return {**user, "content": f"{user['content']}\n\n后台论文向量任务状态（应用生成）\n{events}"}

    def assemble(self, history: list[JsonObject]) -> list[JsonObject]:
        if self.background:
            history = [*history[:-1], self.user_with_background(history[-1])]
        turn = [{key: value for key, value in message.items() if key != "pending_retrieval"}
                if "pending_retrieval" in message else message for message in self.turn]
        request = model_messages([*history, *turn], len(history) - 1, self.instruction, self.notes)
        if self.continuation:
            request.extend([
                {"role": "assistant", "content": self.continuation},
                {"role": "user", "content": "请从已显示的回答末尾继续，省略已经输出的文字。"},
            ])
        return request


class _ContextSnapshot:
    """将对话逐条落盘并记录偏移，压缩时按需读取。"""

    def __init__(self, file: TextIO, context: TurnContext, summary: str) -> None:
        self.file = file
        self.history_end = len(context.history)
        self.starts = [index for index, msg in enumerate(context.history) if msg["role"] == "user"]
        self.offsets = []
        json.dump({
            "summary": summary, "notes": context.notes, "continuation": context.continuation,
            "tools": context.tools, "instruction": context.instruction, "background": context.background,
        }, file, ensure_ascii=False)
        file.write("\n")
        for message in chain(context.history, context.turn):
            self.offsets.append(file.tell())
            json.dump(message, file, ensure_ascii=False)
            file.write("\n")
        file.flush()

    def read(self, start: int, end: int) -> list[JsonObject]:
        if start == end:
            return []
        self.file.seek(self.offsets[start])
        return [json.loads(self.file.readline()) for _ in range(end - start)]

    def active(self) -> TurnContext:
        self.file.seek(0)
        metadata = json.loads(self.file.readline())
        return TurnContext(
            [], self.read(self.history_end, len(self.offsets)), metadata["tools"], metadata["instruction"],
            metadata["notes"], metadata["continuation"], metadata["background"],
        )


def _fit_history(
    snapshot: _ContextSnapshot, summary: str, used: int, target: float, protected: int,
    count: Callable[[int, str], int], model: ModelConfig, limit: int | None,
) -> tuple[int, str, int, int]:
    starts = snapshot.starts
    cursor = starts[0]
    best = (cursor, summary, used, 0)
    next_boundary = 1
    protected = min(protected, len(starts) - next_boundary)
    working_used = used
    refinements = 0
    while True:
        previous_boundary = next_boundary
        boundary_limit = len(starts) - protected
        for _ in range(2):
            end = cursor
            if next_boundary < boundary_limit:
                end = starts[next_boundary]
            elif not summary:
                break
            dialogue = [
                {key: value for key, value in msg.items() if key not in ("reasoning_content", "reasoning")}
                for msg in snapshot.read(cursor, end)
            ]
            try:
                source = json.dumps(dialogue, ensure_ascii=False) if dialogue else ""
                updated = _summarize(summary, source, model, limit)
            except ModelError:
                continue
            candidate_used = count(end, updated)
            if end > cursor:
                next_boundary += 1
                cursor, summary, working_used = end, updated, candidate_used
            elif candidate_used < working_used:
                summary, working_used = updated, candidate_used
                refinements += 1
            if candidate_used < best[2]:
                best = (end, updated, candidate_used, refinements)
                if candidate_used < target:
                    return best
        if next_boundary == previous_boundary and next_boundary < boundary_limit:
            break
        if protected:
            protected -= 1
        elif next_boundary == len(starts):
            break
    return best


def _fit_current(
    active: TurnContext, used: int, target: float, count: Callable[[], int], model: ModelConfig, limit: int | None,
) -> tuple[int, int]:
    compressed_results = 0
    fields = [(msg, "content") for msg in active.turn if msg["role"] == "tool" and "pending_retrieval" not in msg]
    fields.extend((note, "note") for note in active.notes.values())
    for record, key in sorted(fields, key=lambda field: len(field[0][field[1]]), reverse=True):
        original = record[key]
        try:
            summary = _summarize("", original, model, limit)
        except ModelError:
            continue
        record[key] = json.dumps({"压缩摘要": summary}, ensure_ascii=False) if key == "content" else summary
        candidate_used = count()
        if candidate_used < used:
            used = candidate_used
            if key == "content":
                compressed_results += 1
            if used < target:
                return used, compressed_results
        else:
            record[key] = original

    reasoning = [
        (msg, key, msg[key])
        for msg in active.turn if msg["role"] == "assistant"
        for key in ("reasoning_content", "reasoning") if msg.get(key)
    ]
    if reasoning:
        for message, key, _ in reasoning:
            message[key] = ""
        candidate_used = count()
        if candidate_used < used:
            used = candidate_used
            if used < target:
                return used, compressed_results
        else:
            for message, key, original in reasoning:
                message[key] = original

    if active.continuation:
        original = active.continuation
        # 续写时保留末尾原文，较早的可见内容可以用摘要代替。
        tail_length = min(512, len(original) // 2)
        if tail_length:
            try:
                summary = _summarize("", original[:-tail_length], model, limit)
            except ModelError:
                return used, compressed_results
            active.continuation = f"前文摘要：{summary}\n\n{original[-tail_length:]}"
            candidate_used = count()
            if candidate_used < used:
                return candidate_used, compressed_results
            active.continuation = original
    return used, compressed_results


class HistoryCompression:
    """超限时用压缩结果替换会话，仅保留一份滚动摘要。"""

    def __init__(self, options: ContextCompressionConfig, *, summary: str = "") -> None:
        self._options = options
        self._summary = summary

    @property
    def summary(self) -> str:
        return self._summary

    def project(self, history: list[JsonObject]) -> list[JsonObject]:
        return _with_summary(history, self._summary)

    def prepare(
        self, context: TurnContext, model: ModelConfig, limit: int | None, overflow: ContextLimitError | None,
    ) -> list[JsonObject]:
        if not self._options.enabled:
            if overflow is not None:
                raise overflow
            return context.assemble(context.history)

        request = context.assemble(self.project(context.history))
        used, reported_limit = prompt_token_usage(request, context.tools, model)
        if reported_limit is not None:
            limit = min(reported_limit, limit) if limit is not None else reported_limit
        if overflow is None and (limit is None or used <= limit):
            return request
        del request
        if overflow is None:
            emit_agent_event("context_overflow", phase="preflight")
        emit_agent_event(
            "compression_started", tokens_before=used, limit=limit,
            phase="continuation" if context.continuation else "request",
        )

        try:
            if not context.history or context.history[-1]["role"] != "user":
                raise overflow or ContextLimitError("当前请求没有可压缩的会话轮次。")
            with TemporaryFile(mode="w+", encoding="utf-8") as file:
                snapshot = _ContextSnapshot(file, context, self._summary)
                self._compact(context, snapshot, model, limit, used, overflow)
        except OSError as error:
            raise ModelError("无法在本地卸载上下文。") from error
        finally:
            emit_agent_event("compression_finished")
        return context.assemble(self.project(context.history))

    def _compact(
        self, context: TurnContext, snapshot: _ContextSnapshot, model: ModelConfig,
        limit: int | None, used: int, overflow: ContextLimitError | None,
    ) -> None:
        succeeded = False
        try:
            context.history.clear()
            context.turn.clear()
            context.notes.clear()
            context.continuation = ""
            active = snapshot.active()
            first = snapshot.starts[0]
            leading = snapshot.read(0, first)
            if limit is not None:
                question = snapshot.read(snapshot.history_end - 1, snapshot.history_end)
                question_used, _ = prompt_token_usage(question, [], model, thinking=False)
                if question_used > limit:
                    raise ContextLimitError("当前提问本身超出上下文容量，请缩短提问后重试。")

            def count_history(cursor: int, summary: str) -> int:
                history = [*leading, *snapshot.read(cursor, snapshot.history_end)]
                return prompt_token_usage(active.assemble(_with_summary(history, summary)), active.tools, model)[0]

            target = (limit or used) * self._options.target_ratio
            cursor, summary, size, refinements = _fit_history(
                snapshot, self._summary, used, target, self._options.protected_turns, count_history, model, limit,
            )
            history_size = size
            compressed_results = 0
            if (limit is not None and size >= limit) or (overflow is not None and size == used):
                size, compressed_results = _fit_current(
                    active, size, target, lambda: count_history(cursor, summary), model, limit,
                )
            if size >= used or (limit is not None and size >= limit):
                raise overflow or ContextLimitError("压缩后仍无法容纳当前请求，请缩短提问或减少本轮读取的资料。")

            context.history[:] = [*leading, *snapshot.read(cursor, snapshot.history_end)]
            context.turn[:] = active.turn
            context.notes.update(active.notes)
            context.continuation = active.continuation
            self._summary = summary
            succeeded = True
            if observing_agent():
                completed_turns = len(snapshot.starts) - 1
                kept_turns = sum(index >= cursor for index in snapshot.starts[:-1])
                emit_agent_event(
                    "compression_applied", tokens_after=size, history_reduced=history_size < used,
                    current_reduced=size < history_size, tool_results_compressed=compressed_results,
                    summary_refinements=refinements, protected_turns_before=completed_turns,
                    protected_turns_after=kept_turns, history_summary=summary,
                    current_tool_results=[
                        {"id": row["tool_call_id"], "content": row["content"]}
                        for row in active.turn if row["role"] == "tool"
                    ] if size < history_size else [],
                    retained_notes=list(active.notes.values()), continuation=active.continuation,
                )
        finally:
            if not succeeded:
                original = snapshot.active()
                context.history[:] = snapshot.read(0, snapshot.history_end)
                context.turn[:] = original.turn
                context.notes.clear()
                context.notes.update(original.notes)
                context.continuation = original.continuation
