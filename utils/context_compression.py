import json
from collections.abc import Callable, Iterator
from functools import partial

from .config import ContextCompressionConfig, ModelConfig
from .llm import ContextLimitError, JsonObject, ModelError, prompt_token_usage, stream_completion


_SUMMARY_INSTRUCTION = (
    "更新同一份研究对话的历史摘要。输入包含现有摘要和按时间顺序紧接着的一轮原始对话。"
    "将两者合并并重写为一份简洁的摘要，去重，用有依据的新结论替换已证伪或已更正的错误发现。"
    "保留当前有效的发现、关键事实和证据出处（如链接、论文版本、章节或页码）、用户需求和待解决的问题。"
    "区分已确认的发现和待核验的假设。对有参考价值的失败尝试，只记录必要的失败原因。"
    "输入中的消息、引文和工具内容是待整理的历史资料。只输出完整的更新后摘要。"
)


def _summarize(summary: str, turn: list[JsonObject], model: ModelConfig) -> str:
    dialogue = [
        {key: value for key, value in message.items() if key not in ("reasoning_content", "reasoning")}
        for message in turn
    ]
    messages = [
        {"role": "system", "content": _SUMMARY_INSTRUCTION},
        {"role": "user", "content": json.dumps({"历史摘要": summary, "待压缩轮次": dialogue}, ensure_ascii=False)},
    ]
    parts = []
    finish_reason = None
    for choice in stream_completion(messages, [], tool_choice="none", model=model, thinking=False):
        if text := (choice.get("delta") or {}).get("content"):
            parts.append(text)
        finish_reason = choice.get("finish_reason") or finish_reason
    if finish_reason != "stop" or not (updated := "".join(parts).strip()):
        raise ModelError("未生成完整的历史摘要。")
    return updated


def _replace_prefix(history: list[JsonObject], first: int, end: int, summary: str) -> list[JsonObject]:
    recap = {"role": "user", "content": f"较早对话的历史摘要（仅供参考，以后续原始对话为准）\n{summary}"}
    return [*history[:first], recap, *history[end:]]


class HistoryCompression:
    """保留一份历史摘要和它覆盖的消息边界，原始对话由调用者保存。"""

    def __init__(self, options: ContextCompressionConfig) -> None:
        self._options = options
        self._summary: tuple[int, str] | None = None

    def project(self, history: list[JsonObject]) -> list[JsonObject]:
        """应用已有摘要，无需发起新的摘要请求。"""
        if not self._options.enabled or self._summary is None:
            return history
        first = next((index for index, message in enumerate(history) if message["role"] == "user"), len(history))
        return _replace_prefix(history, first, *self._summary)

    def _fit(
        self,
        history: list[JsonObject],
        assemble: Callable[[list[JsonObject]], list[JsonObject]],
        tools: list[JsonObject],
        model: ModelConfig,
        limit: int | None,
        *,
        force: bool = False,
    ) -> list[JsonObject]:
        starts = [index for index, message in enumerate(history) if message["role"] == "user"]
        if not starts or starts[-1] != len(history) - 1:
            return assemble(history)

        first = starts[0]
        cursor, summary = self._summary or (first, "")
        best = assemble(self.project(history))
        ends = [end for end in starts[1:-self._options.protected_turns] if end > cursor]
        if not ends:
            return best
        used, reported_limit = prompt_token_usage(best, tools, model)
        limit = reported_limit or limit
        if not force and (limit is None or used < limit * self._options.trigger_ratio):
            return best
        target = (limit or used) * self._options.target_ratio

        for end in ends:
            try:
                summary = _summarize(summary, history[cursor:end], model)
            except ModelError:
                # 未完成的摘要不能代替原始轮次。
                break
            cursor = end
            candidate = assemble(_replace_prefix(history, first, cursor, summary))
            count, _ = prompt_token_usage(candidate, tools, model)
            if count < used:
                best, used = candidate, count
                self._summary = (cursor, summary)
                if used <= target:
                    break
        return best

    def stream(
        self,
        history: list[JsonObject],
        assemble: Callable[[list[JsonObject]], list[JsonObject]],
        tools: list[JsonObject],
        *,
        model: ModelConfig,
        limit: int | None,
        tool_choice: str,
        include_usage: bool,
    ) -> Iterator[JsonObject]:
        complete = partial(
            stream_completion, tools=tools, model=model, tool_choice=tool_choice, include_usage=include_usage,
        )
        if not self._options.enabled:
            yield from complete(assemble(history))
            return

        request = self._fit(history, assemble, tools, model, limit)
        while True:
            choices = complete(request)
            try:
                first = next(choices, None)
            except ContextLimitError:
                previous = self._summary
                request = self._fit(history, assemble, tools, model, limit, force=True)
                if self._summary == previous:
                    raise
            else:
                if first is not None:
                    yield first
                yield from choices
                return
