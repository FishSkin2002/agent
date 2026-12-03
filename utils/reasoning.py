SUMMARY_START = "<analysis_summary>"
SUMMARY_END = "</analysis_summary>"
SUMMARY_INSTRUCTION = (
    f"先在 {SUMMARY_START} 和 {SUMMARY_END} 之间用一两句话说明你的解题或检索思路，"
    "然后给出回答或调用工具。"
)


class SummaryStream:
    """从 Instruct 模型输出开头分离可展示的思路摘要。"""

    def __init__(self) -> None:
        self._state = "start"
        self._pending = ""

    def feed(self, text: str) -> tuple[str, str]:
        if self._state == "answer":
            return "", text

        text = self._pending + text
        self._pending = ""
        if self._state == "start":
            opening = text.lstrip()
            if not opening.startswith(SUMMARY_START):
                if SUMMARY_START.startswith(opening):
                    self._pending = text
                    return "", ""
                self._state = "answer"
                return "", text
            self._state = "summary"
            text = opening[len(SUMMARY_START):]

        summary, closing, answer = text.partition(SUMMARY_END)
        if closing:
            self._state = "answer"
            return summary, answer

        # 保留可能在下一段补全的结束标签，其余思路可以立即显示。
        for length in range(min(len(text), len(SUMMARY_END) - 1), 0, -1):
            if text.endswith(SUMMARY_END[:length]):
                self._pending = text[-length:]
                return text[:-length], ""
        return text, ""

    def finish(self) -> str:
        return self._pending if self._state == "start" else ""
