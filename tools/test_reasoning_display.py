import unittest

from rich.markdown import Markdown

from utils.agent import Activity
from utils.reasoning import SummaryStream
from utils.terminal import THOUGHT_PREVIEW_CHARS, _ReplyDisplay


class SummaryStreamTests(unittest.TestCase):
    def test_split_tags_keep_summary_and_answer_separate(self):
        summary = SummaryStream()
        self.assertEqual(summary.feed(" \n<anal"), ("", ""))
        self.assertEqual(summary.feed("ysis_summary>先比较方法"), ("先比较方法", ""))
        self.assertEqual(summary.feed("和证据</analysis_"), ("和证据", ""))
        self.assertEqual(summary.feed("summary>正文"), ("", "正文"))
        self.assertEqual(summary.feed("继续"), ("", "继续"))
        self.assertEqual(summary.finish(), "")

    def test_ordinary_text_and_an_incomplete_opening_are_preserved(self):
        summary = SummaryStream()
        self.assertEqual(summary.feed("<analysis"), ("", ""))
        self.assertEqual(summary.feed(" example>正文"), ("", "<analysis example>正文"))

        ending = SummaryStream()
        self.assertEqual(ending.feed("<analysis_"), ("", ""))
        self.assertEqual(ending.finish(), "<analysis_")


class ReplyDisplayTests(unittest.TestCase):
    def test_activity_has_muted_style_and_does_not_change_the_markdown(self):
        display = _ReplyDisplay()
        display.add(Activity("reasoning", "依据 " * THOUGHT_PREVIEW_CHARS + "最新思考"))
        display.add(Activity("tool", "search_arxiv（arXiv 论文检索）"))
        display.add("**论文摘要**")

        thought, tool, spacer, answer = display.render().renderables
        self.assertTrue(thought.plain.startswith("思考 · "))
        self.assertTrue(thought.plain.endswith("最新思考"))
        self.assertLessEqual(len(thought.plain), THOUGHT_PREVIEW_CHARS + len("思考 · "))
        self.assertEqual(tool.plain, "调用工具 · search_arxiv（arXiv 论文检索）")
        self.assertEqual(thought.style, "dim")
        self.assertEqual(tool.style, "dim")
        self.assertTrue(thought.no_wrap)
        self.assertEqual(spacer.plain, "")
        self.assertIsInstance(answer, Markdown)
        self.assertEqual(display.reply.getvalue(), "**论文摘要**")

    def test_instruct_summary_uses_its_own_label(self):
        display = _ReplyDisplay()
        display.add(Activity("summary", "先查标题和摘要"))
        (thought,) = display.render().renderables
        self.assertEqual(thought.plain, "思路 · 先查标题和摘要")
