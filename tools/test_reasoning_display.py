import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from rich.markdown import Markdown

from utils.agent import Activity
from utils.reasoning import SummaryStream
from utils.terminal import _ReplyDisplay, print_reply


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
        analysis = "很长的检索依据\n" * 40 + "准备检索"
        display.add(Activity("reasoning", analysis[:100]))
        display.add(Activity("reasoning", analysis[100:]))
        display.add(Activity("tool", "search_arxiv（arXiv 论文检索）"))
        display.add(Activity("query", '( all:"dense retrieval" )   AND  ( cat:cs.IR )'))
        display.add(Activity("query", '(au:Vaswani OR ti:"paper search") ANDNOT (abs:"cat:cs.IR")'))
        display.add(Activity("reasoning", "检索完成。\n开始比较摘要。"))
        display.add("**论文摘要**")

        thought, tool, query, fallback, resumed, spacer, answer = display.render().renderables
        self.assertEqual(thought.plain, "思考\n" + analysis)
        self.assertEqual(resumed.plain, "思考\n检索完成。\n开始比较摘要。")
        self.assertEqual(tool.plain, "调用工具 · search_arxiv（arXiv 论文检索）")
        self.assertEqual(thought.style, "dim")
        self.assertEqual(tool.style, "dim")
        self.assertTrue(tool.no_wrap)
        self.assertEqual(query.plain, '检索式 · 全部："dense retrieval"    学科：cs.IR')
        self.assertEqual(fallback.plain, '检索式 · 作者：Vaswani 或 标题："paper search" 排除 摘要："cat:cs.IR"')
        self.assertEqual(query.style, "dim")
        self.assertEqual(spacer.plain, "")
        self.assertIsInstance(answer, Markdown)
        self.assertEqual(display.reply.getvalue(), "**论文摘要**")

    def test_query_is_reported_to_stderr_for_redirected_output(self):
        output, diagnostics = StringIO(), StringIO()
        query = 'all:"(cat: [2]) AND \x1b" AND cat:cs.IR'
        with redirect_stdout(output), redirect_stderr(diagnostics):
            reply = print_reply(iter([Activity("query", query), "正文"]))

        self.assertEqual(reply, "正文")
        self.assertEqual(output.getvalue(), "正文\n")
        self.assertEqual(diagnostics.getvalue(), '检索式 · 全部："(cat: [2]) AND \\x1b"    学科：cs.IR\n')

    def test_instruct_summary_uses_its_own_label(self):
        display = _ReplyDisplay()
        display.add(Activity("summary", "先查标题和摘要"))
        (thought,) = display.render().renderables
        self.assertEqual(thought.plain, "思路\n先查标题和摘要")
