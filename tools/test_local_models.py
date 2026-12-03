import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import main
from utils import config, llm
from utils.tools import arxiv


def completion(*choices: dict) -> io.BytesIO:
    rows = [b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n" for choice in choices]
    return io.BytesIO(b"".join(rows) + b"data: [DONE]\n")


class LocalModelTests(unittest.TestCase):
    def test_both_local_models_handle_chat_and_retrieval_without_a_cloud_key(self):
        for model_name in ("Qwen2.5-VL-3B-Instruct", "Qwen3-VL-4B-Instruct"):
            with self.subTest(model=model_name):
                calls = []

                def open_request(request, timeout):
                    self.assertEqual(request.full_url, "http://127.0.0.1:8200/v1/chat/completions")
                    self.assertIsNone(request.get_header("Authorization"))
                    payload = json.loads(request.data)
                    self.assertEqual(payload["model"], model_name)
                    self.assertNotIn("thinking", payload)
                    calls.append(payload)
                    if len(calls) == 1:
                        self.assertEqual(payload["tools"], [arxiv.ARXIV_TOOL])
                        return completion(
                            {"delta": {"tool_calls": [{
                                "index": 0, "id": "call_1", "function": {
                                    "name": "search_arxiv", "arguments": '{"query":"all:search"}'
                                },
                            }]}},
                            {"delta": {}, "finish_reason": "tool_calls"},
                        )
                    if len(calls) == 2:
                        self.assertEqual(payload["response_format"], {"type": "json_object"})
                        self.assertNotIn("tools", payload)
                        return completion({"delta": {"content": '{"rewrite":["semantic search"]}'}})

                    self.assertEqual(payload["messages"][-1]["role"], "tool")
                    self.assertEqual(payload["messages"][-1]["tool_call_id"], "call_1")
                    return completion({"delta": {"content": "检索完成。"}, "finish_reason": "stop"})

                with TemporaryDirectory() as directory:
                    settings = Path(directory) / "config.yaml"
                    settings.write_text(
                        f"model: {model_name}\nlocal_model_url: http://127.0.0.1:8200/v1/\n"
                        "tools:\n  arxiv: true\nretrieval:\n  rewrite: true\n",
                        encoding="utf-8",
                    )
                    with patch.object(config, "CONFIG_FILE", settings), patch.object(
                        llm, "urlopen", side_effect=open_request
                    ), patch.object(llm, "_load_api_key", side_effect=AssertionError), patch.object(
                        arxiv, "_query_arxiv", return_value=[{"title": "Paper A"}]
                    ) as search, patch.object(sys, "argv", ["main.py", "检索论文"]), redirect_stdout(
                        io.StringIO()
                    ) as output:
                        self.assertEqual(main.main(), 0)
                        self.assertEqual(output.getvalue(), "检索完成。\n")

                self.assertEqual(len(calls), 3)
                search.assert_called_once_with('all:"semantic search"', 5, "relevance")

    def test_default_deepseek_connection_uses_its_own_credentials_and_options(self):
        def open_request(request, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "deepseek-flash")
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            return completion({"delta": {"content": "回答"}})

        with patch.object(llm, "_load_api_key", return_value="test-key"), patch.object(
            llm, "urlopen", side_effect=open_request
        ):
            choices = list(llm.stream_completion(
                [{"role": "user", "content": "你好"}], [], tool_choice="none"
            ))
        self.assertEqual(choices, [{"delta": {"content": "回答"}}])
