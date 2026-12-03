import argparse
import sys

from utils.agent import stream_turn
from utils.config import ConfigError, load_arxiv_enabled
from utils.deepseek import DeepSeekError, JsonObject
from utils.terminal import print_message_header, print_reply


def _chat(arxiv_enabled: bool) -> int:
    messages: list[JsonObject] = []
    print("输入 /exit 或按 Ctrl+D 退出。")
    while True:
        print_message_header("用户")
        try:
            prompt = input().strip()
            while not prompt:
                prompt = input().strip()
        except EOFError:
            print()
            return 0
        if prompt == "/exit":
            return 0

        user_message = {"role": "user", "content": prompt}
        request_messages = [*messages, user_message]
        print_message_header("智能体")
        try:
            print_reply(stream_turn(request_messages, arxiv_enabled=arxiv_enabled))
        except DeepSeekError as error:
            print(error, file=sys.stderr)
            continue

        messages = request_messages


def main() -> int:
    parser = argparse.ArgumentParser(description="在终端与智能体流式对话。")
    parser.add_argument("prompt", nargs="?", help="可选的单轮问题")
    args = parser.parse_args()

    try:
        arxiv_enabled = load_arxiv_enabled()
        if args.prompt is None:
            return _chat(arxiv_enabled)

        prompt = args.prompt.strip()
        if not prompt:
            parser.error("请输入问题。")
        messages = [{"role": "user", "content": prompt}]
        print_reply(stream_turn(messages, arxiv_enabled=arxiv_enabled))
    except (ConfigError, DeepSeekError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
