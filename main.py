import argparse
import sys

from utils.deepseek import DeepSeekError, stream_reply
from utils.terminal import print_message_header, print_reply


def _chat() -> int:
    messages: list[dict[str, str]] = []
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
            reply = print_reply(stream_reply(request_messages))
        except DeepSeekError as error:
            print(error, file=sys.stderr)
            continue

        messages.extend((user_message, {"role": "assistant", "content": reply}))


def main() -> int:
    parser = argparse.ArgumentParser(description="在终端与智能体流式对话。")
    parser.add_argument("prompt", nargs="?", help="可选的单轮问题")
    args = parser.parse_args()

    try:
        if args.prompt is None:
            return _chat()

        prompt = args.prompt.strip()
        if not prompt:
            parser.error("请输入问题。")
        print_reply(stream_reply([{"role": "user", "content": prompt}]))
    except DeepSeekError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
