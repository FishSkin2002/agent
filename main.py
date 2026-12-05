import argparse
import sys

from utils.agent import next_context_usage, stream_turn
from utils.config import Config, ConfigError, load_config
from utils.context_compression import HistoryCompression
from utils.llm import JsonObject, ModelError, context_window
from utils.rag.vectorization import VectorizationSession, resume_vectorization
from utils.terminal import print_message_header, print_reply
from utils.tools.local_file import mentioned_local_files


def _chat(config: Config) -> int:
    resume_vectorization(config.rag)
    messages: list[JsonObject] = []
    retained_knowledge: dict[str, JsonObject] = {}
    indexing = VectorizationSession()
    history_compression = HistoryCompression(config.context_management.compression)
    limit = context_window(config.model)

    print("输入 /exit 或按 Ctrl+D 退出。")
    if config.rag.enabled and config.context_management.rag_knowledge:
        print("输入 /end-task 结束当前研究并清空保留的证据。")
    while True:
        used, reported_limit = next_context_usage(messages, config, retained_knowledge, history_compression)
        if limit is None:
            limit = reported_limit
        print_message_header("用户", context=(used, limit))
        try:
            prompt = input().strip()
            while not prompt:
                prompt = input().strip()
        except EOFError:
            print()
            return 0
        if prompt == "/exit":
            return 0
        if prompt == "/end-task":
            retained_knowledge.clear()
            indexing.clear()
            print("已清空当前研究任务保留的证据。")
            continue

        messages.append({"role": "user", "content": prompt})
        print_message_header("智能体")
        try:
            reply = stream_turn(
                messages, arxiv_enabled=config.arxiv_enabled,
                retrieval=config.retrieval, model=config.model,
                current_time_enabled=config.current_time_enabled, rag=config.rag,
                arxiv_fulltext_enabled=config.arxiv_fulltext_enabled,
                google_search_enabled=config.google_search_enabled,
                local_files=mentioned_local_files(prompt),
                context_management=config.context_management, retained_knowledge=retained_knowledge,
                history_compression=history_compression, context_limit=limit,
                indexing=indexing,
            )
            print_reply(reply)
        except ModelError as error:
            if messages and messages[-1]["role"] == "user":
                messages.pop()
            print(error, file=sys.stderr)
            continue

        if limit is None:
            limit = context_window(config.model)


def main() -> int:
    parser = argparse.ArgumentParser(description="在终端与智能体流式对话。")
    parser.add_argument("--config", metavar="名称", help="configs/ 下的配置名称或 YAML 文件名（默认 default）")
    parser.add_argument("prompt", nargs="?", help="可选的单轮问题")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if args.prompt is None:
            return _chat(config)

        prompt = args.prompt.strip()
        if not prompt:
            parser.error("请输入问题。")
        resume_vectorization(config.rag)
        messages = [{"role": "user", "content": prompt}]
        reply = stream_turn(
            messages, arxiv_enabled=config.arxiv_enabled,
            retrieval=config.retrieval, model=config.model,
            current_time_enabled=config.current_time_enabled, rag=config.rag,
            arxiv_fulltext_enabled=config.arxiv_fulltext_enabled,
            google_search_enabled=config.google_search_enabled,
            local_files=mentioned_local_files(prompt),
            context_management=config.context_management,
            history_compression=HistoryCompression(config.context_management.compression),
        )
        print_reply(reply)
    except (ConfigError, ModelError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
