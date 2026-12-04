import argparse
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from tools.litsearch import DATASET, MAX_SEARCHES_PER_QUERY, evaluate, load_litsearch, prepare_litsearch_data
from utils.config import ConfigError, load_config
from utils.llm import ModelError


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / ".litsearch"


def main() -> int:
    parser = argparse.ArgumentParser(description="在 LitSearch 固定语料上测评论文检索。")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help="LitSearch 数据目录，默认 .litsearch。缺失文件会自动下载到该目录",
    )
    parser.add_argument(
        "--mode", choices=("agent", "single-step", "bm25"), default="agent",
        help="agent 运行完整工具循环，single-step 运行原单步模型基线，bm25 直接检索原始问题。默认 agent",
    )
    parser.add_argument(
        "--max-searches", type=int,
        help=f"agent 每题的检索工具调用上限，默认 {MAX_SEARCHES_PER_QUERY}",
    )
    parser.add_argument("--limit", type=int, help="只对数据集的前 N 道问题评分，默认全量")
    parser.add_argument("--output", type=Path, help="将包含逐题结果的 JSON 报告保存到指定路径")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须是正整数。")
    if args.max_searches is not None and (args.mode != "agent" or args.max_searches < 1):
        parser.error("--max-searches 仅用于 agent 模式，且必须是正整数。")

    try:
        config = load_config() if args.mode != "bm25" else None
        corpus_files = prepare_litsearch_data(args.data_dir)
        with closing(sqlite3.connect(":memory:")) as db:
            print("正在索引 LitSearch 论文标题和摘要…", file=sys.stderr, flush=True)
            queries, paper_count = load_litsearch(args.data_dir, db, corpus_files=corpus_files)
            report = {
                "dataset": DATASET,
                "mode": args.mode,
                "corpus_size": paper_count,
                "model": config.model.name if config else None,
                "retrieval": asdict(config.retrieval) if config else None,
                **evaluate(
                    db, queries[:args.limit], config, mode=args.mode,
                    max_searches=args.max_searches or MAX_SEARCHES_PER_QUERY,
                ),
            }
        if args.output:
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ConfigError, ModelError, OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"LitSearch 测评失败。{error}\n")

    summary = {key: value for key, value in report.items() if key != "results"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
