import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from ..config import ConfigError, load_config
from ..document import Passage
from .chunking import split_passages
from ..tools.google import parse_date
from .knowledge import Document, open_knowledge, save_document


def import_general(path: Path, db: sqlite3.Connection) -> int:
    count = 0
    with path.open(encoding="utf-8-sig") as source, db:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("每行需要一个 JSON 对象。")
                title, text = record.get("title"), record.get("text")
                if not isinstance(title, str) or not title.strip() or not isinstance(text, str) or not text.strip():
                    raise ValueError("title 和 text 必须是非空文本。")
                url = record.get("url", "")
                key = record.get("id", url or title)
                news = record.get("news", False)
                if not isinstance(url, str) or not isinstance(key, str) or not key.strip() or type(news) is not bool:
                    raise ValueError("id、url 必须是文本，news 必须是布尔值。")
                after = parse_date(record.get("published_at"))
                updated = parse_date(record.get("source_updated_at"))
            except ValueError as error:
                raise ValueError(f"通用语料第 {line_number} 行：{error}") from error
            identifier = "local:" + hashlib.sha256(key.encode()).hexdigest()
            document = Document(
                id=identifier,
                kind="general",
                title=title.strip(),
                summary=text.strip(),
                url=url,
                published_at=after.isoformat() if after else None,
                source_updated_at=updated.isoformat() if updated else None,
                metadata={"news": news, "source": "local_import", "evidence_type": "document_text"},
            )
            save_document(db, document, split_passages([Passage(document.summary, document.title)]))
            count += 1
    return count


def import_litsearch(directory: Path, db: sqlite3.Connection, *, limit: int | None = None, fulltext: bool = False) -> int:
    from pyarrow.parquet import ParquetFile

    shards = sorted((directory / "corpus_clean").glob("full-*.parquet"))
    if not shards:
        raise ValueError("未找到 LitSearch corpus_clean/full-*.parquet。")
    fields = ["corpusid", "title", "abstract"] + (["full_paper"] if fulltext else [])
    count = 0
    with db:
        for path in shards:
            for batch in ParquetFile(path).iter_batches(batch_size=128, columns=fields):
                for record in batch.to_pylist():
                    identifier = f"litsearch:{record['corpusid']}"
                    title = record["title"] or identifier
                    document = Document(
                        id=identifier,
                        kind="paper",
                        title=title,
                        summary=record["abstract"] or "",
                        metadata={"source": "LitSearch", "corpus_id": record["corpusid"]},
                    )
                    body = record.get("full_paper") or ""
                    chunks = split_passages([Passage(body)]) if body.strip() else None
                    save_document(db, document, chunks)
                    count += 1
                    if limit is not None and count >= limit:
                        return count
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="导入通用资料或 LitSearch 到本地知识库。")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--general-jsonl", type=Path)
    sources.add_argument("--litsearch-dir", type=Path)
    parser.add_argument("--limit", type=int, help="限制导入的 LitSearch 论文数。")
    parser.add_argument("--fulltext", action="store_true", help="建立 LitSearch 正文的本地关键词索引。")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零。")
    if args.general_jsonl is not None and (args.limit is not None or args.fulltext):
        parser.error("--limit 和 --fulltext 适用于 LitSearch。")
    try:
        config = load_config()
        with open_knowledge(config.rag.db_path, writable=True) as db:
            if args.general_jsonl is not None:
                count = import_general(args.general_jsonl, db)
            else:
                count = import_litsearch(args.litsearch_dir, db, limit=args.limit, fulltext=args.fulltext)
    except (ConfigError, ImportError, ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"已导入 {count} 条知识。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
