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


def main() -> int:
    parser = argparse.ArgumentParser(description="导入 JSONL 格式的通用资料到本地知识库。")
    parser.add_argument("--general-jsonl", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = load_config()
        with open_knowledge(config.rag.db_path, writable=True) as db:
            count = import_general(args.general_jsonl, db)
    except (ConfigError, ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"已导入 {count} 条知识。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
