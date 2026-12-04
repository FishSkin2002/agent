import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from utils.config import Config, RetrievalOptions
from utils.llm import JsonObject, merge_tool_call, stream_completion
from utils.tools.arxiv import arxiv_tool
from utils.tools.retrieval import EmbeddingError, build_search_plan, rank_passages


DATASET = "princeton-nlp/LitSearch"
QUERY_COUNT = 597
PAPER_COUNT = 64_183
CUTOFFS = (5, 20)
SEARCH_LITSEARCH = "search_litsearch"
STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i in is it me "
    "my of on or our should that the their them they this to was were what when where which who why "
    "will with would you your".split()
)


@dataclass(frozen=True)
class Query:
    row: int
    text: str
    specificity: int
    gold_ids: tuple[int, ...]


@dataclass(frozen=True)
class SearchResult:
    corpus_ids: list[int]
    steps: tuple[str, ...] = ()
    error: str | None = None
    note: str | None = None


def load_litsearch(directory: Path, db: sqlite3.Connection) -> tuple[list[Query], int]:
    try:
        from pyarrow.parquet import ParquetFile, read_table
    except ImportError as error:
        raise ValueError("读取 LitSearch 需要 PyArrow，请按 docs/litsearch.md 安装依赖。") from error

    query_file = directory / "query/full-00000-of-00001.parquet"
    corpus_files = sorted((directory / "corpus_clean").glob("full-*.parquet"))
    if not query_file.is_file() or not corpus_files:
        raise ValueError(f"{directory} 缺少 LitSearch 的 query 或 corpus_clean，请按 docs/litsearch.md 准备数据。")

    rows = read_table(query_file, columns=["query", "specificity", "corpusids"]).to_pylist()
    if len(rows) != QUERY_COUNT:
        raise ValueError(f"LitSearch 应有 {QUERY_COUNT} 道查询，读取到 {len(rows)} 道。")
    queries = [
        Query(index, row["query"], row["specificity"], tuple(sorted(set(row["corpusids"]))))
        for index, row in enumerate(rows)
    ]

    db.execute("CREATE VIRTUAL TABLE papers USING fts5(title, abstract, tokenize='porter unicode61')")
    for path in corpus_files:
        for batch in ParquetFile(path).iter_batches(columns=["corpusid", "title", "abstract"]):
            db.executemany(
                "INSERT INTO papers(rowid, title, abstract) VALUES (?, ?, ?)",
                ((row["corpusid"], row["title"] or "", row["abstract"] or "") for row in batch.to_pylist()),
            )
    paper_count = db.execute("SELECT count(*) FROM papers").fetchone()[0]
    if paper_count != PAPER_COUNT:
        raise ValueError(f"LitSearch 应有 {PAPER_COUNT} 篇论文，读取到 {paper_count} 篇。")
    return queries, paper_count


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _fts_phrase(text: str, field: str = "all") -> str:
    words = " ".join(_words(text))
    if not words:
        return ""
    phrase = f'"{words}"'
    return f"abstract : {phrase}" if field == "abs" else phrase


def _query_expression(query: str) -> str:
    words = list(dict.fromkeys(_words(query)))
    keywords = [word for word in words if word not in STOP_WORDS]
    return " OR ".join(f'"{word}"' for word in (keywords or words))


def _candidates(db: sqlite3.Connection, expression: str) -> list[tuple[int, str, str]]:
    if not expression:
        return []
    return db.execute(
        "SELECT rowid, title, abstract FROM papers WHERE papers MATCH ? "
        "ORDER BY bm25(papers), rowid LIMIT ?",
        (expression, max(CUTOFFS)),
    ).fetchall()


def _search_tool(config: Config) -> JsonObject:
    arxiv_properties = arxiv_tool(config.retrieval)["function"]["parameters"]["properties"]
    properties = {"query": {
        "type": "string",
        "description": "Use English keywords to look for the requested papers by title and abstract.",
        "minLength": 1,
        "maxLength": 1000,
    }}
    if "preparation" in arxiv_properties:
        properties["preparation"] = arxiv_properties["preparation"]
    return {
        "type": "function",
        "function": {
            "name": SEARCH_LITSEARCH,
            "description": "Search paper titles and abstracts in the LitSearch corpus by relevance.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def _search_arguments(question: str, config: Config, tool: JsonObject) -> JsonObject:
    messages = [
        {"role": "system", "content": (
            "Retrieve papers for the user's literature search question. Call search_litsearch once "
            "and fill in the applicable preparation fields from the tool schema."
        )},
        {"role": "user", "content": question},
    ]
    calls: dict[int, JsonObject] = {}
    finish_reason = None
    for choice in stream_completion(messages, [tool], tool_choice="auto", model=config.model):
        for fragment in (choice.get("delta") or {}).get("tool_calls") or ():
            merge_tool_call(calls, fragment)
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

    if finish_reason != "tool_calls" or len(calls) != 1:
        raise ValueError("模型应返回一次完整的 LitSearch 工具调用。")
    function = next(iter(calls.values()))["function"]
    if function["name"] != SEARCH_LITSEARCH:
        raise ValueError("模型返回了未知的检索工具。")
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError as error:
        raise ValueError("模型返回的检索参数不是有效的 JSON。") from error
    properties = tool["function"]["parameters"]["properties"]
    if not isinstance(arguments, dict) or arguments.keys() - properties.keys():
        raise ValueError("模型返回的检索参数与工具定义不符。")
    query = arguments.get("query")
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000 or not _words(query):
        raise ValueError("模型应提供 1 至 1000 个字符的检索词。")
    if not isinstance(arguments.get("preparation", {}), dict):
        raise ValueError("模型返回的 preparation 必须是 JSON 对象。")
    return arguments


def _retrieve(
    db: sqlite3.Connection, query: str, preparation: JsonObject, options: RetrievalOptions,
) -> SearchResult:
    expression = _query_expression(query)
    plan = build_search_plan(
        expression, preparation, options, use_hyde=options.hyde,
        format_phrase=_fts_phrase,
    )
    papers = _candidates(db, plan.query)
    steps = plan.query_steps
    if not papers and plan.query != expression:
        papers = _candidates(db, expression)
        steps = ()

    note = None
    if plan.hypothetical_abstract and len(papers) > 1:
        passages = [f"{title}\n{abstract}" for _, title, abstract in papers]
        try:
            order = rank_passages(plan.hypothetical_abstract, passages)
        except EmbeddingError as error:
            note = f"{error} 已按 BM25 顺序计分。"
        else:
            papers = [papers[index] for index in order]
            steps += ("hyde_rerank",)
    return SearchResult([paper_id for paper_id, _, _ in papers], steps=steps, note=note)


def _score(query: Query, result: SearchResult) -> JsonObject:
    gold_ids = set(query.gold_ids)
    return {
        "row": query.row,
        "query": query.text,
        "specificity": "specific" if query.specificity == 1 else "broad",
        "gold_ids": list(query.gold_ids),
        "retrieved_ids": result.corpus_ids,
        "retrieval_steps": list(result.steps),
        "error": result.error,
        "note": result.note,
        **{
            f"recall@{cutoff}": len(gold_ids.intersection(result.corpus_ids[:cutoff])) / (len(gold_ids) or 1)
            for cutoff in CUTOFFS
        },
    }


def evaluate(db: sqlite3.Connection, queries: list[Query], config: Config | None) -> JsonObject:
    tool = _search_tool(config) if config else None
    options = config.retrieval if config else RetrievalOptions()
    results = []
    for index, query in enumerate(queries, 1):
        arguments: JsonObject = {"query": query.text}
        try:
            if config is not None and tool is not None:
                arguments = _search_arguments(query.text, config, tool)
        except ValueError as error:
            result = SearchResult([], error=str(error))
        else:
            result = _retrieve(db, arguments["query"], arguments.get("preparation", {}), options)
        results.append(_score(query, result))
        if index == 1 or index % 25 == 0 or index == len(queries):
            print(f"已评分 {index}/{len(queries)}", file=sys.stderr, flush=True)

    groups = {
        "all": results,
        "specific": [result for result in results if result["specificity"] == "specific"],
        "broad": [result for result in results if result["specificity"] == "broad"],
    }
    return {
        "metrics": {
            name: {
                "queries": len(group),
                **{
                    f"recall@{cutoff}": mean(result[f"recall@{cutoff}"] for result in group) if group else None
                    for cutoff in CUTOFFS
                },
            }
            for name, group in groups.items()
        },
        "tool_call_errors": sum(result["error"] is not None for result in results),
        "embedding_fallbacks": sum(result["note"] is not None for result in results),
        "results": results,
    }
