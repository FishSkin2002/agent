# Agent

以下命令在项目根目录运行。

```bash
python -m pip install -r requirements.txt
```

## `main.py`

```bash
python main.py
python main.py "找几篇关于零样本稠密检索的论文"
```

第一条开启多轮对话，输入 `/exit` 或按 `Ctrl+D` 退出。第二条回答一次后退出。模型和检索选项读取 [config.yaml](config.yaml)。

默认对话模型 `deepseek-flash` 使用 `DEEPSEEK_API_KEY`。将 `retrieval.hyde` 设为 `true` 后，HyDE 会将假设摘要和候选论文的标题、摘要发送给阿里云百炼 `text-embedding-v4`，通过向量相似度重排候选。API Key 可放在项目根目录的 `.env`，也可设置为同名环境变量。

```dotenv
DEEPSEEK_API_KEY=你的DeepSeek密钥
DASHSCOPE_API_KEY=你的百炼密钥
```

百炼默认使用华北 2（北京）的兼容接口。使用其他地域或业务空间专属域名时，将 `DASHSCOPE_BASE_URL` 设为控制台提供的、以 `/compatible-mode/v1` 结尾的 Base URL。 [百炼 Embedding 接口文档](https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai/)

## 三级知识库

在 [config.yaml](config.yaml) 中将 `rag.enabled` 设为 `true`，再按需开关三个层级。知识库默认使用项目目录下的 `.rag/knowledge.sqlite3`。本地检索按文档的发布日期筛选，每条结果包含入库时间和可用的来源核验时间。

- 一级通用知识可从本地 JSONL 导入。开启 `rag.google_search` 后，可使用 SerpApi 的 Google 网页和新闻搜索。将 `SERPAPI_API_KEY` 写入项目根目录的 `.env` 或同名环境变量。工具读取检索摘要，用户需要长期保存时由 Agent 选择入库。
- 二级检索论文标题、摘要和可用的关键词或分类。可以导入 LitSearch 语料，也会收录通过 arXiv 原文工具选中入库的论文。
- 三级按问题检索论文正文。选择入库时先保存原文切片，再通过现有百炼接口生成向量。向量服务暂时不可用时，原文可按关键词搜索，再次入库会补齐向量。
- `tools.current_time` 控制时间工具。它只提供系统当前时刻，接受 `UTC` 或 `Asia/Shanghai`。时效相关问题可以结合时间与来源核验状态按需重查。

本地 JSONL 每行一个对象，包含 `title` 和 `text`，可提供 `id`、`url`、`published_at`、`source_updated_at` 和 `news`。日期为 `YYYY-MM-DD`。

```bash
python -m utils.tools.import_knowledge --general-jsonl knowledge.jsonl
python -m utils.tools.import_knowledge --litsearch-dir .litsearch
python -m utils.tools.import_knowledge --litsearch-dir .litsearch --fulltext --limit 100
```

LitSearch 的 `--fulltext` 选项建立本地正文关键词索引。arXiv 原文的向量入库单独使用百炼。

### 论文原文对比

`tools.arxiv_fulltext` 独立控制 `read_arxiv_paper`，可根据指定的 arXiv ID 读取 HTML 或 PDF。做对比时，保持该工具开启，固定论文版本、模型和问题，再切换 `rag.enabled`。

- 关闭 RAG 时，工具把整篇可提取的正文按原顺序发给模型。多轮对话会保留全文工具消息。模型显式报告上下文超限时，程序提示该样本无法整篇送入。
- 开启 RAG 且开启三级正文检索时，工具只返回与问题相关的片段。关闭三级正文检索会使用全文读取。

## `eval_litsearch.py`

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode single-step --limit 10
python eval_litsearch.py --mode agent --max-searches 5 --limit 10 --output .litsearch/agent-preview.json
```

- `--mode agent` 是默认模式，用完整检索循环和 Agent 提交的排名评分。`--max-searches` 默认每题最多 5 次工具调用。
- `--mode single-step` 运行单步模型基线。`--mode bm25` 使用原始问题做本地检索。
- `--data-dir` 指定包含 `query/` 和 `corpus_clean/` 的 LitSearch 数据目录，默认 `.litsearch`。
- `--limit` 只测前 N 道题，省略时测评全部问题。
- `--output` 将逐题结果写入指定的 JSON 文件。测评摘要会输出到终端。

数据准备和指标定义见 [LitSearch 测评文档](docs/litsearch.md)。
