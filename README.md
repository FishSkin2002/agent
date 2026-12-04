# 论文检索智能体

在项目根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

默认对话模型使用 `DEEPSEEK_API_KEY`。使用百炼向量嵌入时设置 `DASHSCOPE_API_KEY`，使用 Google 检索时设置 `SERPAPI_API_KEY`。可以通过环境变量或项目根目录的 `.env` 配置密钥。

## 项目目录

- **根目录**放对话入口 `main.py`、LitSearch 测评入口 `eval_litsearch.py`、运行配置 [config.yaml](config.yaml) 和依赖清单 [requirements.txt](requirements.txt)。
- **`utils/`** 放智能体运行代码。
  - [agent.py](utils/agent.py) 注册并执行工具，管理对话历史。
  - [config.py](utils/config.py) 读取模型、工具、知识库配置和环境变量。
  - [llm.py](utils/llm.py) 调用 DeepSeek 或本地模型接口，处理流式响应和工具调用。
  - [reasoning.py](utils/reasoning.py) 解析模型输出中的思路摘要。
  - [terminal.py](utils/terminal.py) 渲染终端对话、检索过程和回答。
- **`utils/tools/`** 放智能体工具和检索、入库实现。
  - [arxiv.py](utils/tools/arxiv.py) 搜索 arXiv 论文，获取标题、摘要和论文链接。
  - [arxiv_fulltext.py](utils/tools/arxiv_fulltext.py) 按 arXiv 版本读取 HTML 或 PDF 原文。
  - [current_time.py](utils/tools/current_time.py) 读取当前时刻并返回指定时区的时间。
  - [google.py](utils/tools/google.py) 通过 SerpApi 搜索 Google 网页和新闻。
  - [rag.py](utils/tools/rag.py) 检索通用知识、论文元数据和论文片段，处理按需入库。
  - [knowledge.py](utils/tools/knowledge.py) 用 SQLite 存储知识、入库时间和向量，管理索引。
  - [chunking.py](utils/tools/chunking.py) 按文档结构递归切分正文，保留来源位置。
  - [retrieval.py](utils/tools/retrieval.py) 生成检索式，调用百炼生成向量或对候选重排。
  - [import_knowledge.py](utils/tools/import_knowledge.py) 将本地 JSONL 或 LitSearch 语料导入知识库。
- **`tools/`** 放测评实现、仓库工具和测试。 [litsearch.py](tools/litsearch.py) 负责 LitSearch 索引、检索和评分，[import_knowledge.py](tools/import_knowledge.py) 保留知识导入的命令行入口，[qwen2_5_vl_tools.jinja](tools/qwen2_5_vl_tools.jinja) 是本地 Qwen 的工具调用模板，[git_workflow.py](tools/git_workflow.py) 管理受控 Git 操作，`test_*.py` 放测试。
- **`docs/`** 放 [LitSearch 测评](docs/litsearch.md)、[本地 Qwen 启动](docs/local-qwen.md) 和 [Git 协作约定](docs/git-workflow.md) 的文档。
- **`.litsearch/`** 是默认的 LitSearch 数据目录，**`.rag/`** 是默认的本地知识库目录。

## 根目录脚本

### `main.py`

在终端启动论文检索智能体。模型、工具和 RAG 开关读取 [config.yaml](config.yaml)。

```bash
python main.py
python main.py "找几篇关于零样本稠密检索的论文"
```

| 参数 | 说明 |
| --- | --- |
| `prompt` | 可选的单轮问题。传入时回答一次后退出，省略时进入多轮对话。多轮对话用 `/exit` 或 `Ctrl+D` 结束。 |
| `-h`、`--help` | 显示命令行帮助。 |

### `eval_litsearch.py`

在本地 LitSearch 语料上测评论文检索，将评分摘要输出到终端。运行前按 [LitSearch 测评文档](docs/litsearch.md) 准备数据。

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode agent --max-searches 5 --limit 10 --output .litsearch/agent-report.json
```

| 参数 | 说明 |
| --- | --- |
| `--mode {agent,single-step,bm25}` | `agent` 运行完整工具调用循环，`single-step` 使用单步模型检索基线，`bm25` 按原始问题做本地关键词检索。默认 `agent`。 |
| `--data-dir PATH` | LitSearch 数据目录，须包含 `query/` 和 `corpus_clean/`，默认 `.litsearch/`。 |
| `--max-searches N` | `agent` 模式每题的检索工具调用上限，默认 5。 |
| `--limit N` | 只评测数据集前 N 道问题，省略时评测全部。 |
| `--output PATH` | 将包含逐题结果的 JSON 报告写到指定路径。 |
| `-h`、`--help` | 显示命令行帮助。 |
