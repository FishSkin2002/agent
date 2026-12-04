# 论文检索智能体

在项目根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

默认对话模型使用 `DEEPSEEK_API_KEY`。使用百炼向量嵌入时设置 `DASHSCOPE_API_KEY`，使用 Google 检索时设置 `SERPAPI_API_KEY`。可以通过环境变量或项目根目录的 `.env` 配置密钥。

## 项目目录

```text
.
├── main.py                        # 终端对话入口
├── eval_litsearch.py              # LitSearch 测评入口
├── config.yaml                    # 模型、工具和 RAG 配置
├── requirements.txt               # Python 依赖清单
├── utils/                         # 智能体运行代码
│   ├── agent.py                   # 工具调用与对话历史
│   ├── config.py                  # 配置与环境变量读取
│   ├── llm.py                     # 模型接口与流式响应
│   ├── reasoning.py               # 思路摘要解析
│   ├── terminal.py                # 终端对话渲染
│   └── tools/                     # 搜索、原文读取和知识库工具
│       ├── arxiv.py               # arXiv 论文搜索
│       ├── arxiv_fulltext.py      # 按版本读取论文原文
│       ├── current_time.py        # 当前时间与时区换算
│       ├── google.py              # Google 网页与新闻搜索
│       ├── rag.py                 # 三级知识检索与按需入库
│       ├── knowledge.py           # SQLite 存储与索引
│       ├── chunking.py            # 递归切片与来源定位
│       ├── retrieval.py           # 检索式构造、向量生成与重排
│       └── import_knowledge.py    # 导入 JSONL 或 LitSearch 语料
├── tools/                         # 测评、仓库工具和测试
│   ├── litsearch.py               # 数据准备、检索与评分
│   ├── import_knowledge.py        # 知识导入命令兼容入口
│   ├── qwen2_5_vl_tools.jinja     # 本地 Qwen 工具调用模板
│   ├── git_workflow.py            # 受控 Git 操作
│   └── test_*.py                  # 单元测试
├── docs/                          # 测评、本地部署和协作说明
├── .litsearch/                    # 默认测评数据目录
└── .rag/                          # 默认本地知识库目录
```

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

测评论文检索并在终端输出评分摘要。脚本会自动检查并下载缺失的 LitSearch 数据，默认保存在 `.litsearch/`。测评方式见 [LitSearch 测评文档](docs/litsearch.md)。

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode agent --max-searches 5 --limit 10 --output .litsearch/agent-report.json
```

| 参数 | 说明 |
| --- | --- |
| `--mode {agent,single-step,bm25}` | `agent` 运行完整工具调用循环，`single-step` 使用单步模型检索基线，`bm25` 按原始问题做本地关键词检索。默认 `agent`。 |
| `--data-dir PATH` | LitSearch 数据目录，默认 `.litsearch/`。脚本会自动将缺失文件下载到该目录。 |
| `--max-searches N` | `agent` 模式每题的检索工具调用上限，默认 5。 |
| `--limit N` | 只评测数据集前 N 道问题，省略时评测全部。 |
| `--output PATH` | 将包含逐题结果的 JSON 报告写到指定路径。 |
| `-h`、`--help` | 显示命令行帮助。 |
