# 论文检索智能体

在项目根目录安装依赖。

```bash
python -m pip install -r requirements.txt
```

默认对话模型使用 `DEEPSEEK_API_KEY`。使用百炼向量嵌入时设置 `DASHSCOPE_API_KEY`。使用 Google 网页和新闻检索时，设置 `SERPAPI_API_KEY` 并开启 `tools.google_search`。可以通过环境变量或项目根目录的 `.env` 配置密钥。

Google 检索可独立使用。启用 RAG 的通用知识库后，可以按需保存搜索摘要。

使用论文正文知识库时，需要启动 Qdrant 并配置 `DASHSCOPE_API_KEY`。容器启动和 Agent 配置见 [Qdrant 使用说明](docs/qdrant.md)。

## 项目目录

```text
.
├── main.py                        # 终端对话入口
├── configs/                       # Agent 配置
│   └── default.yaml               # 默认配置
├── requirements.txt               # Python 依赖清单
├── utils/                         # 智能体运行代码
│   ├── agent.py                   # 工具调用与对话历史
│   ├── config.py                  # 配置与环境变量读取
│   ├── context_compression.py     # 上下文超限时落盘并分批压缩
│   ├── document.py                # 共用文档片段类型
│   ├── llm.py                     # 模型接口与流式响应
│   ├── reasoning.py               # 思路摘要解析
│   ├── terminal.py                # 终端对话渲染
│   ├── tools/                     # 模型工具与共享工具
│   │   ├── arxiv.py               # arXiv 论文搜索
│   │   ├── arxiv_fulltext.py      # 按版本读取论文原文
│   │   ├── current_time.py        # 当前时间与时区换算
│   │   ├── google.py              # Google 网页与新闻搜索
│   │   ├── local_file.py          # 读取用户指定的本地文件
│   │   ├── retrieval.py           # 检索式构造、向量生成与重排
│   │   ├── search.py              # 搜索错误分类与重试提示
│   │   ├── rag.py                 # 知识库工具入口
│   │   └── task_knowledge.py      # 研究笔记的保留、释放和结束
│   └── rag/                       # 三类知识库的实现
│       ├── service.py             # 独立检索、论文关联与按需入库
│       ├── knowledge.py           # 通用知识与论文标题摘要的 SQLite 存储和 BM25
│       ├── qdrant.py              # 论文正文存储、BM25 与语义召回融合
│       ├── chunking.py            # 递归切片与来源定位
│       └── import_knowledge.py    # 从 JSONL 导入通用资料
├── tools/                         # 仓库工具与测试
├── docs/                          # 项目文档
└── .rag/                          # 默认 SQLite 知识库目录
```

## 根目录脚本

### `main.py`

在终端启动论文检索智能体。直接运行会读取 `configs/default.yaml` 并进入多轮对话，输入 `/exit` 或按 `Ctrl+D` 退出。可以复制默认配置为 `configs/local.yaml`，修改模型、工具或 RAG 设置，再通过 `--config` 选择。配置中的相对 `rag.db_path` 以项目根目录为基准。

Google 和 arXiv 搜索遇到连接失败、超时或临时服务错误时，会沿用同一组检索参数。先尝试三次，全失败则等待一分钟再试三次，仍失败则等待五分钟后再试最后三次。连续九次失败时，本轮停止使用对应工具。调用限制、配额和参数错误会直接返回给模型。

`model_context_window` 设置 Agent 使用的 DeepSeek 上下文预算，单位为 Token。默认为 `null`，使用模型容量。填写正整数后，以该值和服务容量中的较小值作为压缩和生成的预算。终端输入前显示已有上下文的 Token 估算，计入历史摘要、保留证据、系统提示和已知工具定义。新问题和它产生的工具结果在发送时计入。

`context_management.rag_knowledge` 默认为 `true`，检索知识库可用时生效。原始召回只用于当前轮，提问、回答及回答中的引用保留在对话历史。持续研究时，智能体可以保留或释放带出处的笔记。明确告知智能体结束研究，笔记会在收尾回答完成后清空。输入 `/end-task` 可立即清空笔记并继续对话。设为 `false` 时，RAG 工具结果按原方式进入对话历史。

`context_management.compression.enabled` 默认为 `true`，可设为 `false` 关闭。每次发送模型请求前都检查输入占用，包括单轮命令和工具返回后的续请求。输入超过容量时触发压缩。模型报告超限，或回答已耗尽可用的上下文空间时，也会触发。输入 Token 优先使用本地 vLLM 的分词结果，DeepSeek 和分词接口不可用时使用估算。

触发后，完整上下文会写入本地临时文件。压缩请求逐轮读取需要合入历史摘要的旧对话，过长的内容会分块。`protected_turns` 默认为 `3`，指定开始压缩时完整保留的近期已完成轮数，可设为非负整数。同一保留轮数下压缩两次后，占用仍未低于 `target_ratio`（默认 `0.65`），就少保留一轮再试。旧轮次用完时会尝试精简已有摘要，没有任何可压缩内容时直接放宽保留轮数。成功后用摘要和保留的轮次继续会话，并删除全量临时文件。

当前轮仍超限时会分块压缩已有工具结果，保留原始提问及工具调用与结果的配对。原始提问本身超限时提示缩短。流式回答中途超限时，续答会沿用已经显示的文字和已经执行的工具结果。

```bash
python main.py
python main.py --config local
```

| 参数 | 填写 | 说明 |
| --- | --- | --- |
| `prompt` | 可选 | 单轮问题，回答后退出。例如 `python main.py "找几篇关于零样本稠密检索的论文"`。 |
| `--config 名称` | 默认 `default` | 选择 `configs/` 下的配置。可填写名称（自动补 `.yaml`）或带 `.yaml`、`.yml` 后缀的文件名。 |
| `-h`、`--help` | 可选 | 显示命令行帮助。 |
