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
├── eval_complit.py                # CompLit 评测入口，支持筛选和断点续跑
├── configs/                       # Agent 配置
│   └── default.yaml               # 默认配置
├── requirements.txt               # Python 依赖清单
├── utils/                         # 智能体运行代码
│   ├── agent.py                   # 工具调用与对话历史
│   ├── complit.py                 # CompLit 数据加载、样本执行和答案评分
│   ├── complit_metrics.py         # CompLit 事件分析、指标汇总和置信区间
│   ├── config.py                  # 配置与环境变量读取
│   ├── context_compression.py     # 上下文超限时落盘并分批压缩
│   ├── document.py                # 共用文档片段类型
│   ├── llm.py                     # 模型接口与流式响应
│   ├── observability.py           # Agent 评测事件采集接口
│   ├── reasoning.py               # 思路摘要解析
│   ├── retry.py                   # 服务错误分类与等待重试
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
│       ├── vectorization.py       # 论文后台向量化、去重与任务状态
│       ├── knowledge.py           # 通用知识与论文标题摘要的 SQLite 存储和 BM25
│       ├── qdrant.py              # 论文正文存储、BM25 与语义召回融合
│       ├── chunking.py            # 递归切片与来源定位
│       └── import_knowledge.py    # 从 JSONL 导入通用资料
├── tools/                         # 仓库工具与测试
├── docs/                          # 项目文档
├── .rag/                          # 默认 SQLite 知识库目录
└── .complit/                      # 默认 CompLit 结果目录
```

## 根目录脚本

### `main.py`

在终端启动论文检索智能体。直接运行会读取 `configs/default.yaml` 并进入多轮对话，输入 `/exit` 或按 `Ctrl+D` 退出，按 `Ctrl+C` 中断退出。退出时结束仍在运行的后台任务。可以复制默认配置为 `configs/local.yaml`，修改模型、工具或 RAG 设置，再通过 `--config` 选择。配置中的相对 `rag.db_path` 以项目根目录为基准。

每轮用户输入中，每个已启用工具可调用 10 次。一个工具调用内的服务请求和自动重试共用一次额度。

arXiv、Google 和知识库检索以及 arXiv 正文读取最多同步等待 `retrieval.foreground_wait_seconds` 秒，默认 `20`，设为 `0` 会立即放行。仍在运行的检索会在后台继续，Agent 可以执行其他工具。后台结果到达后，Agent 会在同一轮继续推理和回答。

只要还有后台任务，成功的同步工具调用和返回的后台结果都会刷新 20 分钟的等待期限。达到期限后，Agent 将未返回的任务标记为超时，关闭工具，调用模型一次以完成本轮回答。若本轮尚无成功调用，计时从首个后台任务启动开始。

保存论文时，正文片段先入库，工具最多同步等待向量化 20 秒。之后向量化在后台继续，也适用本轮的 20 分钟无进展期限。任务恢复与并发规则见 [Qdrant 使用说明](docs/qdrant.md)。

连接失败、超时、临时限流、可恢复的配额耗尽、服务暂时繁忙或知识库读取锁冲突，会沿用原请求参数重试。先尝试三次，全部失败后等一分钟再试三次，仍失败则等五分钟后再试最后三次。等待只采用这一固定节奏，包含服务提示较晚刷新配额的情况。Google、arXiv 或知识库等逻辑检索调用耗尽重试后，本轮停用对应工具。正文、向量服务和重排按具体请求重试，耗尽后沿用各自的备用处理。模型请求可在开始输出前重试。余额不足、权限错误和无效参数需要先处理报错原因。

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

### `eval_complit.py`

用项目的论文检索 Agent 运行 CompLit 的单轮和多轮任务，保存逐样本执行记录、汇总 JSON 和指标 CSV。不带参数时显示帮助并退出。模型、工具、RAG 和上下文管理沿用选定的 YAML 配置。指标及分母见 [CompLit 使用说明](docs/complit.md)。

```bash
python eval_complit.py --setting standard --limit 10
python eval_complit.py --setting cumulative --domain cs --limit 10
python eval_complit.py --setting all --config default
```

| 参数 | 填写 | 说明 |
| --- | --- | --- |
| `--setting 子集` | 必填 | `standard`、`implicit`、`cumulative`、`unmet` 或 `all`。 |
| `--config 名称` | 默认 `default` | 选用 `configs/` 下的配置，支持名称或带 `.yaml`、`.yml` 后缀的文件名。 |
| `--domain 学科` | 可选 | 筛选 `cs`、`econ`、`eess`、`math`、`physics`、`q-bio`、`q-fin` 或 `stat`。省略时评测全部学科。 |
| `--limit 数量` | 可选 | 每个子集最多评测的样本数，须为正整数。省略时评测全部符合条件的样本。 |
| `--seed 种子` | 默认 `0` | 固定各子集的随机抽样顺序。 |
| `--revision 版本` | 默认 `main` | Hugging Face 数据集的分支、标签或提交 SHA。运行时记录实际使用的提交 SHA。 |
| `--output-dir 目录` | 默认项目根目录下的 `.complit/` | 实验目录的上级路径。脚本根据实验配置创建子目录。 |
| `--resume` | 默认关闭 | 使用相同参数和配置续跑并复用已记录的数据提交。按模型原有请求重新发起未完成的工具调用，继续剩余或执行失败的样本。 |
| `-h`、`--help` | 可选 | 显示命令行帮助。 |
