# CompLit 评测

在项目根目录安装 `requirements.txt` 后执行评测。模型和检索服务使用 [README](../README.md) 说明的配置和环境变量。

```bash
python eval_complit.py --setting standard --limit 10
python eval_complit.py --setting cumulative --domain cs --limit 10
python eval_complit.py --setting all --config default
```

## 数据和执行方式

脚本通过 Hugging Face Datasets 读取 `dayoon/CompLit` 的 `test` split，只加载所选子集的评测标注。每个子集先按学科筛选，再按样本 ID 排序，用 `--seed` 打乱，最后应用 `--limit`。分支和标签在首跑时解析为固定提交 SHA。续跑沿用同一提交与样本顺序，离线缓存也要通过提交 SHA 校验。[CompLit 数据卡](https://huggingface.co/datasets/dayoon/CompLit)

查询数据版本和下载数据均沿用 Hugging Face 的默认认证。可以使用 `hf auth login` 保存的凭据或设置好的 `HF_TOKEN`。未登录时也可匿名下载公开的 CompLit 数据集。

| 子集 | 样本数 | 任务 |
| --- | ---: | --- |
| `standard` | 350 | 找到满足多项约束的论文 |
| `implicit` | 220 | 在正文和论文证据中识别隐含条件 |
| `cumulative` | 220 | 逐轮累积需求，在最后一轮提交答案 |
| `unmet` | 300 | 识别无匹配论文 |

每个样本用新的消息历史、`HistoryCompression` 实例和任务笔记调用 `stream_turn()`。单轮样本只把问题和输出说明发给模型。多轮样本按数据集顺序提交 `conversation.turns` 的 `utterance`，开头补充累积需求说明，最后一轮附上 JSON 输出格式。答案标签、综述和证据标注仅供本地评分，`cumulative` 的完整问题也留在数据端。逐轮记录包含 Agent 流式显示的文字，评分读取最后一轮提交的最终回答。[官方提示词](https://github.com/dayoon-ko/CompLit/blob/main/complit/prompts.py)

arXiv、Google 和知识库检索以及 arXiv 正文读取用 `retrieval.foreground_wait_seconds` 控制每次调用的前台等待，默认 20 秒，设为 `0` 会立即放行。超过预算的调用在后台执行并保留原有 API 超时和重试。模型可在此期间使用其他工具，收到后台结果后在同一轮续答。多轮样本等本轮结束后再提交下一条 `utterance`。

仍有后台任务时，成功的同步工具调用以及后台任务返回的成功或失败结果都会刷新 20 分钟的无进展期限。若此前没有成功调用，期限从首个后台任务启动时算起。到期后记录 `background_idle_timeout`，并将未返回的检索和向量状态标记为 `timeout`。Agent 关闭工具并发起一次只用已有结果的收尾请求。未完成的检索按工具失败参与评分，避免把检索不完整的空答案计为正确拒答。

用 `--config` 比较项目配置中的 `retrieval.rewrite`、`retrieval.expand`、`retrieval.hyde`、`rag.enabled`、`context_management.rag_knowledge` 与 `context_management.compression.enabled`。对比时保持模型、学科、数量、种子、数据提交和工具预算一致。每个已启用工具每轮均有 10 次调用额度。自动重试计入原逻辑调用，工具预算随每轮事件保存。RAG 沿用配置中的 SQLite 与 Qdrant 内容。比较配置时可给各次实验提供同一初始知识库快照。在线搜索结果和服务端模型响应会随时间变化。

## 评分和统计范围

`summary.json` 的 `metrics` 按总体、子集和学科报告指标。每次运行对应一组配置，`metrics.csv` 携带实验 ID、配置、模型、数据提交和种子，可以合并不同运行的行进行对比。比率和平均分带有分子和有效分母 `n`。无适用分母时 JSON 为 `null`，CSV 为 `N/A`。准确率和 Recall@K 等核心指标提供按样本有放回抽样的 95% percentile bootstrap 区间，使用 1,000 次重采样和评测种子。宏平均按子集分层抽样，配对差值按样本对抽样。资源和耗时分布包含有效数量、总量、均值、中位数和最近秩 P95。

| 指标 | 计算方式 |
| --- | --- |
| Overall、子集及学科 Accuracy | 正确样本数除以相应范围内已记录的样本数。网络、模型、工具和格式失败均进入分母。计划数、已执行数和待执行数分别保存。 |
| Macro Accuracy | Standard、Implicit、Cumulative 和 Unmet 四项准确率的算术平均。四项都有结果时才计算。 |
| Unmet Accuracy | 沿用官方对空标题、占位词以及指出候选违反约束的判分规则。发生检索故障、模型拒绝或格式无效时计为错误。 |
| Strict Abstention Accuracy | 标题与 ID 均为空且理由明确表示无匹配、执行成功的样本数，除以已记录的 Unmet 样本数。理由采用文本规则判断。 |
| Invalid Answer Rate | 格式不合规或可回答任务缺少有效 arXiv ID 的样本数，除以已记录样本数。 |
| Execution Failure Rate | 记录为检索或工具故障、模型调用故障、上下文超限或其他执行异常的样本数，除以已记录样本数。该比例和无效答案比例可有重叠。 |

三个可回答子集以规范化 arXiv ID 是否一致评分。JSON 可位于说明文字之后或 Markdown 代码块内。Unmet 的额外结果类别保存在 `unmet_outcomes`。[官方评分实现](https://github.com/dayoon-ko/CompLit/blob/main/complit/scoring.py)

## 检索与决策指标

| 指标 | 计算方式 |
| --- | --- |
| Recall@1/3/5/10、MRR@10、nDCG@10 | 采用第一条逻辑检索返回列表中的目标名次。命中才产生 Recall@K、倒数名次或折损增益。只有一个目标，nDCG 的理想增益为 1。总体首次检索以已记录的可回答样本为分母，首次调用失败或整个样本无检索时记 0。各来源仅统计执行过该来源的可回答样本，各取本来源第一次调用。 |
| Candidate Recall、Unique Candidates | 累计观察到的原始或返回候选包含目标的样本比例，以及每个可回答任务去重后的可验证论文数。去重使用 arXiv 标识或直链。未知 ID 的结果保留原排名位置，多次独立检索的结果各自保留顺序。 |
| Target Discovery Calls、Time | 首次在原始或返回候选中发现目标时，累计的逻辑检索次数及自任务开始的秒数。分母是确实召回过目标的任务。 |
| HyDE Pre/Post 和变化量 | 对实际完成 arXiv HyDE 重排且候选池一致的检索，用同一组候选计算重排前后 Recall@K、MRR@10、nDCG@10。变化量为后减前，目标名次变化用前减后。原始池实际返回 20 条时记录 Recall@20。未启用、无适用搜索、有降级或失败的情形保留可用状态和原始列表。RAG 的 HyDE 向量召回和正文片段重排单独记录。 |
| Selection Accuracy、Selection Error Rate | 分母为工具结果中的目标论文实际随模型请求提交且请求完成的可回答样本。分子分别为最终答案正确、最终明确选择了错误论文的样本。 |
| Target Read Rate | 已召回目标的可回答任务中，随后通过显式正文读取或关联正文查询取得目标正文的比例。 |
| Retrieval Miss Rate | 已记录的可回答样本中，候选始终未包含目标的比例。 |
| Rerank Drop Rate | 成功重排且原始池含有目标的调用中，目标缺席于最终返回列表的比例。最终列表受工具返回上限影响，原始池重排指标独立计算。 |
| Unsupported Answer Rate | 分母为带有效 arXiv ID 的推荐结果。分子为结果 ID 既未进入任何实际返回的检索条目，也未经记录的正文读取证实的结果。 |

可回答任务的排序和召回指标对 Unmet 显示 N/A。按已知 ID 查询关联资料属于验证。事件记录基础和改写检索式、扩展词、实际查询、来源、排序和原始候选数。对于数据库只提供有界结果的查询，候选数以实际取回的条目为准。已执行的失败优先依据工具、模型或上下文事件归因。错误论文才进一步判断检索未命中、重排后缺失、已暴露目标却误选、正文不可用等阶段。其他字段标识格式错误、错误拒答、Unmet 错误推荐和未知原因。用于人工检查的完整工具结果和压缩后摘要保存在事件中。证据文字的语义保留仍需人工或独立评估器核验。

## 多轮、压缩和恢复指标

| 指标 | 计算方式 |
| --- | --- |
| Final Turn Accuracy、Per-turn Target Hit | 最终轮准确率含任务执行失败。中间轮取 JSON ID 或回复中明确出现的 arXiv ID、直链，按实际到达该轮的任务统计。中间轮指标用于诊断。 |
| Cross-turn Candidate Recall | 整个 Cumulative 任务中命中过目标候选的比例。 |
| Repeated Search Rate | 按轮次、来源和规范化查询去重后，此前其他轮执行过的来源和查询组合占比。规范化折叠大小写和空白。同轮重试折为一次。 |
| Retained Knowledge Count、Retain/Release Count | 记录每轮结束时仍保留的笔记数。成功保留含新增及已有笔记的更新，另外记录新增量。释放只计成功的显式释放。 |
| Implicit/Cumulative 配对 | 在同一运行内按官方共同 ID 后缀匹配，再核对学科和目标 ID。以已执行的匹配对为分母，报告两个准确率、Cumulative 减 Implicit、正确变错误及错误变正确的样本比例。 |
| Compression Trigger Rate、各类计数 | 触发率以已记录任务为分母。分别统计压缩尝试、成功应用、历史压缩、当前轮压缩、缩短的工具结果和进一步缩短已有摘要的次数。 |
| Token、压缩比、占用和保留轮数 | 记录压缩前后输入预算计数。压缩比为后除以前，减少率为 1 减压缩比，占用率为输入预算计数除以已知窗口。保留轮数指前后仍有完整内容的已完成对话轮数。比较前后只使用有对应量的事件。 |
| Context Overflow Count、Recovery Rate | 预检超限和模型超限分别计入事件次数。同轮连续超限合并成一个恢复过程。恢复率为后续模型请求正常完成的过程数除以超限过程数。 |
| Post-recovery Task Accuracy、Continuation Recovery Count | 准确率以成功恢复过的任务为分母。流式输出因超限中断后，下一成功请求继续产生可见文字时记一次续答恢复。 |
| Compression Latency、Token Cost | 耗时从开始压缩到本次压缩结束，包含失败尝试。Token 只采用压缩模型请求由 API 返回的用量，具体覆盖率见资源统计。 |

Cumulative 的准确率可结合以上记录分析压缩和恢复。单凭最终轮准确率无法衡量压缩效果。

## 网络、耗时与资源

| 指标 | 计算方式 |
| --- | --- |
| Logical Tool Calls、Search Calls、Paper Read Calls | 逻辑工具调用包含模型发出后被拒绝的调用。`Search Calls` 和 `Paper Read Calls` 分别统计真正进入检索和正文读取分支的调用。 |
| HTTP Request Count、Search Retry Count | HTTP 计数覆盖应用层检索、正文、模型、分词和元数据请求，包括转到后台继续的检索及正文请求。检索请求、重试和最终结果按同一次逻辑调用归集。独立的论文向量化任务在工具响应和任务完成事件中记录状态，其 HTTP 请求单独执行。 |
| Retry Trigger / Recovery / Exhaustion Rate | 触发率和耗尽率以 arXiv、Google 和知识库的逻辑检索调用为分母。恢复率以触发过重试的逻辑检索为分母。重试后正常返回含空结果，任何子请求耗尽后降级得到的结果按重试耗尽记录。 |
| Non-retryable Error Count、Retry Waiting Time、Tool Disable Count | 统计重试机制判定不可重试的失败和本地工具校验或存储错误。可恢复的网络、限流、配额、服务忙和读锁故障均按三次尝试、等一分钟三次、等五分钟三次执行。等待使用实测秒数，调度的等待秒数另存。禁用以耗尽重试后实际禁用工具为准。 |
| Cross-source Fallback Count、错误分类 | 一个检索返回失败后，新发起并执行的不同来源查询计一次切换。空结果、超时、连接错误、HTTP 错误、限流、明确报告的配额不足、参数错误和其他错误分别记录。状态码不足以辨别的配额原因保持未知。 |
| Input / Output / Total Tokens、Agent / Compression Token Cost | 来自 API 的实际用量按正常 Agent 请求与摘要请求拆分。某字段缺失时，涉及该字段的任务总量为 N/A，并报告实际回传用量的请求数。预算预检使用分词或本地估算，作为独立分布记录，不计入 API Token 消耗。 |
| Model Calls、各类耗时 | 模型调用计生成 HTTP 请求，包含后台结果送达后的续答。端到端耗时含检索、压缩、退避等待和收尾时等待后台任务的时间。检索耗时为各逻辑调用的时间之和，并行调用的区间可重叠。重试等待和压缩时长也分别报告。 |

## 结果与续跑

默认输出到项目根目录的 `.complit/`。脚本按实验参数和生效配置划分子目录。若使用自定义路径，可选用 Git 工作树外的目录或 `.complit/` 的子目录。

- `run.json` 保存模型和运行配置、选定样本顺序、抽样种子、实际数据集提交与开始时间。
- `results.jsonl` 每完成一次样本执行写入并同步一条记录，保存参考答案、预测、逐轮可见回答、失败阶段、原始事件和逐样本指标。工具结果保留原始证据，日志大小会随正文读取量增长。
- `checkpoint.json` 保存当前样本已完成的对话轮次、已收到的工具结果，以及模型已发出但尚未取得结果的工具调用。样本记录写入后清理该文件。
- `summary.json` 和 `metrics.csv` 在运行结束或收到中断时生成，使用每个样本最近一次保存的结果。
- 按一次 `Ctrl+C` 中断评测。脚本保存阶段性报告并释放实验目录锁，然后结束后台任务，以状态码 130 退出。

用同一条命令加 `--resume` 续跑。脚本先恢复有进度记录的样本，保留已收到的工具结果，按模型原有请求重新发起未完成的调用，再把结果交回模型。旧运行若缺少进度记录，从该样本开头继续。已记录为执行失败的样本会追加新的 `attempt`。已完成的错误答案、拒绝和格式无效也属于评测结果。相同配置下要独立重跑，可以指定另一个输出目录。配置、数据筛选和结果记录均保存在本地，已配置的 API Key 会从持久化的响应和事件中遮盖。后台等待超时规则从评测协议 v7 起生效，首次使用 v7 时创建新的实验目录。

## 与官方评测协议的差异

本项目按固定对话文本顺序评测，官方实现会在需要时用动态用户模拟器补充对上一轮回答的反馈。官方 Inspect 实现跨轮移除工具调用及结果，Cumulative 默认每轮最多 10 次工具调用、30 条新消息，并在需要时强制收尾。这里直接使用项目自己的工具预算、上下文处理和最终轮回答。离线全文语料、官方工具和补答流程属于不同实验协议，分数不能直接与官方排行榜比较。[官方多轮实现](https://github.com/dayoon-ko/CompLit/blob/main/complit/cumulative.py) · [论文](https://arxiv.org/abs/2610.28658)

开发测试使用 mock Agent 和 mock 服务。

```bash
python -B -m unittest tools.test_complit
```
