# CompLit 评测

在项目根目录安装 `requirements.txt` 后执行评测。模型和检索服务使用 [README](../README.md) 说明的配置和环境变量。

```bash
python eval_complit.py --setting standard --limit 10
python eval_complit.py --setting cumulative --domain cs --limit 10
python eval_complit.py --setting all --config default
```

## 数据和执行方式

脚本通过 Hugging Face Datasets 读取 `dayoon/CompLit` 的 `test` split，只加载所选子集的评测标注。每个子集先按学科筛选，再按样本 ID 排序，用 `--seed` 打乱，最后应用 `--limit`。分支和标签在首跑时解析为固定提交 SHA。续跑沿用同一提交与样本顺序，离线缓存也要通过提交 SHA 校验。[CompLit 数据卡](https://huggingface.co/datasets/dayoon/CompLit)

| 子集 | 样本数 | 任务 |
| --- | ---: | --- |
| `standard` | 350 | 找到满足多项约束的论文 |
| `implicit` | 220 | 在正文和论文证据中识别隐含条件 |
| `cumulative` | 220 | 逐轮累积需求，在最后一轮提交答案 |
| `unmet` | 300 | 识别无匹配论文 |

每个样本用新的消息历史、`HistoryCompression` 实例和任务笔记调用 `stream_turn()`。单轮样本只把问题和输出说明发给模型。多轮样本按数据集顺序提交 `conversation.turns` 的 `utterance`，开头补充累积需求说明，最后一轮附上 JSON 输出格式。答案标签、综述和证据标注仅供本地评分，`cumulative` 的完整问题也留在数据端。逐轮记录包含 Agent 流式显示的文字，评分读取最后一轮提交的最终回答。[官方提示词](https://github.com/dayoon-ko/CompLit/blob/main/complit/prompts.py)

用 `--config` 比较项目配置中的 `retrieval.rewrite`、`retrieval.expand`、`retrieval.hyde`、`rag.enabled`、`context_management.rag_knowledge` 与 `context_management.compression.enabled`。保持学科、数量、种子和数据提交一致即可使用相同样本。RAG 沿用配置中的 SQLite 与 Qdrant 内容。比较配置时可给各次实验提供同一初始知识库快照。在线搜索结果和服务端模型响应会随时间变化。

## 评分和指标

- `overall`、`by_setting` 和 `by_domain` 分别报告按样本计权的总体准确率、各子集准确率和各学科准确率。有标准论文的三个子集以规范化后的 arXiv ID 一致为正确。JSON 可以位于说明文字之后或 Markdown 代码块内。
- Unmet 的准确率沿用官方判分思路。空标题及官方认可的占位词可表示无匹配。给出近似候选且在理由中明确指出违反约束，也可按官方规则得分。本地评分还检查四个 JSON 字段，并将检索失败、模型拒绝和无有效答案计为错误。理由中的官方约束缺失规则是文本启发式。[官方评分实现](https://github.com/dayoon-ko/CompLit/blob/main/complit/scoring.py)
- `unmet_abstention_accuracy` 要求标题和 ID 都为空、理由明确表示没有符合条件的论文、执行成功。理由通过文本规则识别。明确指出近似候选的缺陷可获得上一项分数，同时在 `unmet_outcomes` 记为 `unsuitable_paper`。该统计也报告无匹配、无法确认的拒答、工具失败、模型拒绝和格式无效等情况。
- `invalid_answer_rate` 统计缺少合规答案的比例。有标准论文的任务还需要有效的 arXiv ID。`execution_failure_rate` 统计检索或工具故障、模型调用失败、上下文超限及其他执行异常。两项可以同时发生。平均耗时和最近秩 P95 以秒计，包含工具执行和网络退避等待。
- `retrieval` 包含每个工具进入执行分支的逻辑调用次数、实际发起的检索 HTTP 调用次数、重新执行搜索的次数、重试中发起的 HTTP 调用次数，以及重试耗尽次数。网络统计计入 arXiv 元数据和正文、SerpApi、Qdrant、百炼嵌入及重排的调用，范围是应用层发起的请求。库内部重定向、模型或分词调用、数据集下载另有各自的系统行为，超出这项统计的范围。
- 召回以工具事件中出现的目标 arXiv ID 或直接 arXiv 链接判断。arXiv 搜索记录重排前的候选，Google 和 RAG 以实际返回的条目为准。按已知 ID 读取论文属于验证。最终命中独立比较答案 ID。两个汇总比率均以有标准答案的样本为分母，Unmet 的逐条参考命中对应数据集中的近似论文。
- `context` 记录压缩触发、尝试次数、成功应用次数、历史压缩、当前轮压缩及其中被压缩的工具结果数。每次尝试记录压缩前输入 Token 和预算，应用成功时再记录压缩后的输入 Token。沿用项目的分词统计方式，无法取得模型分词结果时使用现有估算。上下文超限恢复率以观测到的超限事件为分母，同一轮连续超限计一次，下一次模型请求正常完成即记为恢复。空分母的比率为 `null`。

## 结果与续跑

默认输出到项目根目录的 `.complit/`。脚本按实验参数和生效配置划分子目录。若使用自定义路径，可选用 Git 工作树外的目录或 `.complit/` 的子目录。

- `run.json` 保存模型和运行配置、选定样本顺序、抽样种子、实际数据集提交与开始时间。
- `results.jsonl` 每完成一次样本执行写入并同步一条记录，保存参考答案、预测、可见回答、评分、失败类型、观测和耗时。
- `summary.json` 在运行结束或收到中断时生成。汇总使用每个样本最近一次保存的结果，报告已写入结果的样本数和总样本数。

用同一条命令加 `--resume` 续跑。脚本重跑未保存或执行失败的样本，后者会追加新的 `attempt`。已完成的错误答案、拒绝和格式无效也属于评测结果。相同配置下要独立重跑，可以指定另一个输出目录。配置、数据筛选和结果记录均保存在本地，已配置的 API Key 会从持久化的响应中遮盖。

## 与官方评测协议的差异

本项目按固定对话文本顺序评测，官方实现会在需要时用动态用户模拟器补充对上一轮回答的反馈。官方 Inspect 实现跨轮移除工具调用及结果，Cumulative 默认每轮最多 10 次工具调用、30 条新消息，并在需要时强制收尾。这里直接使用项目自己的工具预算、上下文处理和最终轮回答。离线全文语料、官方工具和补答流程属于不同实验协议，分数不能直接与官方排行榜比较。[官方多轮实现](https://github.com/dayoon-ko/CompLit/blob/main/complit/cumulative.py) · [论文](https://arxiv.org/abs/2610.28658)

开发测试使用 mock Agent 和 mock 服务。

```bash
python -B -m unittest tools.test_complit
```
