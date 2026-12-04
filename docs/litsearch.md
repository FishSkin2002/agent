# LitSearch 检索测评

测评使用 LitSearch `full` split 的 597 道问题和 `corpus_clean` 的 64,183 篇论文。SQLite FTS5 在本地索引论文标题和摘要，每次检索最多返回 20 篇。测评环境需要启用 SQLite FTS5，并安装项目依赖中的 PyArrow。 [LitSearch 数据集](https://huggingface.co/datasets/princeton-nlp/LitSearch) · [LitSearch 论文](https://aclanthology.org/2024.emnlp-main.840/)

在项目根目录运行以下命令准备数据。固定版本的查询和语料约需 1.26 GB。本地已有这两个配置的 Parquet 文件时，可用 `--data-dir` 指定包含 `query/` 和 `corpus_clean/` 的目录。 [固定数据版本](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/ff5596f547f65a3f097c2b31dc8200ad6c4f1f5b)

```bash
python -m pip install 'pyarrow>=16'
hf download princeton-nlp/LitSearch \
  query/full-00000-of-00001.parquet corpus_clean/full-0000{0..5}-of-00006.parquet \
  --repo-type dataset --revision ff5596f547f65a3f097c2b31dc8200ad6c4f1f5b --local-dir .litsearch
```

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode single-step --limit 10 --output .litsearch/single-step-preview.json
python eval_litsearch.py --mode agent --max-searches 5 --limit 10 --output .litsearch/agent-preview.json
```

## 评测模式

- `agent` 通过与 `main.py` 相同的工具调用循环执行。评测进程把 `search_arxiv` 绑定到本地语料。每次工具响应提供论文 ID、标题和摘要，由 Agent 决定是否换词、继续检索或结束。Agent 从历次结果中选出论文，按相关性提交最多 20 个 ID。候选收满 20 篇时，评测要求提交 20 个不同的 ID。标准答案只在评分时使用。
- `single-step` 保留原先一次模型生成检索参数、一次工具检索的实验。最终排名采用检索器的输出。旧版本以 `--mode agent` 生成的报告属于此基线。
- `bm25` 直接检索原始问题，全程在本地运行。

`--max-searches` 适用于 `agent`，默认 5，可设为 1、3、5、10 等正整数。即使设为 1，Agent 仍会读取工具响应并提交最终排序。`--limit` 按数据集顺序取前 N 题，省略时运行全部题目。每题始终使用完整语料。

两种模型模式读取 `config.yaml` 中的模型和 `retrieval.rewrite`、`retrieval.expand`、`retrieval.hyde` 开关。改写和扩展组成一个检索式，返回零篇时同一次工具调用会回退到基础检索。启用 HyDE 后，模型可以为某次检索提供假设摘要，由百炼 `text-embedding-v4` 重排同一批候选。百炼嵌入请求失败时使用 BM25 排名。各模式使用同一语料和单次 20 篇候选预算，最终评分上限固定为 20 篇。多次检索的摘要会累积到模型上下文中，运行较高调用上限时需要相应的模型上下文容量。

## 评测指标

| 字段 | 计算方式 |
| --- | --- |
| `first_step_recall@5/20` | 第一次工具调用返回的排名与标准答案匹配。首次调用失败或未调用时记 0。 |
| `final_recall@5/20` | 对 Agent 最终提交的前 5/20 个位置评分。重复或从未召回的 ID 占原有位置，该位置记 0。 |
| `cumulative_recall` | 用历次实际召回的全部论文去重后计算召回率，不设排名截断。 |
| `average_tool_calls`、`tool_call_error_rate` | 实际执行的工具调用次数和失败调用比例。调用上限拦截的额外请求不计入实际执行次数。 |
| `token_usage`、`elapsed_seconds` | 累加模型服务返回的输入、输出和总 Token，以及每题的模型和检索耗时。耗时从索引完成后计起。Token 缺失时保留覆盖次数，完全缺失的字段为 `null`。 |

Recall 使用 LitSearch 的 `corpusid` 精确匹配，先计算每题命中的标注论文比例，再按全体、`specific` 和 `broad` 分组取平均。最终 JSON 无法解析或工具调用消息中断循环时，Final Recall 记 0，已召回候选仍用于计算 Cumulative Recall。循环中断单独记录在该题的错误字段。两种基线保留原有的 `recall@5` 和 `recall@20` 字段。`--output` 额外保存逐题评分、历次搜索参数和检索式、各次返回的论文 ID、最终排名及错误。

分数反映固定语料内的检索表现，线上 arXiv 另有自己的覆盖范围和排名。
