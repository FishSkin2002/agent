# LitSearch 检索测评

测评使用 LitSearch `full` split 的 597 道问题和 `corpus_clean` 的 64,183 篇论文。SQLite FTS5 在本地索引论文标题和摘要，统一召回前 20 篇。测评环境需要启用 SQLite FTS5，并安装项目依赖中的 PyArrow。 [LitSearch 数据集](https://huggingface.co/datasets/princeton-nlp/LitSearch) · [LitSearch 论文](https://aclanthology.org/2024.emnlp-main.840/)

在项目根目录运行以下命令准备数据。固定版本的查询和语料约需 1.26 GB。本地已有这两个配置的 Parquet 文件时，可用 `--data-dir` 指定包含 `query/` 和 `corpus_clean/` 的目录。 [固定数据版本](https://huggingface.co/datasets/princeton-nlp/LitSearch/tree/ff5596f547f65a3f097c2b31dc8200ad6c4f1f5b)

```bash
python -m pip install 'pyarrow>=16'
hf download princeton-nlp/LitSearch \
  query/full-00000-of-00001.parquet corpus_clean/full-0000{0..5}-of-00006.parquet \
  --repo-type dataset --revision ff5596f547f65a3f097c2b31dc8200ad6c4f1f5b --local-dir .litsearch
```

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode agent --limit 10 --output .litsearch/agent-preview.json
python eval_litsearch.py --mode bm25 --output .litsearch/bm25.json
python eval_litsearch.py --mode agent --output .litsearch/agent.json
```

- `bm25` 直接用问题中的词检索，所需操作都在本地完成。
- `agent` 每题调用 `config.yaml` 指定的模型准备检索参数，使用 `retrieval.rewrite`、`retrieval.expand` 和 `retrieval.hyde` 控制对应步骤。BM25 使用查询及改写、扩展后的检索词。启用 HyDE 时，使用百炼 `text-embedding-v4` 计算假设摘要与候选论文标题、摘要的向量，再用余弦相似度重排。模型收到的问题文本来自 LitSearch。 [API Key 配置](../README.md#mainpy)
- `--limit` 以数据集顺序取前 N 题，所有查询仍使用完整语料。省略该参数即可测评全部题目。

评分使用 LitSearch 的 `corpusid` 精确匹配。每题计算命中的标注论文占比，再按题目平均，报告全体、`specific` 和 `broad` 三组的 Recall@5 与 Recall@20。模型未生成有效工具调用的题目按零召回处理，百炼嵌入请求失败时使用 BM25 排名，摘要会分别报告两类次数。`--output` 保存逐题的标注 ID、检索 ID、排名指标和实际检索步骤，HyDE 重排成功时记为 `hyde_rerank`。

分数反映固定语料内的检索表现，线上 arXiv 另有自己的覆盖范围和排名。
