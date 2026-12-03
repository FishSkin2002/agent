# Agent

以下命令在项目根目录运行。

## `main.py`

```bash
python main.py
python main.py "找几篇关于零样本稠密检索的论文"
```

第一条开启多轮对话，输入 `/exit` 或按 `Ctrl+D` 退出。第二条回答一次后退出。模型和检索选项读取 [config.yaml](config.yaml)。

## `eval_litsearch.py`

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode agent --limit 10 --output .litsearch/agent-preview.json
```

- `--mode bm25` 使用原始问题做本地检索。`--mode agent` 使用 `config.yaml` 中的模型准备检索参数，也是默认模式。
- `--data-dir` 指定包含 `query/` 和 `corpus_clean/` 的 LitSearch 数据目录，默认 `.litsearch`。
- `--limit` 只测前 N 道题，省略时测评全部问题。
- `--output` 将逐题结果写入指定的 JSON 文件。测评摘要会输出到终端。
