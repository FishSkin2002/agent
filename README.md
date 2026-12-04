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

## `eval_litsearch.py`

```bash
python eval_litsearch.py --mode bm25 --limit 10
python eval_litsearch.py --mode agent --limit 10 --output .litsearch/agent-preview.json
```

- `--mode bm25` 使用原始问题做本地检索。`--mode agent` 使用 `config.yaml` 中的模型准备检索参数，也是默认模式。
- `--data-dir` 指定包含 `query/` 和 `corpus_clean/` 的 LitSearch 数据目录，默认 `.litsearch`。
- `--limit` 只测前 N 道题，省略时测评全部问题。
- `--output` 将逐题结果写入指定的 JSON 文件。测评摘要会输出到终端。
