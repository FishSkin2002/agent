# 在本地切换 Qwen 模型

将模型完整下载到项目根目录的 `models/` 下。整个目录由 Git 忽略。

| `config.yaml` 的 `model` | 权重路径 | 官方仓库 |
| --- | --- | --- |
| `Qwen2.5-VL-3B-Instruct` | `models/Qwen2.5-VL-3B-Instruct/` | [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| `Qwen3-VL-4B-Instruct` | `models/Qwen3-VL-4B-Instruct/` | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| `Qwen3-VL-4B-Thinking` | `models/Qwen3-VL-4B-Thinking/` | [Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) |

在安装了 vLLM 的模型服务环境中，从项目根目录运行对应命令。启动命令中的模型路径指向本地权重，`--served-model-name` 与配置值一致。示例共用 8000 端口，切换时先停止原来的服务。 [vLLM 服务参数](https://docs.vllm.ai/en/latest/cli/serve/) · [vLLM 工具调用](https://docs.vllm.ai/en/latest/features/tool_calling/)

**Qwen2.5-VL-3B-Instruct**

```bash
vllm serve ./models/Qwen2.5-VL-3B-Instruct \
  --served-model-name Qwen2.5-VL-3B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --chat-template ./tools/qwen2_5_vl_tools.jinja
```

**Qwen3-VL-4B-Instruct**

```bash
vllm serve ./models/Qwen3-VL-4B-Instruct \
  --served-model-name Qwen3-VL-4B-Instruct \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

**Qwen3-VL-4B-Thinking**

```bash
vllm serve ./models/Qwen3-VL-4B-Thinking \
  --served-model-name Qwen3-VL-4B-Thinking \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

Thinking 版的推理内容以淡色多行展开，Instruct 版会生成简短的思路摘要。调用工具时显示一行淡色提示和工具名。 [vLLM 推理流](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)

在 `config.yaml` 选择正在运行的模型。服务使用其他地址时，调整 `local_model_url`。

```yaml
model: Qwen3-VL-4B-Instruct
local_model_url: http://127.0.0.1:8000/v1
```

运行 `python main.py` 后，对话与检索规划都会调用该模型。将 `model` 改回 `deepseek-flash` 即可切回 DeepSeek。
