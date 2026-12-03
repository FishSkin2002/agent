# 在本地切换 Qwen 模型

## 安装依赖

在 WSL/Linux x86_64、Python 3.12 和支持 CUDA 13.0 的 NVIDIA 驱动环境中，从项目根目录执行下列命令。项目使用 `vllm==0.33.0` 和提供 `hf` 命令的 `huggingface-hub==1.33.0`。vLLM 的 CUDA 13.0 发行版会解析与其匹配的 PyTorch 2.14.0 和 Transformers 依赖。 [vLLM GPU 安装文档](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [vLLM 0.33.0 的 CUDA 依赖](https://github.com/vllm-project/vllm/blob/v0.33.0/requirements/cuda.txt)

```bash
conda activate agent
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

## 下载权重

将模型完整下载到项目根目录的 `models/` 下。整个目录由 Git 忽略。

| `config.yaml` 的 `model` | 权重路径 | 官方仓库 |
| --- | --- | --- |
| `Qwen2.5-VL-3B-Instruct` | `models/Qwen2.5-VL-3B-Instruct/` | [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| `Qwen3-VL-4B-Instruct` | `models/Qwen3-VL-4B-Instruct/` | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| `Qwen3-VL-4B-Thinking` | `models/Qwen3-VL-4B-Thinking/` | [Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) |

在项目根目录，将下面的变量改成表中所选的模型名，运行一条下载命令即可。它会将权重分片、模型配置、分词器等文件放进对应目录。 [Hugging Face 下载文档](https://huggingface.co/docs/huggingface_hub/en/guides/cli#download-files)

```bash
qwen_model=Qwen3-VL-4B-Thinking
hf download "Qwen/$qwen_model" --local-dir "./models/$qwen_model"
```

启动时如果把 Hugging Face 仓库 ID 交给 vLLM，例如 `vllm serve Qwen/Qwen3-VL-4B-Thinking`，它会把缺失的权重下载到 Hugging Face 缓存。下面的命令使用 `./models/...` 本地路径，需先下载对应模型。`config.yaml` 中的 `model` 只决定智能体请求的服务模型名。 [vLLM 权重缓存参数](https://docs.vllm.ai/en/latest/cli/serve/#-download-dir)

当前显卡约有 8 GiB 显存，官方 Qwen3-VL-4B 权重约 8.9 GB。运行原版时还需要给 KV 缓存留空间，可以用 `--cpu-offload-gb` 将部分权重放在主存，或选择受支持的量化版本。 [官方权重文件](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking/tree/main) · [vLLM 权重卸载参数](https://docs.vllm.ai/en/latest/cli/serve/#-cpu-offload-gb)

## 启动模型服务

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
