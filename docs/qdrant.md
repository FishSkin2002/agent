# 启用论文正文知识库

## 启动 Qdrant

如果从 WSL 使用 Docker Desktop，在 **Settings → Resources → WSL Integration** 中启用运行 Agent 的发行版，然后在该发行版的终端执行以下命令。命名卷 `agent-qdrant-data` 保存正文库，主机端口 `6333` 绑定到本机回环地址。[Docker Desktop WSL 设置](https://docs.docker.com/desktop/features/wsl/) · [Qdrant 本地启动](https://qdrant.tech/documentation/quickstart/)

```bash
docker run -d --name agent-qdrant --restart unless-stopped \
  -p 127.0.0.1:6333:6333 \
  -v agent-qdrant-data:/qdrant/storage \
  qdrant/qdrant:v1.20.3
curl -fsS http://127.0.0.1:6333/readyz
```

`readyz` 请求成功后启动 Agent。若刚启动时未就绪，查看 `docker logs agent-qdrant` 后再检查。启动已创建的容器用 `docker start agent-qdrant`。

## 配置 Agent

复制 `configs/default.yaml` 为 `configs/qdrant.yaml`，把以下设置合并进对应段落。Agent 在首次保存正文时创建集合和索引。

```yaml
rag:
  enabled: true
  collections:
    paper_fulltext: true
  qdrant:
    url: http://127.0.0.1:6333
    collection: paper_fulltext

retrieval:
  rewrite: true
  expand: true
  hyde: true
```

在项目根目录的 `.env` 或环境变量中设置 `DASHSCOPE_API_KEY`，供正文向量生成和重排使用。如果连接启用了身份验证的 Qdrant，设置 `QDRANT_API_KEY` 并将 `rag.qdrant.url` 指向该服务。正文检索的专用重排会向百炼发送原始问题和候选片段。[百炼重排 API](https://www.alibabacloud.com/help/en/model-studio/text-rerank-api)

```bash
python main.py --config qdrant
```

在对话中给出 arXiv ID 并明确要求把正文加入知识库。保存后可提出关于方法或实验的问题，并指定检索论文正文知识库。

## 后台向量化

入库先保存论文题录和正文片段，再为对应论文版本提交向量任务。首次提交最多同步等待 20 秒。超过等待预算后，工具返回 `ingest_status: pending`，正文已经可以按关键词检索，Agent 可以继续调用工具。同一知识库中的同一论文版本共用正在执行的任务。

任务成功或失败后的状态会随下一次模型请求提交。如果模型先尝试结束本轮，Agent 会暂缓提交回答，后台结果到达后带上结果续答。如果还有未返回的后台任务且本轮已连续 20 分钟没有成功的同步工具调用或后台结果，Agent 会用 `timeout` 标记未返回的任务，关闭工具并让模型收尾。已提交的向量任务继续运行，并按批保存进度。

每批嵌入请求使用独立的 30 秒超时和项目的固定重试规则。已生成的向量逐批保存。请求最终失败时，标题摘要、正文和已写入的向量仍可使用。再次入库会补齐缺失的向量。队列和状态写入 SQLite，同一 SQLite 数据库和 Qdrant 集合中的重复任务使用文件锁协调。中断当轮回答时，已提交任务会继续收尾，正常退出程序会等已提交任务结束。如果进程被强制终止，下次用相同知识库配置启动时会接续未完成的任务。

## 查询如何执行

同一组 `retrieval` 开关控制在线 arXiv 和正文知识库。正文检索保留原始问题，并将启用的改写和扩展加入关键词与向量召回。HyDE 的假设摘要作为额外向量查询。在线 arXiv 检索则对召回后的标题摘要计算向量相似度，按 HyDE 重排。

正文库用 Qdrant 的 BM25 和密集向量召回，用 RRF 融合候选，再用百炼 `qwen3-rerank` 对候选片段重排。最终结果按片段返回，并附论文版本和原文定位。向量生成失败时可继续用 BM25，重排失败时返回召回排名。工具的 `retrieval_steps` 会显示实际执行的步骤。[Qdrant 混合检索](https://qdrant.tech/documentation/hybrid-queries/) · [HyDE 原论文](https://aclanthology.org/2023.acl-long.99/)
