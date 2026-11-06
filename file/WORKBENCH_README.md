# 知图 · Medical 检索工作台

FastAPI + React/Cytoscape 知识检索工作台。Vector、LightRAG、PathRAG 和 Adaptive 使用同一 Medical 语料，展示检索证据与回答的关系。

## 安装与启动

**首次安装请按 [MEDICAL_WORKBENCH.md](MEDICAL_WORKBENCH.md) 完整操作**：

1. 安装 uv、Python 3.10.20 和满足 `^20.19.0 || >=22.12.0` 的 Node（已验证 Node 24.16.0）。
2. 创建 `.venv`，安装 CPU PyTorch 2.6.0，然后安装根目录 `requirements-medical.txt` 与 `requirements-dev.txt`。medical requirements 自动引用已验证版本约束。
3. 下载固定版本 BGE-M3 到 `models/bge-m3`，校验权重 SHA-256。
4. 用 `src/backend/scripts/prepare_medical.py --repo . --ref HEAD --output src/backend/data/medical` 导入已有索引与加权 BGE 选择头。不要覆盖已有 bundle。
5. 预检后启动后端 18000；在另一终端显式设置 `API_PROXY_TARGET=http://127.0.0.1:18000`，启动前端 18173。

网页地址：[检索工作台](http://127.0.0.1:18173/)。API 文档：[FastAPI](http://127.0.0.1:18000/docs)。前后端终端均须保持运行；网页 API 设置可配置当前会话的 Key 和 Base URL。

手册包括可复制的 PowerShell 命令、缓存目录设置和重启步骤。代码默认端口仍为后端 8000、前端 5173；更换端口必须同时设置前端代理。

## 当前功能

- **数据**：导入 bundle 内含 Medical 原文、199 个 Chunk 和已有向量索引。网页无需另下载 GraphRAG-Bench；不现场建图。
- **共享图谱**：LightRAG 和 PathRAG 使用 LightRAG 构建的同一张图，3,396 个节点、5,693 条关系。PathRAG 建立独立运行副本隔离缓存。
- **Adaptive**：BGE-M3 CLS + 加权 Logistic Regression，只执行预测选中的一个检索器。分类概率不代表答案正确率。
- **图谱交互**：全量载入、默认局部阅读、全局总览、节点详情、展开/收起，以及实际检索命中的高亮。
- **查询流**：`POST /api/query/stream` 分阶段返回 `routing → retrieval → result`。原 `POST /api/query` 接口仍保留。
- **回答与历史**：统一生成器生成带依据的回答，在本地保存查询、证据、耗时与错误信息。网页配置的 API Key 仅存后端内存。

## 代码与运行数据

| 目录 | 用途 |
|---|---|
| `src/backend/app/` | FastAPI、检索接入、统一生成与历史 |
| `src/backend/scripts/` | bundle 导出、选择头更新和启动预检 |
| `src/frontend/` | React/Cytoscape 工作台 |
| `deps/LightRAG/`、`deps/PathRAG/` | 固定提交的上游源码 |
| `src/backend/data/medical/` | 本地运行 bundle、缓存和查询历史，被 Git 忽略 |
| `test/workbench/` | 工作台 pytest 测试 |

`src/backend/pyproject.toml` 是旧应用包元数据，不能代替完整 medical requirements。Python 3.11 的训练/正式评测依赖使用独立环境。

## 验证

从仓库根目录，在已安装 medical + dev requirements 且配置了缓存目录的环境执行：

```powershell
& .\.venv\Scripts\python.exe -m pytest test/workbench -q
Set-Location src/frontend
npm run build
```

`src/frontend/qa/*.js` 是历史浏览器驱动片段，缺少统一 runner，且部分只拦截旧 `/api/query`，未覆盖 `/api/query/stream`。它们不是当前推荐的离线验收入口，也不能保证不调用真实 API。

预检、图谱预览和本地路由成功，不代表外部模型回答已验证。真实问题测试会调用配置的 LLM API；方法参数及公平比较边界见 [完整手册](MEDICAL_WORKBENCH.md#方法参数和数据边界)。
