# Medical 工作台：安装、启动与验证

本手册对应当前 `main` 的 Medical Web 工作台，按实际恢复成功的 **Windows / PowerShell / CPU** 环境整理。实验训练与评估的 Python 3.11 环境另见根 [README](../README.md)，不要将其 `requirements.txt` 或 `requirements-official-api.txt` 混装进本环境。

工作台复用仓库已有产物，无需重新建图、生成语料 embedding 或训练选择头：

- Vector：199 个 Chunk 的 BGE-M3 向量索引。
- LightRAG / PathRAG：共用 LightRAG 构建的 Medical 图谱，3,396 个节点、5,693 条关系、199 个 Chunk。旧独立 PathRAG 图谱仅作归档。
- Adaptive：300 题实验中的 **BGE-M3 CLS + 加权 Logistic Regression** 选择头，开发集 276 题，银标阈值 0.60、容差 0.10。这些是训练标签参数，不是网页路由时再执行的概率门槛。
- 回答统一由工作台生成器调用配置的 LLM API；图检索的关键词提取也可能调用 API。

## 1. 前提与目录

准备 Git、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Node.js。已验证版本是 Python **3.10.20**、uv **0.11.7**、Node **24.16.0**。前端要求 Node `^20.19.0 || >=22.12.0`；Node 18 不满足。

以下命令从仓库根目录执行。首次可以运行 `git clone --branch main https://github.com/Jiejiezi-jie/2026graph.git` 后进入 `2026graph`；已有工作目录不要重复克隆。推荐将仓库放在空间充足的磁盘，模型权重约 2.27 GB，环境与缓存还需额外空间。

| 用途 | 仓库内路径 |
|---|---|
| Python 环境 | `.venv/` |
| 模型 | `models/bge-m3/` |
| 导入的运行数据 | `src/backend/data/medical/` |
| 固定上游源码 | `deps/LightRAG/`、`deps/PathRAG/` |
| 安装和模型缓存 | `.runtime/` |

上游源码已随仓库提供，不必额外安装 PathRAG 的整套 provider 依赖。环境、模型、缓存和运行数据由仓库 `.gitignore` 排除；原始已构建索引和选择头仍保存在版本化的 `result/` 中。

## 2. 新建独立环境并安装依赖

以下是新机器或新克隆的步骤，已有正常环境可跳到启动部分。先在 PowerShell 中将缓存放到仓库所在磁盘；后续安装命令继续在同一窗口执行：

```powershell
Set-Location '<仓库根目录>'
$runtimeRoot = Join-Path (Get-Location).Path '.runtime'
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeRoot 'tmp') | Out-Null
$env:UV_CACHE_DIR = Join-Path $runtimeRoot 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtimeRoot 'python'
$env:TEMP = Join-Path $runtimeRoot 'tmp'
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $runtimeRoot 'hf-cache'
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME 'datasets'
$env:TIKTOKEN_CACHE_DIR = Join-Path $runtimeRoot 'tiktoken-cache'
$env:PYTHONUTF8 = '1'

uv python install 3.10.20
uv venv --python 3.10.20 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements-medical.txt -r requirements-dev.txt
uv pip check --python .venv/Scripts/python.exe
```

先从 CPU 源安装 PyTorch，第二步安装其他依赖时保留满足约束的 `2.6.0+cpu`。`requirements-medical.txt` 自动引用 [constraints-medical-py310.txt](../constraints-medical-py310.txt)，约束到已验证的包版本；它不是其他操作系统或 GPU 环境的完整锁文件。

关键组合为 PyTorch `2.6.0+cpu`、Transformers `4.57.6`、NumPy `2.2.6`、scikit-learn `1.7.2`、joblib `1.5.2`。选择头反序列化要求匹配 scikit-learn 版本，不能随意升级。`src/backend/pyproject.toml` 单独安装只覆盖旧应用包元数据，完整 Medical 运行时应使用根目录的 medical requirements。

已安装 Python 3.10 时，可用 `py -3.10 -m venv .venv` 替代两条 uv Python/venv 命令，再用 `.venv/Scripts/python.exe -m pip install ...` 安装同样的 CPU PyTorch 和两份 requirements。无需激活环境，后续直接使用虚拟环境解释器路径。

## 3. 下载并校验 BGE-M3

继续在上述窗口执行，只下载 dense 编码所需的六个文件，固定为恢复时验证的原版本：

```powershell
& .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir='models/bge-m3', allow_patterns=['config.json','pytorch_model.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model'])"

$expected = 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38'
$actual = (Get-FileHash -LiteralPath 'models/bge-m3/pytorch_model.bin' -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw 'BGE-M3 权重校验失败，请重新下载。' }
```

权重大小应为 2,271,145,830 字节。下载阶段需要联网，不要提前开启 Hugging Face 离线模式。

查询编码必须保持 **1024 维、CLS pooling、L2 normalize**。检索编码最大长度为 2048；Adaptive 按训练配置使用 512。更换模型或 pooling 后不能继续假定旧索引兼容。

## 4. 导入已构建索引和选择头

在仓库根目录执行：

```powershell
& .\.venv\Scripts\python.exe src/backend/scripts/prepare_medical.py --repo . --ref HEAD --output src/backend/data/medical
```

导入器读取指定 Git 提交的索引、适配器源码和选择头，记录 SHA-256；当前导出器会将新版分目录适配器整理为运行时包。默认安装加权 BGE 选择头，`--legacy-router` 只用于明确需要旧 TF-IDF 路线的历史复现。

输出目录已存在时会拒绝覆盖。已有正常 bundle 不要重复导入；要更新整个快照，先导入到新的目录，验证后在启动参数中切换。只更新选择头时，停止后端后执行：

```powershell
& .\.venv\Scripts\python.exe src/backend/scripts/install_medical_router.py --repo . --ref HEAD --bundle src/backend/data/medical
```

安装器保留旧模型和 `bundle-before-router-*.json` 清单。不要直接复制未记录哈希的文件覆盖 bundle。新克隆使用 `HEAD` 即可；历史提交必须先确保已 fetch，浅克隆不一定含旧提交。

## 5. 后端预检与启动

打开 PowerShell，进入仓库根目录。每次新开终端都重新设置以下进程环境变量：

```powershell
Set-Location '<仓库根目录>'
$runtimeRoot = Join-Path (Get-Location).Path '.runtime'
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeRoot 'tmp') | Out-Null
$env:TEMP = Join-Path $runtimeRoot 'tmp'
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $runtimeRoot 'hf-cache'
$env:HF_DATASETS_CACHE = Join-Path $env:HF_HOME 'datasets'
$env:TIKTOKEN_CACHE_DIR = Join-Path $runtimeRoot 'tiktoken-cache'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'

& .\.venv\Scripts\python.exe src/backend/scripts/serve_web.py --check --port 18000 --medical-bundle src/backend/data/medical --medical-embedding-path models/bge-m3 --medical-pathrag-root deps/PathRAG
```

应出现 `Index and runtime preflight passed.`。预检检查文件、索引与依赖配置，不加载模型权重，也不调用 API；它不等于完整问答已通过。

预检成功后在同一窗口启动，并保持窗口开启：

```powershell
& .\.venv\Scripts\python.exe -u src/backend/scripts/serve_web.py --port 18000 --medical-bundle src/backend/data/medical --medical-embedding-path models/bge-m3 --medical-pathrag-root deps/PathRAG
```

后端地址为 `http://127.0.0.1:18000`。启动器默认端口仍为 8000，这里的 `--port 18000` 是显式选择。停止服务按 Ctrl+C。若端口已被本项目服务占用，复用已有服务，不要重复启动。

## 6. 前端启动与连接检查

另开 PowerShell：

```powershell
Set-Location '<仓库根目录>'
$runtimeRoot = Join-Path (Get-Location).Path '.runtime'
New-Item -ItemType Directory -Force -Path (Join-Path $runtimeRoot 'tmp') | Out-Null
$env:TEMP = Join-Path $runtimeRoot 'tmp'
$env:TMP = $env:TEMP
$env:npm_config_cache = Join-Path $runtimeRoot 'npm-cache'
$env:API_PROXY_TARGET = 'http://127.0.0.1:18000'
Set-Location src/frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 18173 --strictPort
```

打开 [工作台](http://127.0.0.1:18173/)。前端默认端口仍为 5173，默认 API 代理仍指向 8000；本手册显式设置为 **18173 → 18000**。更换后端端口时同时修改 `API_PROXY_TARGET`，并重启 Vite。两边终端都需要保持运行。

可在第三个终端检查：

```powershell
Invoke-RestMethod http://127.0.0.1:18000/api/health
Invoke-RestMethod http://127.0.0.1:18173/api/health
Invoke-RestMethod http://127.0.0.1:18173/api/retrieval/methods
```

两次健康检查均应显示 `status=ok`、`retrieval_ready=true`、`runtime_issues=[]`。页面应显示 Medical、索引就绪和四种检索方式。首次加载完整图谱会计算显示布局；3,396 个节点及 5,693 条关系全部载入后，默认按局部阅读视角展示，可点“全局”查看完整规模。

在侧栏“API 设置”填写 Key 和 Base URL。网页保存的 Key 只存在当前后端内存中，重启后需重新配置；也可由后端进程环境变量提供 Key。健康接口中的 `api_key_configured=true` 只表示有配置，不代表已验证 Key 有效。

外部生成模型由 `LLM_MODEL` 环境变量控制；未设置时使用代码默认值。请确认配置的 API 提供方支持该模型，再发真实问题。

## 7. 测试与验收边界

在安装好 medical + dev requirements 的环境中、仓库根目录执行。若是新终端，先按第 5 节设置 TEMP、HF_HOME 等缓存变量：

```powershell
& .\.venv\Scripts\python.exe -m pytest test/workbench -q
Set-Location src/frontend
npm run build
```

`test/workbench` 是工作台测试范围，不要求调用外部 LLM。正式实验和训练测试还需要 Python 3.11 实验依赖，不能在医疗环境中直接用 `pytest test -q` 代替。

`src/frontend/qa/*.js` 是历史浏览器驱动片段，不是可直接 `node` 执行的测试入口。部分脚本只拦截旧 `/api/query`，未覆盖现在的 `/api/query/stream`；**不要把它们作为无 API 调用的离线验收命令**。本手册不运行这些片段。

实际恢复时验证了 112 项工作台测试、前端生产构建、真实 BGE 编码、Adaptive 分类、Vector Top-3 召回，以及 LightRAG / PathRAG 从共享图谱初始化。没有因此宣称外部 API 的完整回答已验证。

需要检查真实问答时，可在网页选 Adaptive、Top-K=5，输入：

> How are the Philadelphia chromosome and BCR::ABL1 related to chronic myeloid leukemia?

这一步会使用所配置的模型 API。观察 routing、retrieval、result 三阶段，以及路由分数、图谱命中和答案依据；某道题的路由结果不是检索质量保证。

## 常见问题

| 现象 | 检查与处理 |
|---|---|
| `Failed to fetch` | 先检查两项服务是否仍运行，再检查 18173 的 `/api/health`。前端必须代理到实际后端端口；浏览器保留页面不代表服务仍存活。 |
| 缺少 PathRAG 源码 | 指定 `--medical-pathrag-root deps/PathRAG`，确认目录中的 `UPSTREAM_COMMIT` 存在且等于 `32567bfc93605b8393996d5fa9ccdc0edbb865b2`。 |
| 模型找不到或维度不对 | 核对 `models/bge-m3` 的六个文件、权重 hash 与 1024 维配置。 |
| 模型/缓存写入 C 盘失败 | 在执行安装、测试或启动的那个终端重新设置缓存变量；新终端不会继承另一个终端的 `$env:` 设置。 |
| 导出包缺少初始化文件或 relative import 报错 | 使用包含医疗导出器兼容修复的代码，导出到新目录；旧错误 bundle 不会随代码更新自动修复。 |
| `MISSING_API_KEY` / 鉴权失败 | 在当前后端会话重新保存 API 配置；核对 Key、Base URL 和模型名。 |
| 预检成功但首问较慢 | 预检不加载 BGE 权重；CPU 首次编码需要模型载入。 |

## 方法参数和数据边界

- Vector：Top-K 为 Chunk 候选数，默认 5。
- LightRAG：Top-K 传入 `chunk_top_k`；“图谱候选”传入图检索 `top_k`，默认 40；默认模式 hybrid。
- PathRAG：Top-K 传入路径检索 `top_k`；模式 hybrid，上下文预算为文本/全局/局部 2000/1500/1500。若对齐原实验参数，手动设为 40。
- Adaptive：将用户 Top-K 传给选中的方法；选择 LightRAG 时使用 hybrid + 图谱候选 40。分类概率不是答案正确率。

网页统一了答案生成提示词，并非自动重放原 benchmark。公平对比还需固定问题、各方法参数、生成模型、提示词和评分配置。

导入的索引原文保留在 bundle 内，不要求网页额外下载 `data/vendor/GraphRAG-Benchmark`。首次 PathRAG 查询会在 `runtime/pathrag-shared/<内容哈希>/` 建立同源索引兼容副本；运行时可能更新缓存和查询历史，原版本化索引保持在 `result/`。要复现某次导入，请保存 `bundle.json` 中的来源提交和模型哈希。
