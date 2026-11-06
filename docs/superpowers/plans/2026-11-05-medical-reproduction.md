# Medical 工作台复现说明修订计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 将用户已恢复成功的 Windows CPU 医疗工作台环境转成仓库内一致、可执行的 README 和依赖安装说明。

**Architecture:** 保留三条独立实验/运行路线，以 `requirements-medical.txt` 加已验证环境 constraints 描述工作台安装；详细手册作为唯一完整流程，根 README 与工作台简介引用它。已有导出器修复保持不变，不升级运行环境、不重建索引。

**Tech Stack:** Python 3.10.20 / uv venv、PyTorch 2.6.0 CPU、Transformers 4.57.6、NumPy 2.2.6、Node 24.16.0、FastAPI、React/Vite。

**Spec:** 用户本轮要求按本地恢复结果修改 README 和 requirements；审查发现记录在当前会话。

## Global Constraints

- 已训练选择头要求 scikit-learn 1.7.2、joblib 1.5.2；不重新训练。
- BGE-M3 固定 revision `5617a9f61b028005a4858fdac845db406aefb181`。
- 文档统一模型 `models/bge-m3`、bundle `src/backend/data/medical`、PathRAG `deps/PathRAG`。
- 工作台推荐端口 18000 / 18173，前端显式设置 API_PROXY_TARGET。
- 全部缓存可设置到项目内 `.runtime`；不写个人机器绝对路径或密钥。
- 不推送、不停止服务、不发送模型问答请求；保持旧代理/正式实验依赖独立。

## Review Focus

- 新克隆没有本机私有 Git 忽略规则，应版本化忽略 medical bundle。
- Python 3.10 不应混装 Python 3.11 实验依赖或运行其整套测试。
- 模型/缓存目录和端口在不同文档、不同终端中必须一致。
- 已有 bundle 应拒绝覆盖，并给出更新到新目录的说明。
- 历史浏览器 QA 未拦截流式 API，不能再承诺离线或推荐运行。

### Task 1: 已验证依赖入口

- [x] 从仓库外恢复清单生成不含本机路径的 `constraints-medical-py310.txt`，将 CPU local version 规范为 torch 2.6.0；声明只验证 Windows CPU。
- [x] 将 medical requirements 接入 constraints，明确关键版本；给包元数据增加入口说明。
- [x] 为前端 package.json / lockfile 根包补齐已安装 Vite 的 Node 约束。
- [x] 验证所有约束满足当前环境，运行 uv 安装 dry-run 与 pip check；不改变依赖。

### Task 2: 当前运行手册与 README

- [x] 重写 `file/MEDICAL_WORKBENCH.md`：PowerShell + uv、CPU torch、固定模型下载/hash、导入/preflight、两窗口启动、健康检查、测试、故障排查与复现边界。
- [x] 更新 README 的工作台入口、测试分组与固定上游准备命令。
- [x] 更新 `file/WORKBENCH_README.md` 为一致的概览，撤下错误的 QA 离线保证。
- [x] `.gitignore` 添加项目内 `.runtime/` 与 `src/backend/data/medical/`。

### Task 3: 核对与交付

- [x] 检查 Markdown 链接、命令路径、旧选择头描述及机器路径泄露。
- [x] 按文档运行 preflight、工作台测试、前端 build，核验现有服务仍健康。
- [x] 审阅最终 diff，报告本地修改及已执行检查，明确未推送。

## 验证记录

- uv medical + dev 安装演练：Would make no changes；115 包依赖兼容。
- 当前环境的预检通过，112 项工作台测试通过，前端 TypeScript / Vite 构建通过。
- 15 个 PowerShell 示例解析、本地 Markdown 链接、Node engines 与锁文件一致性通过。
- 隔离临时 Git 仓库验证 medical bundle 和 .runtime 忽略规则有效。
- 固定上游工具识别仓库内 LightRAG / PathRAG 标记成功，未额外下载 benchmark。
- 独立只读审阅未发现阻断安装的问题；现有前后端健康检查正常。
- 验证边界：没有从空目录重新下载全部依赖，没有调用外部模型问答；不将已安装环境 dry-run 描述为完整在线重装。
- 执行裁定：这是文档和依赖约束同步，不新增镜像实现的测试；沿用已验证回归和实际预检。根据用户对当前恢复目录的修改授权直接编辑当前工作区，保留上轮导出器修复，未提交或推送。

- 后续交付授权：用户已要求提交并推送本轮修改至 origin/main；上文未提交/未推送描述的是文档修改阶段的状态。
