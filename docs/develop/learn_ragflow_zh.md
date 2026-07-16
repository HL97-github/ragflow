# RAGFlow 项目学习指南（中文）

> 面向初级 Python 程序员，帮助你从零理解 RAGFlow 的目录结构、模块职责、前后端对接方式与推荐学习路径。

---

## 1. 项目是什么

**RAGFlow** 是一个开源的 **RAG（检索增强生成）** 引擎，核心能力是：

1. **深度文档理解**：解析 PDF、Word、表格、图片等多种格式
2. **知识库管理**：上传文档 → 分块（Chunk）→ 向量化 → 存入检索引擎
3. **智能问答**：基于知识库检索相关内容，再交给大模型生成答案
4. **Agent 工作流**：可视化编排 LLM、检索、工具调用等节点
5. **多租户与模型管理**：支持多种 LLM 厂商、Embedding、Rerank 模型

技术栈概览：

| 层级 | 技术 |
|------|------|
| 后端 API | Python 3.10–3.13，**Quart**（异步 Flask 风格） |
| 前端 | React + TypeScript，**Vite** 构建 |
| ORM | **Peewee** |
| 任务队列 | Redis + 独立 **task_executor** 进程 |
| 存储 | MySQL（元数据）、Elasticsearch/Infinity（向量检索）、MinIO（文件）、Redis（缓存/会话） |
| 部署 | Docker Compose |

---

## 2. 顶层目录结构

```
ragflow/
├── api/              # 后端 HTTP API、数据库模型、业务服务
├── rag/              # RAG 核心：检索、分块、LLM 封装、GraphRAG
├── deepdoc/          # 文档解析：PDF OCR、布局分析、各类格式 Parser
├── agent/            # Agent 画布：组件、工具、沙箱执行
├── common/           # 公共工具、配置、数据源连接器
├── web/              # React 前端
├── docker/           # Docker 部署配置
├── sdk/              # Python SDK（对外 API 调用）
├── test/             # 单元测试与 API 测试
├── admin/            # 管理后台相关
├── internal/         # Go 服务（部分 API 的替代实现，可选）
├── conf/             # 模型厂商配置 JSON
└── docs/             # 官方文档
```

**建议优先阅读的目录**：`api/` → `rag/` → `deepdoc/` → `web/src/`。

> 更细的「目录与文件说明书」（含 `api/` 每个 `.py`）见 [directory_guide_zh.md](./directory_guide_zh.md)。

---

## 3. 系统架构（一图看懂）

```mermaid
flowchart TB
    subgraph Frontend["前端 web/"]
        Pages["pages/ 页面"]
        Services["services/ API 封装"]
        Utils["utils/api.ts 路径常量"]
    end

    subgraph Backend["后端 api/"]
        Server["ragflow_server.py 入口"]
        Apps["apps/ REST 路由"]
        Svc["db/services/ 业务逻辑"]
        Models["db/db_models.py 数据模型"]
    end

    subgraph Worker["异步任务 rag/svr/"]
        Executor["task_executor.py 文档解析/向量化"]
    end

    subgraph Core["RAG 核心"]
        Deepdoc["deepdoc/ 文档解析"]
        RAG["rag/ 检索与分块"]
        Agent["agent/ 工作流引擎"]
    end

    subgraph Storage["基础设施"]
        MySQL[(MySQL)]
        ES[(ES / Infinity)]
        MinIO[(MinIO)]
        Redis[(Redis)]
    end

    Pages --> Services --> Utils
    Services -->|HTTP /api/v1, /v1| Apps
    Apps --> Svc --> Models
    Svc --> RAG
    Svc --> Agent
    Executor --> Deepdoc
    Executor --> RAG
    Models --> MySQL
    RAG --> ES
    Svc --> MinIO
    Apps --> Redis
    Svc -->|投递任务| Redis
    Redis --> Executor
```

---

## 4. 后端模块详解

### 4.1 启动入口

| 文件 | 作用 | 默认端口 |
|------|------|----------|
| `api/ragflow_server.py` | 主 API 服务入口 | **9380** |
| `rag/svr/task_executor.py` | 文档解析、向量化等后台任务 | 无 HTTP（消费 Redis 队列） |
| `docker/launch_backend_service.sh` | 本地开发一键启动脚本 | — |

`ragflow_server.py` 启动流程简述：

1. 初始化日志、配置（`common/settings`）
2. 初始化数据库表与种子数据（`init_web_db`, `init_web_data`）
3. 加载 Agent 插件（`GlobalPluginManager`）
4. 启动文档进度更新线程
5. 运行 Quart 应用 `app.run(port=9380)`

### 4.2 API 路由注册机制

核心文件：`api/apps/__init__.py`

- 框架：**Quart**（`app = Quart(__name__)`）
- 自动扫描并注册 Blueprint：
  - `api/apps/*_app.py` → 前缀 `/v1/{page_name}`
  - `api/apps/restful_apis/*.py` → 前缀 `/api/v1`
  - `api/apps/sdk/*.py` → 前缀 `/api/v1`
- API 版本常量：`api/constants.py` 中 `API_VERSION = "v1"`

**两套 URL 前缀并存（重要）**：

| 前缀 | 示例 | 说明 |
|------|------|------|
| `/api/v1/...` | `/api/v1/datasets` | 新版 RESTful API，前端主要使用 |
| `/v1/...` | `/v1/llm/list` | 旧版/遗留路由，部分功能仍走这里 |

### 4.3 REST API 模块（`api/apps/restful_apis/`）

| 文件 | 功能域 | 典型路由 |
|------|--------|----------|
| `user_api.py` | 用户、登录、OAuth | `/api/v1/auth/login`, `/api/v1/users/me` |
| `dataset_api.py` | 知识库（Dataset）CRUD | `/api/v1/datasets` |
| `document_api.py` | 文档上传、管理 | `/api/v1/datasets/{id}/documents` |
| `chunk_api.py` | 分块增删改查 | `/api/v1/datasets/{id}/documents/{doc_id}/chunks` |
| `chat_api.py` | 对话助手 | `/api/v1/chats`, `/api/v1/chats/{id}/completions` |
| `agent_api.py` | Agent 画布 | `/api/v1/agents`, `/api/v1/agents/{id}/sessions` |
| `search_api.py` | 搜索应用 | `/api/v1/searches` |
| `file_api.py` | 文件管理 | `/api/v1/files` |
| `memory_api.py` | 记忆功能 | `/api/v1/memories`, `/api/v1/messages` |
| `mcp_api.py` | MCP 服务器配置 | `/api/v1/mcp/servers` |
| `connector_api.py` | 数据源连接器 | `/api/v1/connectors` |
| `openai_api.py` | OpenAI 兼容接口 | `/api/v1/openai/{chat_id}/chat/completions` |
| `plugin_api.py` | 插件/工具 | `/api/v1/plugin/tools` |
| `task_api.py` | 任务状态 | 任务相关 |
| `system_api.py` | 系统配置 | 系统信息 |
| `stats_api.py` | 统计 | `/api/v1/system/stats` |

### 4.4 遗留 App 模块（`api/apps/`）

| 文件 | 前缀 | 功能 |
|------|------|------|
| `llm_app.py` | `/v1/llm` | LLM 厂商、API Key、模型列表 |
| `backward_compat.py` | `/api/v1`, `/v1` | 旧 API 兼容层 |

### 4.5 业务服务层（`api/db/services/`）

API 路由层应尽量薄，复杂逻辑放在 Service：

| Service | 职责 |
|---------|------|
| `knowledgebase_service.py` | 知识库 CRUD、权限 |
| `document_service.py` | 文档状态、解析进度 |
| `dialog_service.py` | **RAG 对话核心**：检索 → 拼装 Prompt → 调用 LLM |
| `conversation_service.py` | 会话消息存储 |
| `task_service.py` | 异步任务创建与状态 |
| `file_service.py` | 文件上传、MinIO 交互 |
| `llm_service.py` | LLM/Embedding/Rerank 调用封装 |
| `canvas_service.py` | Agent 画布持久化 |
| `search_service.py` | 搜索应用逻辑 |
| `connector_service.py` | 外部数据源同步 |

### 4.6 数据模型（`api/db/db_models.py`）

使用 **Peewee ORM**，主要实体包括：

- `User`, `Tenant` — 用户与租户
- `Knowledgebase` — 知识库（前端称 Dataset）
- `Document`, `File`, `File2Document` — 文档与文件
- `Task` — 解析/向量化任务
- `Dialog`, `Conversation` — 对话助手与会话
- `UserCanvas` — Agent 画布
- `APIToken` — API 密钥

---

## 5. RAG 核心模块（`rag/`）

### 5.1 文档解析策略（`rag/app/`）

按文档类型选择不同 Parser，例如：

| 文件 | 适用场景 |
|------|----------|
| `naive.py` | 通用文本 |
| `paper.py` | 论文 |
| `book.py` | 书籍 |
| `laws.py` | 法律文档 |
| `table.py` | 表格 |
| `qa.py` | 问答对 |
| `presentation.py` | PPT |
| `picture.py` | 图片 |
| `audio.py` | 音频 |

`task_executor.py` 根据文档的 `parser_id` 调度对应解析器。

### 5.2 深度文档理解（`deepdoc/`）

```
deepdoc/
├── parser/          # 各格式解析器（pdf, docx, excel, html...）
│   └── pdf_parser.py
└── vision/          # OCR、版面分析、表格结构识别
    ├── ocr.py
    └── layout_recognizer.py
```

### 5.3 其他重要子目录

| 路径 | 作用 |
|------|------|
| `rag/llm/` | Chat/Embedding/Rerank/CV 模型抽象 |
| `rag/nlp/` | 分词、检索、相似度 |
| `rag/prompts/` | Prompt 模板生成 |
| `rag/graphrag/` | 知识图谱 RAG |
| `rag/flow/` | 数据处理流水线 |
| `rag/utils/` | ES/Infinity/Redis 连接封装 |
| `rag/svr/task_executor.py` | **后台任务执行器（必读）** |

### 5.4 文档处理数据流

```
用户上传文件
    → file_api / document_api 接收
    → FileService 存 MinIO，Document 写入 MySQL
    → TaskService 创建 Task，消息入 Redis 队列
    → task_executor 消费任务
        → deepdoc 解析文档
        → rag/app 分块
        → Embedding 向量化
        → 写入 ES/Infinity
    → DocumentService.update_progress() 更新进度
    → 前端轮询或 WebSocket 看到「解析完成」
```

---

## 6. Agent 模块（`agent/`）

```
agent/
├── canvas.py              # 画布执行引擎
├── component/             # 工作流节点（LLM、检索、循环、分类...）
│   ├── llm.py
│   ├── begin.py
│   └── retrieval.py
├── tools/                 # 外部工具（Tavily、SQL、代码执行...）
├── plugin/                # 插件系统
├── sandbox/               # 代码沙箱执行环境
└── templates/             # 预置 Agent 模板（JSON）
```

- 前端页面：`web/src/pages/agent/`
- 后端 API：`api/apps/restful_apis/agent_api.py`
- 业务逻辑：`api/db/services/canvas_service.py`

---

## 7. 前端模块详解（`web/`）

### 7.1 技术栈

- **React 18** + **TypeScript**
- **Vite** 构建（`vite.config.ts`）
- **React Router** 路由（`src/routes.tsx`）
- **TanStack Query** 数据请求
- **Zustand** 状态管理
- **Tailwind CSS** + **shadcn/ui** 组件

### 7.2 目录结构

```
web/src/
├── pages/           # 页面（按功能分目录）
├── services/        # 后端 API 调用封装
├── utils/
│   ├── api.ts       # 所有 API 路径常量（前后端对接的关键文件）
│   ├── request.ts   # 旧版 HTTP 客户端（deprecated）
│   └── next-request.ts  # 新版 Axios 封装
├── hooks/           # React Hooks
├── components/      # 公共组件
├── locales/         # 国际化（zh.ts, en.ts）
└── routes.tsx       # 路由定义
```

### 7.3 主要页面与路由

| 路由 | 页面目录 | 功能 |
|------|----------|------|
| `/home` | `pages/home` | 首页 |
| `/datasets` | `pages/datasets` | 知识库列表 |
| `/dataset/files/:id` | `pages/dataset/` | 知识库详情、文档管理 |
| `/chats` | `pages/next-chats` | 对话助手列表 |
| `/chat/:id` | `pages/next-chats/chat` | 聊天界面 |
| `/agents` | `pages/agents` | Agent 列表 |
| `/agent/:id` | `pages/agent` | Agent 画布编辑器 |
| `/searches` | `pages/next-searches` | 搜索应用 |
| `/memories` | `pages/memories` | 记忆管理 |
| `/files` | `pages/files` | 文件管理 |
| `/user-setting/*` | `pages/user-setting` | 用户设置、模型、API Key |
| `/admin/*` | `pages/admin` | 管理后台 |

完整路由枚举见 `web/src/routes.tsx` 中的 `Routes` 枚举。

### 7.4 前端 Service 与后端 API 映射

| 前端 Service | 对应后端 | 主要功能 |
|--------------|----------|----------|
| `user-service.ts` | `user_api.py` | 登录、注册、用户信息 |
| `knowledge-service.ts` | `dataset_api.py`, `document_api.py`, `chunk_api.py` | 知识库、文档、分块 |
| `next-chat-service.ts` | `chat_api.py` | 对话助手 |
| `agent-service.ts` | `agent_api.py` | Agent |
| `search-service.ts` | `search_api.py` | 搜索 |
| `file-manager-service.ts` | `file_api.py` | 文件 |
| `memory-service.ts` | `memory_api.py` | 记忆 |
| `data-source-service.ts` | `connector_api.py` | 数据源 |
| `mcp-server-service.ts` | `mcp_api.py` | MCP |
| `dataflow-service.ts` | pipeline 相关 | 数据流水线 |

---

## 8. 前后端对接要点

### 8.1 API 路径约定

前端统一在 `web/src/utils/api.ts` 定义路径：

```typescript
const webAPI = `/v1`;           // 旧版路由
const restAPIv1 = `/api/v1`;    // 新版 RESTful 路由（主流）
```

示例：

```typescript
kbList: `${restAPIv1}/datasets`,
login: `${restAPIv1}/auth/login`,
llmList: `${webAPI}/llm/list`,
```

### 8.2 开发环境代理

`web/vite.config.ts` 将前端请求代理到后端：

| 前端路径 | 代理目标（python 模式） |
|----------|-------------------------|
| `/api/*` | `http://127.0.0.1:9380/` |
| `/v1/*` | `http://127.0.0.1:9380/` |
| `/api/v1/admin/*` | `http://127.0.0.1:9381/` |

本地开发：

```bash
# 终端 1：启动基础服务
docker compose -f docker/docker-compose-base.yml up -d

# 终端 2：启动后端
export PYTHONPATH=$(pwd)
bash docker/launch_backend_service.sh

# 终端 3：启动前端
cd web && npm install && npm run dev
```

前端默认：`http://localhost:8000`（或 vite 配置的端口）  
后端 API：`http://localhost:9380`

### 8.3 认证方式

1. 登录：`POST /api/v1/auth/login` → 返回 `Authorization` token
2. 前端存入 `localStorage`，后续请求带 Header：`Authorization: <token>`
3. 服务端同时支持 **Redis Session**（OAuth 回调场景）
4. 装饰器 `@login_required` 保护需登录的路由

相关文件：

- 后端：`api/apps/__init__.py`（`login_required`, `login_user`）
- 前端：`web/src/utils/authorization-util.ts`

### 8.4 响应格式

后端统一 JSON 结构（`api/utils/api_utils.py`）：

```json
{
  "code": 0,
  "message": "success",
  "data": { ... }
}
```

`code !== 0` 表示业务错误；HTTP 401 会触发前端跳转登录页。

### 8.5 流式对话（SSE）

聊天与 Agent 的 completion 接口支持 **Server-Sent Events** 流式返回。  
前端在 `next-chat-service.ts` / `agent-service.ts` 中处理流式响应。

---

## 9. 基础设施与配置

### 9.1 Docker 服务（`docker/docker-compose-base.yml`）

| 服务 | 作用 | 典型端口 |
|------|------|----------|
| mysql | 元数据 | 5455 |
| es01 / infinity | 向量检索 | 1200 |
| redis | 缓存、任务队列、Session | 6379 |
| minio | 对象存储（原始文件） | 9000 |

### 9.2 关键配置文件

| 文件 | 作用 |
|------|------|
| `docker/.env` | Docker 环境变量（端口、镜像、DOC_ENGINE） |
| `docker/service_conf.yaml.template` | 后端连接 MySQL/ES/Redis/MinIO 的地址 |
| `pyproject.toml` | Python 依赖（uv 管理） |
| `web/package.json` | 前端依赖 |

### 9.3 文档引擎切换

在 `docker/.env` 中：

```env
DOC_ENGINE=elasticsearch   # 默认
# DOC_ENGINE=infinity      # 切换为 Infinity
```

---

## 10. 推荐学习路径

### 阶段一：跑通环境（1–2 天）

1. 阅读 `README_zh.md`
2. 用 Docker 启动完整栈：`cd docker && docker compose up -d`
3. 浏览器访问 UI，创建知识库、上传 PDF、发起对话
4. 阅读 `docs/develop/launch_ragflow_from_source.md` 搭建源码调试环境

### 阶段二：理解请求链路（3–5 天）

按一条完整链路跟代码：

**链路 A：用户登录**

```
pages/login-next → user-service.ts → POST /api/v1/auth/login
→ user_api.py → UserService
```

**链路 B：上传文档**

```
pages/dataset → knowledge-service.ts → POST /api/v1/datasets/{id}/documents
→ document_api.py → FileService → TaskService → Redis
→ task_executor.py → deepdoc → rag/app → ES
```

**链路 C：RAG 对话**

```
pages/next-chats/chat → next-chat-service.ts → POST /api/v1/chats/{id}/completions
→ chat_api.py → dialog_service.py → rag/nlp/search → LLM
```

### 阶段三：深入核心模块（1–2 周）

| 优先级 | 文件 | 学习目标 |
|--------|------|----------|
| ⭐⭐⭐ | `api/apps/__init__.py` | 路由注册、认证 |
| ⭐⭐⭐ | `api/db/services/dialog_service.py` | RAG 问答核心逻辑 |
| ⭐⭐⭐ | `rag/svr/task_executor.py` | 文档解析流水线 |
| ⭐⭐ | `deepdoc/parser/pdf_parser.py` | PDF 如何被解析 |
| ⭐⭐ | `rag/nlp/search.py` | 向量检索 |
| ⭐⭐ | `web/src/utils/api.ts` | 前后端路径对照 |
| ⭐ | `agent/canvas.py` | Agent 执行引擎 |

### 阶段四：动手实践

1. 给 `dataset_api.py` 加一个简单只读接口，前端 `knowledge-service.ts` 调用它
2. 阅读 `test/testcases/` 下的 API 测试，学习如何写 pytest
3. 修改 `rag/prompts/` 中某个 Prompt，观察回答变化
4. 运行 `uv run pytest test/unit_test/...` 熟悉测试结构

---

## 11. 常用命令速查

```bash
# Python 环境
uv sync --python 3.12 --all-extras
uv run python3 download_deps.py

# 启动基础依赖
docker compose -f docker/docker-compose-base.yml up -d

# 启动后端（源码）
export PYTHONPATH=$(pwd)   # Linux/Mac
# Windows PowerShell: $env:PYTHONPATH = (Get-Location).Path
bash docker/launch_backend_service.sh

# 启动前端
cd web && npm run dev

# 测试
uv run pytest
uv run pytest test/unit_test/api/db/services/test_dialog_service_final_answer.py -v

# 代码检查
ruff check
ruff format
cd web && npm run lint
```

---

## 12. 调试技巧

1. **看日志**：`docker/ragflow-logs/ragflow_server.log`、`task_executor_*.log`
2. **API 调试**：登录后从浏览器 DevTools → Network 复制 `Authorization`，用 curl/Postman 调 `/api/v1/...`
3. **断点调试**：设置 `RAGFLOW_DEBUGPY_LISTEN=5678`，用 VS Code 附加到 `ragflow_server.py`
4. **追踪任务**：MySQL `task` 表查看文档解析任务状态与错误信息
5. **检索验证**：在知识库页面使用「召回测试」（`/retrieval`）直接测向量检索结果

---

## 13. 名词对照

| 前端/UI | 后端/数据库 | 说明 |
|---------|-------------|------|
| Dataset / 知识库 | Knowledgebase | 存文档和向量的容器 |
| Document / 文档 | Document | 知识库中的单个文件 |
| Chunk / 分块 | 存在 ES/Infinity 中 | 检索的最小单元 |
| Chat / 对话助手 | Dialog | 绑定知识库与 Prompt 的聊天配置 |
| Agent | UserCanvas | 可视化工作流 |
| Search | Search | 独立的搜索应用 |

---

## 14. 延伸阅读

- **目录与文件说明书**（顶层文件夹 + `api/` 每个 `.py`）：[directory_guide_zh.md](./directory_guide_zh.md)
- 官方文档：`docs/` 目录
- 源码启动：`docs/develop/launch_ragflow_from_source.md`
- MCP 服务：`docs/develop/mcp/launch_mcp_server.md`
- Python SDK：`sdk/python/`
- HTTP API 测试：`test/testcases/test_http_api/`

---

*文档基于当前仓库源码结构整理，随版本迭代部分路径可能变化，以代码为准。*
