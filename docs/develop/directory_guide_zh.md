# RAGFlow 目录与文件中文说明书

> 面向初级 Python 程序员：先搞清「每个文件夹干什么」，再查「`api/` 里每个文件干什么」。  
> 配套学习路径见 [learn_ragflow_zh.md](./learn_ragflow_zh.md)。

---

## 1. 怎么读这份说明书

1. **先看第 2 节**：熟悉仓库顶层每个目录的职责。
2. **再看第 3 节**：建立「前端 → API → 任务 → RAG/解析 → 存储」的整体图景。
3. **深入后端时读第 4 节**：`api/` 做到每个 `.py` 文件一句话说明。
4. **关心解析/前端时读第 5 节**：`rag/`、`deepdoc/`、`agent/`、`web/` 等写到子目录级。

本文档**不**逐文件罗列 `test/`、`node_modules`、`__pycache__` 或日志文件。

---

## 2. 顶层目录一览

| 路径 | 作用 |
|------|------|
| `admin/` | 运维管理：Admin Server + CLI，监控服务健康、管理用户/租户与资源。 |
| `agent/` | Agent 画布引擎：DSL 编排、组件、外部工具、插件与代码沙箱。 |
| `api/` | Python 后端：Quart HTTP API、Peewee 模型与业务 Service；入口 `api/ragflow_server.py`。 |
| `bin/` | 预留二进制输出目录（当前多为占位）。 |
| `cmd/` | Go 入口：`server_main.go` / `admin_server.go` / `ragflow_cli.go`，实现见 `internal/`。 |
| `common/` | 跨模块公共库：配置、工具函数、文档存储抽象、外部数据源连接器。 |
| `conf/` | 运行配置与映射：`service_conf.yaml`、索引 mapping、模型厂商 JSON、密钥等。 |
| `deepdoc/` | 深度文档理解：各格式 Parser + OCR / 版面 / 表格视觉模型。 |
| `docker/` | Docker Compose 全栈部署：依赖服务、`.env`、配置模板与启动脚本。 |
| `docs/` | 官方文档（基础、指南、管理、开发、参考）。 |
| `example/` | 调用示例：HTTP / SDK / 聊天 Widget demo。 |
| `helm/` | Kubernetes Helm Chart。 |
| `internal/` | Go 服务核心：handler / router / service / dao / engine 等。 |
| `mcp/` | MCP Server/Client，对外暴露可被 AI 调用的 RAGFlow 工具接口。 |
| `memory/` | 长期记忆：消息与检索服务（适配 ES / Infinity 等）。 |
| `rag/` | RAG 核心：分块策略、LLM 抽象、检索 NLP、GraphRAG、流水线与任务执行器。 |
| `scripts/` | 仓库级脚本目录（部分工具在 `tools/scripts/`）。 |
| `sdk/` | 官方 Python SDK（`sdk/python/ragflow_sdk/`）。 |
| `test/` | 测试：单元、HTTP/SDK/Web API、Playwright、benchmark。 |
| `tools/` | 外围工具：Firecrawl、微信通道、迁移脚本等。 |
| `web/` | React/TypeScript 前端（Vite），产品 UI。 |

**初学建议优先顺序**：`api/` → `rag/` → `deepdoc/` → `web/src/` → `agent/` → `docker/`。

---

## 3. 模块关系简图

```mermaid
flowchart LR
    subgraph FE["web/"]
        Pages["pages/"]
        FESvc["services/"]
        ApiTs["utils/api.ts"]
    end

    subgraph API["api/"]
        Server["ragflow_server.py"]
        Rest["apps/restful_apis/"]
        DbSvc["db/services/"]
        Models["db/db_models.py"]
    end

    subgraph Worker["rag/svr/"]
        Executor["task_executor.py"]
    end

    subgraph Core["核心处理"]
        RagApp["rag/app/ 分块"]
        Deepdoc["deepdoc/ 解析"]
        Agent["agent/ 画布"]
    end

    subgraph Store["基础设施"]
        MySQL[(MySQL)]
        Redis[(Redis)]
        ES[(ES/Infinity)]
        MinIO[(MinIO)]
    end

    Pages --> FESvc --> ApiTs
    ApiTs -->|HTTP /api/v1| Rest
    Server --> Rest
    Rest --> DbSvc --> Models
    DbSvc -->|任务入队| Redis
    Redis --> Executor
    Executor --> Deepdoc
    Executor --> RagApp
    Executor --> ES
    DbSvc --> MinIO
    Models --> MySQL
    Rest --> Agent
```

---

## 4. `api/` 文件级说明

统一约定：

- 新版 REST：注册到 **`/api/v1/...`**（`apps/restful_apis/`、`apps/sdk/`）
- 旧版模块路由：注册到 **`/v1/{模块名}/...`**（如 `llm_app.py` → `/v1/llm/...`）

### 4.1 `api/` 根目录

| 文件 | 作用 |
|------|------|
| `api/__init__.py` | `api` 包入口；预留运行时类型检查开关（默认关闭）。 |
| `api/constants.py` | API 层常量（名称长度、版本号、超时等），避免魔法数字散落。 |
| `api/ragflow_server.py` | **主入口**：初始化日志/配置/数据库，加载路由与插件，启动 HTTP，并维护文档解析进度刷新。 |
| `api/settings.py` | 占位模块；实际全局配置在 `common/settings.py`。 |
| `api/validation.py` | 启动前环境校验：Python 版本等检查（import 时可能执行）。 |

### 4.2 `api/apps/`（应用与路由装配）

| 文件 | 作用 |
|------|------|
| `api/apps/__init__.py` | **Quart 应用工厂**：创建 `app`、CORS/Session、登录鉴权、`register_page` 自动挂路由。 |
| `api/apps/llm_app.py` | 租户级 LLM 配置（`/v1/llm`）：厂商、API Key、模型增删启停。 |
| `api/apps/backward_compat.py` | 旧版 API 兼容层：废弃路径转发到新 REST，并打迁移日志。 |

### 4.3 `api/apps/auth/`（第三方登录）

| 文件 | 作用 |
|------|------|
| `api/apps/auth/__init__.py` | OAuth/OIDC/GitHub 客户端工厂。 |
| `api/apps/auth/oauth.py` | 通用 OAuth2 授权码流程。 |
| `api/apps/auth/oidc.py` | OIDC：发现端点、校验 id_token、合并 userinfo。 |
| `api/apps/auth/github.py` | GitHub OAuth：固定端点并拉取主邮箱。 |

### 4.4 `api/apps/restful_apis/`（HTTP 业务接口）

| 文件 | 作用 |
|------|------|
| `agent_api.py` | Agent/Canvas：智能体 CRUD、会话、组件调试、Webhook、补全。 |
| `chat_api.py` | Chat 对话助手：配置、会话消息、流式补全、语音等。 |
| `chunk_api.py` | Chunk 分块：列表/增删改与批量操作。 |
| `connector_api.py` | 外部数据源连接器：同步配置、日志、OAuth、连通测试。 |
| `dataset_api.py` | Dataset 知识库：CRUD、标签、图谱、索引、元数据。 |
| `document_api.py` | Document 文档：上传、解析触发、元数据、预览下载。 |
| `file_api.py` | 文件柜：上传、文件夹、移动、下载、路径。 |
| `file2document_api.py` | 文件柜文件关联进知识库（无需重传）。 |
| `langfuse_api.py` | Langfuse 可观测性 API Key 管理。 |
| `mcp_api.py` | MCP 服务器配置 CRUD、导入导出、测试。 |
| `memory_api.py` | 长期记忆：记忆库与消息写入、语义搜索。 |
| `openai_api.py` | OpenAI 兼容聊天接口（外部 SDK + SSE）。 |
| `plugin_api.py` | 列出已加载 LLM 插件工具元数据。 |
| `search_api.py` | Search 搜索应用 CRUD 与流式问答。 |
| `stats_api.py` | 使用统计：PV/UV、Token、响应速度等。 |
| `system_api.py` | 系统运维：健康检查、版本、Token、日志级别。 |
| `task_api.py` | 取消/停止后台解析等任务。 |
| `tenant_api.py` | 团队：邀请、移除、列表、接受邀请。 |
| `user_api.py` | 用户与认证：注册登录、OAuth、资料、密码重置。 |

### 4.5 `api/apps/sdk/`（SDK / 嵌入式兼容）

| 文件 | 作用 |
|------|------|
| `dify_retrieval.py` | Dify 外部知识库兼容检索。 |
| `doc.py` | SDK 文档：下载、触发/停止解析、跨库检索测试。 |
| `session.py` | 嵌入式 Bot / Searchbot 会话与流式对话。 |

### 4.6 `api/apps/services/`（API 业务编排层）

位于「路由」与「`db/services`」之间：复杂校验、跨表编排写在这里。

| 文件 | 作用 |
|------|------|
| `__init__.py` | 包说明。 |
| `canvas_replica_service.py` | Redis 中 Agent 运行时 Canvas 副本的创建/加载/加锁更新。 |
| `dataset_api_service.py` | 知识库 API 业务：CRUD、GraphRAG/RAPTOR、检索测试等。 |
| `document_api_service.py` | 文档 API 业务：重命名、分块方法、状态重置与字段映射。 |
| `file_api_service.py` | 文件柜 API 业务封装。 |
| `memory_api_service.py` | Memory CRUD、消息检索与权限校验。 |

### 4.7 `api/db/`（数据库与运行时）

| 文件 | 作用 |
|------|------|
| `__init__.py` | 公共枚举与常量（角色、文件类型、任务类型等）。 |
| `db_models.py` | **Peewee 全部表模型**、连接池、建表与迁移。 |
| `db_utils.py` | 批量插入、动态条件等数据库通用工具。 |
| `init_data.py` | 种子数据：超级用户、LLM 厂商、画布模板等。 |
| `runtime_config.py` | 进程内运行时配置（DEBUG、端口、ENV 字典）。 |
| `reload_config_base.py` | 可热加载配置基类。 |
| `template_utils.py` | 画布模板分类字段规范化。 |

### 4.8 `api/db/services/`（业务数据访问层）

| 文件 | 作用 |
|------|------|
| `__init__.py` | 包工具（如文件名去重）。 |
| `common_service.py` | CRUD 基类，供其它 Service 继承。 |
| `user_service.py` | User / Tenant / UserTenant。 |
| `knowledgebase_service.py` | 知识库 KB CRUD 与权限相关查询。 |
| `document_service.py` | 文档元数据、解析状态；`run()` 触发入队。 |
| `file_service.py` | 文件树与上传文件记录。 |
| `file2document_service.py` | File ↔ Document 关联。 |
| `task_service.py` | Task 表 + Redis 入队（`queue_tasks`）。 |
| `dialog_service.py` | **RAG 对话核心**：检索 + Prompt + LLM。 |
| `conversation_service.py` | 会话消息历史。 |
| `llm_service.py` / `tenant_llm_service.py` | 全局 LLM 目录与租户模型/密钥。 |
| `canvas_service.py` | Agent/DataFlow 画布持久化。 |
| `user_canvas_version.py` | 画布版本历史。 |
| `search_service.py` | Search 应用配置。 |
| `memory_service.py` | Memory 实体配置。 |
| `mcp_server_service.py` | MCP 注册信息。 |
| `connector_service.py` | 连接器与同步日志。 |
| `api_service.py` | APIToken、开放 API 会话。 |
| `doc_metadata_service.py` | 文档级 metadata（索引侧）。 |
| `chunk_feedback_service.py` | 分块点赞/点踩影响召回。 |
| `pipeline_operation_log_service.py` | 解析流水线操作日志。 |
| `langfuse_service.py` | Langfuse 密钥持久化。 |
| `system_settings_service.py` | 系统设置键值。 |
| `evaluation_service.py` | RAG 评测相关数据。 |

### 4.9 `api/db/joint_services/`（跨表联合）

| 文件 | 作用 |
|------|------|
| `__init__.py` | 包说明：多表/多领域联合逻辑。 |
| `user_account_service.py` | 注册时创建用户、租户、LLM 配置与根目录；删户清理。 |
| `tenant_model_service.py` | 按 ID/类型/名称解析可用 LLM 配置。 |
| `memory_message_service.py` | 记忆消息写入、向量化与序号维护。 |

### 4.10 `api/utils/`（API 工具）

| 文件 | 作用 |
|------|------|
| `__init__.py` | 包公共工具（如字典还原对象）。 |
| `api_utils.py` | 统一 JSON 响应、鉴权/校验装饰器、请求解析。 |
| `validation_utils.py` | Pydantic 请求体校验（数据集/文档等）。 |
| `crypt.py` | RSA：配合前端加密传输密码。 |
| `file_utils.py` | 文件类型、缩略图、PDF 修复、路径消毒。 |
| `health_utils.py` | 依赖健康检查（DB/Redis/ES/MinIO/worker）。 |
| `web_utils.py` | 邮件、OTP、HTML→PDF、URL/SSRF 校验。 |
| `json_encode.py` | 扩展 JSON 序列化（datetime 等）。 |
| `configs.py` | 受限 Pickle+Base64 安全序列化。 |
| `commands.py` | CLI：重置密码等运维命令。 |
| `common.py` | 字符串/哈希等小工具。 |
| `image_utils.py` | 分块多图拼接写入对象存储。 |
| `memory_utils.py` | Memory API 数据格式化。 |
| `reference_metadata_utils.py` | 检索引用与文档元数据挂载。 |
| `tenant_utils.py` | 租户模型 ID/名称解析。 |
| `email_templates.py` | 邮件 HTML（Jinja2）模板。 |
| `base64_image.py` / `log_utils.py` | 占位或已迁至 `common/` 的能力。 |

### 4.11 `api/common/`（API 公共小模块）

| 文件 | 作用 |
|------|------|
| `base64.py` | UTF-8 字符串 Base64 编码（非加密）。 |
| `check_team_permission.py` | 团队共享：能否访问他人知识库/文件。 |
| `exceptions.py` | 管理端业务异常（带 code/message）。 |

---

## 5. 其它核心模块（子目录级）

### 5.1 `rag/` — RAG 核心

| 路径 | 说明 |
|------|------|
| `rag/svr/` | 后台进程：任务执行、数据源同步等。 |
| `rag/svr/task_executor.py` | **解析流水线核心**：消费 Redis → 解析 → 分块 → 向量化 → 写索引。 |
| `rag/app/` | 按场景分块策略（`naive`/`paper`/`book`/`table`/`qa` 等）。 |
| `rag/llm/` | Chat / Embedding / Rerank / CV / OCR / TTS 等厂商抽象。 |
| `rag/nlp/` | 分词、查询、混合检索（如 `search.py`）。 |
| `rag/graphrag/` | 知识图谱构建与图谱检索。 |
| `rag/prompts/` | Prompt 模板与 `generator.py` 拼装。 |
| `rag/flow/` | 数据处理流水线（入库/调试画布）。 |
| `rag/utils/` | ES/Infinity/Redis/对象存储连接封装。 |
| `rag/advanced_rag/` | 高级检索（如 DeepResearcher）。 |
| `rag/raptor.py` | RAPTOR 层次摘要。 |

### 5.2 `deepdoc/` — 文档解析

| 路径 | 说明 |
|------|------|
| `deepdoc/parser/` | PDF/DOCX/Excel/PPT/HTML/Markdown 等格式解析器。 |
| `deepdoc/parser/resume/` | 简历专用解析与实体抽取。 |
| `deepdoc/vision/` | OCR、版面识别、表格结构识别。 |

### 5.3 `agent/` — Agent 工作流

| 路径 | 说明 |
|------|------|
| `agent/canvas.py` | **画布执行核心**：解析 DSL、调度组件。 |
| `agent/component/` | 节点：Begin、LLM、Categorize、Switch、Loop 等。 |
| `agent/tools/` | 外部工具：检索、搜索、SQL、代码执行等。 |
| `agent/plugin/` | 插件加载（如 LLM tools）。 |
| `agent/sandbox/` | 安全代码沙箱执行环境。 |
| `agent/templates/` | 预置 Agent/流水线 JSON 模板。 |

### 5.4 `web/src/` — 前端

| 路径 | 说明 |
|------|------|
| `pages/` | 页面：知识库、对话、Agent、搜索、记忆、设置、管理端等。 |
| `services/` | 调用后端 API 的封装。 |
| `utils/api.ts` | **前后端路径常量中心**（`/api/v1` 与 `/v1`）。 |
| `utils/next-request.ts` | Axios 客户端：鉴权、错误处理。 |
| `routes.tsx` | React Router 路由树。 |
| `components/` | 公共 UI（含 shadcn）。 |
| `hooks/` | 共享 Hooks。 |
| `locales/` | 国际化文案（`zh.ts` / `en.ts`）。 |

### 5.5 `common/` — 公共库

| 路径 / 文件 | 说明 |
|-------------|------|
| `common/settings.py` | 加载 `service_conf`，初始化文档引擎与对象存储。 |
| `common/data_source/` | 外部数据源连接器（GDrive、Notion、GitHub 等）。 |
| `common/doc_store/` | 文档/向量存储抽象（ES / Infinity 等）。 |
| 其它根模块 | `config_utils.py`、`log_utils.py`、`file_utils.py`、`constants.py` 等横切能力。 |

### 5.6 `docker/` — 部署与本地启动

| 文件 | 说明 |
|------|------|
| `docker-compose.yml` | 全栈编排（含 RAGFlow 服务）。 |
| `docker-compose-base.yml` | 仅依赖：MySQL、ES/Infinity、Redis、MinIO 等。 |
| `.env` | 端口、`DOC_ENGINE`、镜像、密码等环境变量。 |
| `service_conf.yaml.template` | 后端连接配置模板（启动时渲染）。 |
| `entrypoint.sh` | 容器入口：启停 API、task_executor、Admin、MCP 等。 |
| `launch_backend_service.sh` | **源码开发**一键启动 API + 多个 task_executor。 |

### 5.7 其它顶层（简表）

| 路径 | 说明 |
|------|------|
| `conf/` | 模型厂商 JSON、mapping、本地 `service_conf` 等。 |
| `sdk/python/` | 官方 Python SDK。 |
| `mcp/` | MCP 服务端脚本与协议实现。 |
| `memory/` | 记忆子系统实现。 |
| `admin/` | 管理端服务与客户端。 |
| `internal/` + `cmd/` | Go 侧服务与入口（可选/并行演进）。 |
| `test/` | 自动化测试与用例。 |
| `docs/` | 用户与开发者文档（含本文与学习指南）。 |

---

## 6. 推荐阅读路径

结合 [learn_ragflow_zh.md](./learn_ragflow_zh.md)：

```
1. api/ragflow_server.py              服务怎么启动
2. api/apps/__init__.py               路由与登录怎么挂上
3. api/apps/restful_apis/document_api.py   上传/解析 API
4. api/db/services/file_service.py    文件进 MinIO
5. api/db/services/task_service.py    任务进 Redis
6. rag/svr/task_executor.py           解析 → 向量库
7. api/apps/restful_apis/chat_api.py  对话 API
8. api/db/services/dialog_service.py  RAG 问答核心
9. web/src/utils/api.ts               前端路径对照
```

---

## 7. 相关文档

- [学习指南 learn_ragflow_zh.md](./learn_ragflow_zh.md)
- [源码启动 launch_ragflow_from_source.md](./launch_ragflow_from_source.md)
- [MCP 启动 mcp/launch_mcp_server.md](./mcp/launch_mcp_server.md)

---

*基于当前仓库结构整理；路径变更以源码为准。*
