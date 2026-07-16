# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在使用本代码库中的代码时提供指导。

## 项目概述

RAGFlow 是一个基于深度文档理解的开源 RAG（检索增强生成）引擎。这是一个全栈应用程序，包含：

- Python 后端（基于 Flask 的 API 服务器）

- React/TypeScript 前端（使用 vitejs 构建）

- 基于 Docker 部署的微服务架构

- 多种数据存储（MySQL、Elasticsearch/Infinity、Redis、MinIO）

## 架构

### 后端 (`/api/`)

- **主服务器**：`api/ragflow_server.py` - Flask 应用程序入口点

- **应用**：`api/apps/` 中的模块化 Flask 蓝图，用于实现不同的功能：

- `kb_app.py` - 知识库管理

- `dialog_app.py` - 聊天/对话处理

- `document_app.py` - 文档处理

- `canvas_app.py` - 代理工作流画布

- `file_app.py` - 文件上传/管理

- **服务**：`api/db/services/` 中的业务逻辑

- **模型**：`api/db/services/` 中的数据库模型`api/db/db_models.py`

### 核心处理 (`/rag/`)

- **文档处理**：`deepdoc/` - PDF 解析、OCR、布局分析

- **LLM 集成**：`rag/llm/` - 用于聊天、嵌入和重排序的模型抽象

- **RAG 流水线**：`rag/flow/` - 分块、解析、分词

- **图 RAG**：`rag/graphrag/` - 知识图谱构建和查询

### 代理系统 (`/agent/`)

- **组件**：模块化工作流组件（LLM、检索、分类等）

- **模板**：预构建的代理工作流，位于 `agent/templates/`

- **工具**：外部 API 集成（Tavily、维基百科、SQL 执行等）

### 前端 (`/web/`)

- React/TypeScript，使用 vitejs框架

- shadcn/ui 组件

- 使用 Zustand 进行状态管理

- 使用 Tailwind CSS 进行样式设置

## 常用开发命令

### 后端开发

```bash
# 安装 Python 依赖

uv sync --python 3.13 --all-extras

uv run python3 download_deps.py

pre-commit install

# 启动依赖服务

docker compose -f docker/docker-compose-base.yml up -d

# 运行后端（需要服务正在运行）

source .venv/bin/activate

export PYTHONPATH=$(pwd)

bash docker/launch_backend_service.sh

# 运行测试

uv run pytest

# 代码检查

ruff check

ruff format

```

### 前端开发

```bash

cd web

npm install

npm run dev # 开发服务器

npm run build # 生产环境构建

npm run lint # ESLint

npm run test # Jest 测试

```

### Docker 开发

```bash

# 使用 Docker 构建完整栈

cd docker

docker compose -f docker-compose.yml up -d

# 检查服务器状态

docker logs -f ragflow-server

# 重建镜像

docker build --platform linux/amd64 -f Dockerfile -t infiniflow/ragflow:nightly .

```

## 关键配置文件

- `docker/.env` - Docker 部署的环境变量

- `docker/service_conf.yaml.template` - 后端服务配置

- `pyproject.toml` - Python 依赖项和项目配置

- `web/package.json` - 前端依赖项和脚本

## 测试

- **Python**：使用 pytest 并设置标记（p1/p2/p3 优先级）

- **前端**：使用 Jest 和 React Testing Library

- **API 测试**：HTTP API 和 SDK 测试分别位于 `test/` 和 `sdk/python/test/` 目录下

## 数据库引擎

RAGFlow 支持在 Elasticsearch（默认）和 Infinity 之间切换：

- 在 `docker/.env` 中设置 `DOC_ENGINE=infinity` 以使用 Infinity

- 需要重启容器：`docker compose down -v && docker compose up -d`

## 开发环境要求

- Python 3.10-3.13

- Node.js >=18.20.4

- Docker 和 Docker Compose

- uv 包管理器

- 16GB+ 内存，50GB+ 磁盘空间

1. 三思而后行。编写代码前，请先阅读现有文件。

2. 输出要简洁，但推理要透彻。

3. 尽量修改现有文件，而不是重写整个文件。

4. 不要重复阅读已经阅读过的文件。

5. 在宣布完成之前，请测试代码。

6. 不要使用吹捧式的开头或冗长的结尾。

7. 保持解决方案简洁明了。

8. 用户说明始终覆盖此文件。