---

sidebar_position: 3

slug: /launch_ragflow_from_source

sidebar_custom_props: {

categoryIcon: LucideMonitorPlay

}
---
# 从源代码启动服务

本指南将解释如何从源代码设置 RAGFlow 服务。按照本指南操作，您将能够使用源代码进行调试。

## 目标受众

已添加新功能或修改现有代码并希望使用源代码进行调试的开发人员，*前提是*他们的机器已设置好目标部署环境。

## 先决条件

- CPU ≥ 4 核

- 内存 ≥ 16 GB

- 磁盘 ≥ 50 GB

- Docker ≥ 24.0.0 和 Docker Compose ≥ v2.26.1

:::提示

如果您尚未在本地计算机（Windows、Mac 或 Linux）上安装 Docker，请参阅[安装 Docker Engine](https://docs.docker.com/engine/install/)指南。

:::

## 从源代码启动服务

要从源代码启动 RAGFlow 服务：

### 克隆 RAGFlow 代码库

```bash

git clone https://github.com/infiniflow/ragflow.git

cd ragflow/

```

### 安装 Python 依赖项

1. 安装 uv：

```bash

pipx install uv

```

2. 安装 RAGFlow 服务的 Python 依赖项：

```bash

uv sync --python 3.12 --frozen

```

*将创建一个名为 `.venv` 的虚拟环境，并将所有 Python 依赖项安装到该新环境中。*

如果需要对 RAGFlow 服务运行测试，请安装测试依赖项：

```bash

uv sync --python 3.12 --group test --frozen && uv pip install sdk/python --group test

```

### 启动第三方服务

以下命令使用 Docker Compose 启动“基础”服务（MinIO、Elasticsearch、Redis 和 MySQL）：

```bash

docker compose -f docker/docker-compose-base.yml up -d

```

### 更新第三方服务的 `host` 和 `port` 设置

1. 将以下行添加到 `/etc/hosts` 文件中，将 **docker/service_conf.yaml.template** 中指定的所有主机解析为 `127.0.0.1`：

```

127.0.0.1 es01 infinity mysql minio redis

```

2. 在 **docker/service_conf.yaml.template** 中，将 mysql 端口更新为 `5455`，将 es 端口更新为 `1200`，与 **docker/.env** 中的设置一致。

### 启动 RAGFlow 后端服务

1. 注释掉 **docker/entrypoint.sh** 文件中的 `nginx` 行。

```

# /usr/sbin/nginx

```

2. 激活 Python 虚拟环境：

```bash

source .venv/bin/activate

export PYTHONPATH=$(pwd)

```

3. **可选：** 如果您无法访问 HuggingFace，请设置 HF_ENDPOINT 环境变量以使用镜像站点：

```bash

export HF_ENDPOINT=https://hf-mirror.com

```

4. 检查 **conf/service_conf.yaml** 文件中的配置，确保所有主机和端口都已正确设置。

5. 运行 **entrypoint.sh** 脚本以启动后端服务：

```shell

JEMALLOC_PATH=$(pkg-config --variable=libdir jemalloc)/libjemalloc.so;

LD_PRELOAD=$JEMALLOC_PATH python rag/svr/task_executor.py 1;

```

```shell

python api/ragflow_server.py;

```

### 启动 RAGFlow 前端服务

1. 导航到 `web` 目录并安装前端依赖项：

```bash

cd web

npm install

```

2. 将 **vite.config.ts** 中的 `server.proxy.target` 更新为 `http://127.0.0.1:9380`：

```bash

vim vite.config.ts

```

3. 启动 RAGFlow 前端服务：

```bash

npm run dev

```

*将显示以下消息，其中包含前端服务的 IP 地址和端口号：*

![](https://github.com/user-attachments/assets/0daf462c-a24d-4496-a66f-92533534e187)

### 访问 RAGFlow 服务

在您的 Web 浏览器中在浏览器中输入 `http://127.0.0.1:<端口号>/`，确保端口号与上方截图中显示的端口号一致。

### 开发完成后停止 RAGFlow 服务

1. 停止 RAGFlow 前端服务：

```bash

pkill npm

```

2. 停止 RAGFlow 后端服务：

```bash

pkill -f "docker/entrypoint.sh"

```