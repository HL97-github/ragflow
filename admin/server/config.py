"""
================================================================================
管理端服务配置建模
================================================================================

【这个文件是干什么的？】
  把底层配置文件中的各类服务配置读出来，并转换成管理端展示与查询所需的统一数据模型。
【在项目中的角色】
  - 为管理端“服务列表/配置列表”提供标准化配置对象
  - 负责把原始配置解析成 MySQL、ES、Redis、MinIO 等具体配置类
  - 供 `services.py` 查询服务详情和汇总服务状态
【几个初学者需要知道的概念】
  - Pydantic `BaseModel`：用于定义结构化配置对象
  - `Enum`：限制服务类型的可选值，便于统一分类
  - `to_dict()`：把对象转成接口层更容易返回的字典
【谁调用它？】
  - `admin_server.py` 在启动时调用 `load_configurations`
  - `services.py` 通过 `SERVICE_CONFIGS` 读取解析后的配置
================================================================================
"""
#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  采用 Apache License 2.0 许可证（下称“许可证”）；
#  除非遵守该许可证，否则你不能使用此文件。
#  你可以在以下地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，本软件按“原样”分发，
#  不附带任何明示或暗示担保或条件。
#  许可证中关于权限和限制的具体语言同样适用于此文件。
#


import logging
import threading
from enum import Enum

from pydantic import BaseModel
from typing import Any
from common.config_utils import read_config
from urllib.parse import urlparse


class BaseConfig(BaseModel):
    """所有服务配置对象的基础结构。"""
    id: int
    name: str
    host: str
    port: int
    service_type: str
    detail_func_name: str

    def to_dict(self) -> dict[str, Any]:
        """
        将基础配置字段转换成字典。

        返回：
            包含服务编号、名称、主机、端口、服务类型的字典。
        """
        return {"id": self.id, "name": self.name, "host": self.host, "port": self.port, "service_type": self.service_type}


class ServiceConfigs:
    """线程安全地保存当前管理端已加载的服务配置集合。"""
    configs = list[BaseConfig]

    def __init__(self):
        """
        初始化配置容器与互斥锁。

        返回：
            无。
        """
        self.configs = []
        self.lock = threading.Lock()


SERVICE_CONFIGS = ServiceConfigs


class ServiceType(Enum):
    """管理端支持识别的服务类型枚举。"""
    METADATA = "metadata"
    RETRIEVAL = "retrieval"
    MESSAGE_QUEUE = "message_queue"
    RAGFLOW_SERVER = "ragflow_server"
    TASK_EXECUTOR = "task_executor"
    FILE_STORE = "file_store"


class MetaConfig(BaseConfig):
    """元数据服务配置基类，例如 MySQL、PostgreSQL。"""
    meta_type: str

    def to_dict(self) -> dict[str, Any]:
        """
        在基础配置上追加元数据服务类型信息。

        返回：
            带 `extra.meta_type` 字段的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["meta_type"] = self.meta_type
        result["extra"] = extra_dict
        return result


class MySQLConfig(MetaConfig):
    """MySQL 元数据服务配置。"""
    username: str
    password: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出包含用户名和密码的 MySQL 配置字典。

        返回：
            带 `extra.username` 与 `extra.password` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["username"] = self.username
        extra_dict["password"] = self.password
        result["extra"] = extra_dict
        return result


class PostgresConfig(MetaConfig):
    """PostgreSQL 元数据服务配置。"""
    def to_dict(self) -> dict[str, Any]:
        """
        输出 PostgreSQL 配置字典。

        返回：
            带 `extra.meta_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        return result


class RetrievalConfig(BaseConfig):
    """检索引擎配置基类，例如 Elasticsearch、Infinity。"""
    retrieval_type: str

    def to_dict(self) -> dict[str, Any]:
        """
        在基础配置上追加检索引擎类型。

        返回：
            带 `extra.retrieval_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["retrieval_type"] = self.retrieval_type
        result["extra"] = extra_dict
        return result


class InfinityConfig(RetrievalConfig):
    """Infinity 检索服务配置。"""
    db_name: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出带数据库名的 Infinity 配置字典。

        返回：
            带 `extra.db_name` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["db_name"] = self.db_name
        result["extra"] = extra_dict
        return result


class ElasticsearchConfig(RetrievalConfig):
    """Elasticsearch 检索服务配置。"""
    username: str
    password: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出带账号密码的 Elasticsearch 配置字典。

        返回：
            带 `extra.username` 与 `extra.password` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["username"] = self.username
        extra_dict["password"] = self.password
        result["extra"] = extra_dict
        return result


class MessageQueueConfig(BaseConfig):
    """消息队列配置基类。"""
    mq_type: str

    def to_dict(self) -> dict[str, Any]:
        """
        在基础配置上追加消息队列类型。

        返回：
            带 `extra.mq_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["mq_type"] = self.mq_type
        result["extra"] = extra_dict
        return result


class RedisConfig(MessageQueueConfig):
    """Redis 消息队列配置。"""
    database: int
    password: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出 Redis 的数据库编号与密码信息。

        返回：
            带 `extra.database` 与 `extra.password` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["database"] = self.database
        extra_dict["password"] = self.password
        result["extra"] = extra_dict
        return result


class RabbitMQConfig(MessageQueueConfig):
    """RabbitMQ 消息队列配置。"""
    def to_dict(self) -> dict[str, Any]:
        """
        输出 RabbitMQ 配置字典。

        返回：
            带 `extra.mq_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        return result


class RAGFlowServerConfig(BaseConfig):
    """RAGFlow 主服务配置。"""
    def to_dict(self) -> dict[str, Any]:
        """
        输出 RAGFlow 服务配置字典。

        返回：
            带空 `extra` 结构的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        return result


class TaskExecutorConfig(BaseConfig):
    """任务执行器服务配置。"""
    message_queue_type: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出任务执行器关联的消息队列类型。

        返回：
            带 `extra.message_queue_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        result["extra"]["message_queue_type"] = self.message_queue_type
        return result


class FileStoreConfig(BaseConfig):
    """文件存储服务配置基类。"""
    store_type: str

    def to_dict(self) -> dict[str, Any]:
        """
        在基础配置上追加存储类型。

        返回：
            带 `extra.store_type` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["store_type"] = self.store_type
        result["extra"] = extra_dict
        return result


class MinioConfig(FileStoreConfig):
    """MinIO 文件存储配置。"""
    user: str
    password: str

    def to_dict(self) -> dict[str, Any]:
        """
        输出带访问账号与密码的 MinIO 配置字典。

        返回：
            带 `extra.user` 与 `extra.password` 的配置字典。
        """
        result = super().to_dict()
        if "extra" not in result:
            result["extra"] = dict()
        extra_dict = result["extra"].copy()
        extra_dict["user"] = self.user
        extra_dict["password"] = self.password
        result["extra"] = extra_dict
        return result


def load_configurations(config_path: str) -> list[BaseConfig]:
    """
    从配置文件中加载管理端可展示的服务配置。

    关键参数：
        config_path: 原始配置文件路径。
    返回：
        解析后的配置对象列表；每一项都是 `BaseConfig` 的某个子类实例。
    """
    raw_configs = read_config(config_path)
    configurations = []
    ragflow_count = 0
    id_count = 0
    for k, v in raw_configs.items():
        match k:
            case "ragflow":
                name: str = f"ragflow_{ragflow_count}"
                host: str = v["host"]
                http_port: int = v["http_port"]
                config = RAGFlowServerConfig(id=id_count, name=name, host=host, port=http_port, service_type="ragflow_server", detail_func_name="check_ragflow_server_alive")
                configurations.append(config)
                id_count += 1
            case "es":
                name: str = "elasticsearch"
                url = v["hosts"]
                parsed = urlparse(url)
                host: str = parsed.hostname
                port: int = parsed.port
                username: str = v.get("username")
                password: str = v.get("password")
                config = ElasticsearchConfig(
                    id=id_count,
                    name=name,
                    host=host,
                    port=port,
                    service_type="retrieval",
                    retrieval_type="elasticsearch",
                    username=username,
                    password=password,
                    detail_func_name="get_es_cluster_stats",
                )
                configurations.append(config)
                id_count += 1

            case "infinity":
                name: str = "infinity"
                url = v["uri"]
                parts = url.split(":", 1)
                host = parts[0]
                port = int(parts[1])
                database: str = v.get("db_name", "default_db")
                config = InfinityConfig(id=id_count, name=name, host=host, port=port, service_type="retrieval", retrieval_type="infinity", db_name=database, detail_func_name="get_infinity_status")
                configurations.append(config)
                id_count += 1
            case "minio_0":
                name: str = "minio_0"
                url = v["host"]
                parts = url.split(":", 1)
                host = parts[0]
                port = int(parts[1])
                user = v.get("user")
                password = v.get("password")
                config = MinioConfig(id=id_count, name=name, host=host, port=port, user=user, password=password, service_type="file_store", store_type="minio", detail_func_name="check_minio_alive")
                configurations.append(config)
                id_count += 1
            case "minio":
                name: str = "minio"
                url = v["host"]
                parts = url.split(":", 1)
                host = parts[0]
                port = int(parts[1])
                user = v.get("user")
                password = v.get("password")
                config = MinioConfig(id=id_count, name=name, host=host, port=port, user=user, password=password, service_type="file_store", store_type="minio", detail_func_name="check_minio_alive")
                configurations.append(config)
                id_count += 1
            case "redis":
                name: str = "redis"
                url = v["host"]
                parts = url.split(":", 1)
                host = parts[0]
                port = int(parts[1])
                password = v.get("password")
                db: int = v.get("db")
                config = RedisConfig(id=id_count, name=name, host=host, port=port, password=password, database=db, service_type="message_queue", mq_type="redis", detail_func_name="get_redis_info")
                configurations.append(config)
                id_count += 1
            case "mysql":
                name: str = "mysql"
                host: str = v.get("host")
                port: int = v.get("port")
                username = v.get("user")
                password = v.get("password")
                config = MySQLConfig(
                    id=id_count, name=name, host=host, port=port, username=username, password=password, service_type="meta_data", meta_type="mysql", detail_func_name="get_mysql_status"
                )
                configurations.append(config)
                id_count += 1
            case "admin":
                pass
            case "task_executor":
                name: str = "task_executor"
                host: str = v.get("host", "")
                port: int = v.get("port", 0)
                message_queue_type: str = v.get("message_queue_type")
                config = TaskExecutorConfig(
                    id=id_count, name=name, host=host, port=port, message_queue_type=message_queue_type, service_type="task_executor", detail_func_name="check_task_executor_alive"
                )
                configurations.append(config)
                id_count += 1
            case "rabbitmq":
                name: str = "rabbitmq"
                host: str = v.get("host")
                port: int = v.get("port")
                config = RabbitMQConfig(id=id_count, name=name, host=host, port=port, service_type="message_queue", mq_type="rabbitmq", detail_func_name="check_rabbitmq_alive")
                configurations.append(config)
                id_count += 1
            case _:
                logging.warning(f"Unknown configuration key: {k}")
                continue

    return configurations
