"""
================================================================================
RAGFlow Elasticsearch 到 OceanBase 迁移工具包。
================================================================================

【这个文件是干什么的？】
  RAGFlow Elasticsearch 到 OceanBase 迁移工具包。
  该模块负责暴露命令行工具需要使用的核心客户端、迁移器、模式转换器、校验器与进度管理器。
  这里聚合了面向外部调用的主要入口，便于脚本、测试或命令行在同一位置导入迁移相关能力。
  文件仅组织公共导出与兼容别名，不包含实际迁移逻辑实现。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

__version__ = "0.1.0"

from .migrator import ESToOceanBaseMigrator
from .es_client import ESClient
from .ob_client import OBClient
from .schema import RAGFlowSchemaConverter, RAGFlowDataConverter, RAGFLOW_COLUMNS
from .verify import MigrationVerifier, VerificationResult
from .progress import ProgressManager, MigrationProgress

# 向后兼容别名
SchemaConverter = RAGFlowSchemaConverter
DataConverter = RAGFlowDataConverter

__all__ = [
    # 核心类
    "ESToOceanBaseMigrator",
    "ESClient",
    "OBClient",
    # 模式相关
    "RAGFlowSchemaConverter",
    "RAGFlowDataConverter",
    "RAGFLOW_COLUMNS",
    # 校验相关
    "MigrationVerifier",
    "VerificationResult",
    # 进度相关
    "ProgressManager",
    "MigrationProgress",
    # 别名
    "SchemaConverter",
    "DataConverter",
]
