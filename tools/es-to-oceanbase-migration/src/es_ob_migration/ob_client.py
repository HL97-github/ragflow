"""
================================================================================
面向 RAGFlow 迁移场景的 OceanBase 客户端封装。
================================================================================

【这个文件是干什么的？】
  面向 RAGFlow 迁移场景的 OceanBase 客户端封装。
  该模块负责把 RAGFlow 约定的固定表结构、索引策略和批量写入能力映射到 OceanBase 的访问接口上。
  文件中的客户端主要服务于把 Elasticsearch 中的数据与 Schema 落到 OceanBase 的迁移 CLI，而不是通用数据库抽象层。
  这里重点处理建表、补充向量列、创建索引、写入样本数据和执行基础校验查询。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import logging
from typing import Any

from pyobvector import ObVecClient, FtsIndexParam, FtsParser, VECTOR, ARRAY
from sqlalchemy import Column, String, Integer, Float, JSON, Double
from sqlalchemy.dialects.mysql import LONGTEXT, TEXT as MYSQL_TEXT

from .schema import RAGFLOW_COLUMNS, FTS_COLUMNS_TKS

logger = logging.getLogger(__name__)


# 索引命名模板（来自 RAGFlow 的 `ob_conn.py`）。
INDEX_NAME_TEMPLATE = "ix_%s_%s"
FULLTEXT_INDEX_NAME_TEMPLATE = "fts_idx_%s"
VECTOR_INDEX_NAME_TEMPLATE = "%s_idx"

# 需要建立普通索引的列。
INDEX_COLUMNS = [
    "kb_id",
    "doc_id",
    "available_int",
    "knowledge_graph_kwd",
    "entity_type_kwd",
    "removed_kwd",
]


class OBClient:
    """封装 RAGFlow 迁移所需的 OceanBase 操作。"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 2881,
        user: str = "root",
        password: str = "",
        database: str = "test",
        pool_size: int = 10,
    ):
        """
        初始化 OceanBase 客户端。

        Args:
            host: OceanBase 主机地址。
            port: OceanBase 端口。
            user: 数据库用户名，OceanBase 通常使用 `user@tenant` 格式。
            password: 数据库密码。
            database: 数据库名称。
            pool_size: 连接池大小。
        """
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database

        # 初始化 `pyobvector` 客户端。
        self.uri = f"{host}:{port}"
        self.client = ObVecClient(
            uri=self.uri,
            user=user,
            password=password,
            db_name=database,
            pool_pre_ping=True,
            pool_recycle=3600,
            pool_size=pool_size,
        )
        logger.info(f"Connected to OceanBase at {self.uri}, database: {database}")

    def health_check(self) -> bool:
        """检查数据库连接是否可用。"""
        try:
            result = self.client.perform_raw_text_sql("SELECT 1 FROM DUAL")
            result.fetchone()
            return True
        except Exception as e:
            logger.error(f"OceanBase health check failed: {e}")
            return False

    def get_version(self) -> str | None:
        """获取 OceanBase 版本号。"""
        try:
            result = self.client.perform_raw_text_sql("SELECT OB_VERSION() FROM DUAL")
            row = result.fetchone()
            return row[0] if row else None
        except Exception as e:
            logger.warning(f"Failed to get OceanBase version: {e}")
            return None

    def table_exists(self, table_name: str) -> bool:
        """检查表是否存在。"""
        try:
            return self.client.check_table_exists(table_name)
        except Exception:
            return False

    def create_ragflow_table(
        self,
        table_name: str,
        vector_size: int = 768,
        create_indexes: bool = True,
        create_fts_indexes: bool = True,
    ):
        """
        在 OceanBase 中创建兼容 RAGFlow 的表。

        Args:
            table_name: 表名，通常与 ES 索引名一致。
            vector_size: 向量维度，例如 768、1024、1536。
            create_indexes: 是否创建普通索引。
            create_fts_indexes: 是否创建全文索引。
        """
        # 构造基础列定义。
        columns = self._build_ragflow_columns()

        # 添加向量列。
        vector_column_name = f"q_{vector_size}_vec"
        columns.append(Column(vector_column_name, VECTOR(vector_size), nullable=True, comment=f"vector embedding ({vector_size} dimensions)"))

        # 表选项沿用 RAGFlow 约定。
        table_options = {
            "mysql_charset": "utf8mb4",
            "mysql_collate": "utf8mb4_unicode_ci",
            "mysql_organization": "heap",
        }

        # 创建表。
        self.client.create_table(
            table_name=table_name,
            columns=columns,
            **table_options,
        )
        logger.info(f"Created table: {table_name}")

        # 创建普通索引。
        if create_indexes:
            self._create_regular_indexes(table_name)

        # 创建全文索引。
        if create_fts_indexes:
            self._create_fulltext_indexes(table_name)

        # 创建向量索引。
        self._create_vector_index(table_name, vector_column_name)

        # 刷新元数据缓存。
        self.client.refresh_metadata([table_name])

    def _build_ragflow_columns(self) -> list[Column]:
        """根据 RAGFlow Schema 构造 SQLAlchemy `Column` 列表。"""
        columns = []

        for col_name, col_def in RAGFLOW_COLUMNS.items():
            ob_type = col_def["ob_type"]
            nullable = col_def.get("nullable", True)
            default = col_def.get("default")
            is_primary = col_def.get("is_primary", False)
            is_array = col_def.get("is_array", False)

            # 解析类型字符串并构造对应列对象。
            col = self._create_column(col_name, ob_type, nullable, default, is_primary, is_array)
            columns.append(col)

        return columns

    def _create_column(
        self,
        name: str,
        ob_type: str,
        nullable: bool,
        default: Any,
        is_primary: bool,
        is_array: bool,
    ) -> Column:
        """根据类型描述创建 SQLAlchemy `Column` 对象。"""

        # 处理数组类型。
        if is_array or ob_type.startswith("ARRAY"):
            # 提取数组内部元素类型。
            if "String" in ob_type:
                inner_type = String(256)
            elif "Integer" in ob_type:
                inner_type = Integer
            else:
                inner_type = String(256)

            # 处理嵌套数组，例如 `ARRAY(ARRAY(Integer))`。
            if ob_type.count("ARRAY") > 1:
                return Column(name, ARRAY(ARRAY(inner_type)), nullable=nullable)
            else:
                return Column(name, ARRAY(inner_type), nullable=nullable)

        # 处理带长度的字符串类型。
        if ob_type.startswith("String"):
            # 提取长度，例如 `String(256)` -> `256`。
            import re

            match = re.search(r"\((\d+)\)", ob_type)
            length = int(match.group(1)) if match else 256
            return Column(name, String(length), primary_key=is_primary, nullable=nullable, server_default=f"'{default}'" if default else None)

        # 映射其他基础类型。
        type_map = {
            "Integer": Integer,
            "Double": Double,
            "Float": Float,
            "JSON": JSON,
            "LONGTEXT": LONGTEXT,
            "TEXT": MYSQL_TEXT,
        }

        for type_name, type_class in type_map.items():
            if type_name in ob_type:
                return Column(name, type_class, primary_key=is_primary, nullable=nullable, server_default=str(default) if default is not None else None)

        # 未识别类型时默认退回字符串列。
        return Column(name, String(256), nullable=nullable)

    def _create_regular_indexes(self, table_name: str):
        """为指定列创建普通索引。"""
        for col_name in INDEX_COLUMNS:
            index_name = INDEX_NAME_TEMPLATE % (table_name, col_name)
            try:
                self.client.create_index(
                    table_name=table_name,
                    is_vec_index=False,
                    index_name=index_name,
                    column_names=[col_name],
                )
                logger.debug(f"Created index: {index_name}")
            except Exception as e:
                if "Duplicate" in str(e):
                    logger.debug(f"Index {index_name} already exists")
                else:
                    logger.warning(f"Failed to create index {index_name}: {e}")

    def _create_fulltext_indexes(self, table_name: str):
        """为全文检索字段创建全文索引。"""
        for fts_column in FTS_COLUMNS_TKS:
            col_name = fts_column.split("^")[0]  # 去掉权重后缀。
            index_name = FULLTEXT_INDEX_NAME_TEMPLATE % col_name
            try:
                self.client.create_fts_idx_with_fts_index_param(
                    table_name=table_name,
                    fts_idx_param=FtsIndexParam(
                        index_name=index_name,
                        field_names=[col_name],
                        parser_type=FtsParser.IK,
                    ),
                )
                logger.debug(f"Created fulltext index: {index_name}")
            except Exception as e:
                if "Duplicate" in str(e):
                    logger.debug(f"Fulltext index {index_name} already exists")
                else:
                    logger.warning(f"Failed to create fulltext index {index_name}: {e}")

    def _create_vector_index(self, table_name: str, vector_column_name: str):
        """为向量嵌入列创建向量索引。"""
        index_name = VECTOR_INDEX_NAME_TEMPLATE % vector_column_name
        try:
            self.client.create_index(
                table_name=table_name,
                is_vec_index=True,
                index_name=index_name,
                column_names=[vector_column_name],
                vidx_params="distance=cosine, type=hnsw, lib=vsag",
            )
            logger.info(f"Created vector index: {index_name}")
        except Exception as e:
            if "Duplicate" in str(e):
                logger.debug(f"Vector index {index_name} already exists")
            else:
                logger.warning(f"Failed to create vector index {index_name}: {e}")

    def add_vector_column(self, table_name: str, vector_size: int):
        """为现有表补充向量列。"""
        vector_column_name = f"q_{vector_size}_vec"

        # 先检查列是否已经存在。
        if self._column_exists(table_name, vector_column_name):
            logger.info(f"Vector column {vector_column_name} already exists")
            return

        try:
            self.client.add_columns(
                table_name=table_name,
                columns=[Column(vector_column_name, VECTOR(vector_size), nullable=True)],
            )
            logger.info(f"Added vector column: {vector_column_name}")

            # 同步为新列创建向量索引。
            self._create_vector_index(table_name, vector_column_name)
        except Exception as e:
            logger.error(f"Failed to add vector column: {e}")
            raise

    def _column_exists(self, table_name: str, column_name: str) -> bool:
        """检查表中是否存在指定列。"""
        try:
            result = self.client.perform_raw_text_sql(
                f"SELECT COUNT(*) FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_SCHEMA = '{self.database}' AND TABLE_NAME = '{table_name}' AND COLUMN_NAME = '{column_name}'"
            )
            count = result.fetchone()[0]
            return count > 0
        except Exception:
            return False

    def _index_exists(self, table_name: str, index_name: str) -> bool:
        """检查索引是否存在。"""
        try:
            result = self.client.perform_raw_text_sql(
                f"SELECT COUNT(*) FROM INFORMATION_SCHEMA.STATISTICS WHERE TABLE_SCHEMA = '{self.database}' AND TABLE_NAME = '{table_name}' AND INDEX_NAME = '{index_name}'"
            )
            count = result.fetchone()[0]
            return count > 0
        except Exception:
            return False

    def insert_batch(
        self,
        table_name: str,
        documents: list[dict[str, Any]],
    ) -> int:
        """
        使用 upsert 写入一批文档。

        Args:
            table_name: 目标表名。
            documents: 待写入文档列表。

        Returns:
            成功写入的文档数量。
        """
        if not documents:
            return 0

        try:
            self.client.upsert(table_name=table_name, data=documents)
            return len(documents)
        except Exception as e:
            logger.error(f"Batch insert failed: {e}")
            raise

    def count_rows(self, table_name: str, kb_id: str | None = None) -> int:
        """
        统计表中的行数。

        Args:
            table_name: 表名。
            kb_id: 可选的知识库 ID 过滤条件。
        """
        try:
            sql = f"SELECT COUNT(*) FROM `{table_name}`"
            if kb_id:
                sql += f" WHERE kb_id = '{kb_id}'"
            result = self.client.perform_raw_text_sql(sql)
            return result.fetchone()[0]
        except Exception:
            return 0

    def get_sample_rows(
        self,
        table_name: str,
        limit: int = 10,
        kb_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """读取表中的示例行。"""
        try:
            sql = f"SELECT * FROM `{table_name}`"
            if kb_id:
                sql += f" WHERE kb_id = '{kb_id}'"
            sql += f" LIMIT {limit}"

            result = self.client.perform_raw_text_sql(sql)
            columns = result.keys()
            rows = []
            for row in result:
                rows.append(dict(zip(columns, row)))
            return rows
        except Exception as e:
            logger.error(f"Failed to get sample rows: {e}")
            return []

    def get_row_by_id(self, table_name: str, doc_id: str) -> dict[str, Any] | None:
        """按主键 ID 获取单行记录。"""
        try:
            result = self.client.get(table_name=table_name, ids=[doc_id])
            row = result.fetchone()
            if row:
                columns = result.keys()
                return dict(zip(columns, row))
            return None
        except Exception as e:
            logger.error(f"Failed to get row: {e}")
            return None

    def drop_table(self, table_name: str):
        """在表存在时将其删除。"""
        try:
            self.client.drop_table_if_exist(table_name)
            logger.info(f"Dropped table: {table_name}")
        except Exception as e:
            logger.warning(f"Failed to drop table: {e}")

    def execute_sql(self, sql: str) -> Any:
        """执行原始 SQL。"""
        return self.client.perform_raw_text_sql(sql)

    def close(self):
        """关闭 OceanBase 客户端连接。"""
        self.client.engine.dispose()
        logger.info("OceanBase connection closed")
