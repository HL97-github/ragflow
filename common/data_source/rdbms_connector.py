"""
【这个文件是干什么的？】
实现关系型数据库数据源连接器，把 MySQL、PostgreSQL、Microsoft SQL Server 中的查询结果或整表记录转换成 RAGFlow 内部统一的 `Document` 文档对象。

【在项目中的角色】
它是 `common.data_source` 目录下负责“表格型结构化数据接入”的 Connector 之一，为数据库类数据源提供全量同步、基于时间列的增量同步，以及轻量 ID 快照同步能力。

【几个初学者需要知道的概念】
1. Connector：把外部系统的数据抓取下来，并转换成项目内部统一格式的组件。
2. `content_columns`：哪些列会被拼成文档正文，供后续切分、索引和检索使用。
3. `metadata_columns`：哪些列只作为附加元数据保存，不直接拼进正文。
4. `id_column`：稳定文档 ID 的来源；如果没配，就退化为对正文做哈希。
5. `timestamp_column`：增量同步游标列，表示“从哪个时间点之后继续同步”。
6. slim document：只保留文档 ID 等轻量信息，用来和库内已有数据做对账，识别已删除记录。

【谁调用它？】
通常由连接器配置/运行编排代码（例如 `connector_runner`、API 层的连接器服务与同步任务）实例化并调用。
"""

import copy
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Generator, Optional, Union

from common.data_source.config import DocumentSource, INDEX_BATCH_SIZE
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
)
from common.data_source.interfaces import (
    LoadConnector,
    PollConnector,
    SecondsSinceUnixEpoch,
    SlimConnectorWithPermSync,
)
from common.data_source.models import Document, SlimDocument


class DatabaseType(str, Enum):
    """支持的数据库类型。"""

    MYSQL = "mysql"
    POSTGRESQL = "postgresql"
    MSSQL = "mssql"


class RDBMSConnector(LoadConnector, PollConnector, SlimConnectorWithPermSync):
    """
    把 MySQL、PostgreSQL 或 Microsoft SQL Server 中的行记录导入为文档。

    整体流程如下：
    1. 连接到配置好的数据库。
    2. 如果提供了自定义 SQL，就执行该 SQL；否则遍历库中的所有表。
    3. 从选定的内容列中拼出文档正文。
    4. 把选定的元数据列复制到文档 metadata 中。
    5. 如果配置了 ID 列，就用它生成稳定文档 ID；否则对正文做哈希。
    6. 增量同步时，把时间戳列视为有序游标，用它界定同步窗口。
    7. 删除对账时，抓取当前所有行 ID 的轻量快照，让同步器清理已经过期的文档。
    """

    def __init__(
        self,
        db_type: str,
        host: str,
        port: int,
        database: str,
        query: str,
        content_columns: str,
        metadata_columns: Optional[str] = None,
        id_column: Optional[str] = None,
        timestamp_column: Optional[str] = None,
        batch_size: int = INDEX_BATCH_SIZE,
    ) -> None:
        """
        初始化 RDBMS 连接器。

        Args:
            db_type: 数据库类型（`mysql`、`postgresql` 或 `mssql`）
            host: 数据库主机
            port: 数据库端口
            database: 数据库名
            query: 要执行的 SQL 查询，例如 `SELECT * FROM products WHERE status = 'active'`
            content_columns: 逗号分隔的列名，这些列会被拼接成文档正文
            metadata_columns: 逗号分隔的列名，这些列会写入 metadata（可选）
            id_column: 用作唯一文档 ID 的列（可选；未提供时会自动生成哈希）
            timestamp_column: 用于增量同步的时间列（可选；应为 datetime/timestamp 类型）
            batch_size: 每批输出的文档数量
        """
        self.db_type = DatabaseType(db_type.lower())
        self.host = host.strip()
        self.port = port
        self.database = database.strip()
        self.query = self._sanitize_query(query)
        # `content_columns` 允许为空：为空时，查询返回的所有列都会参与正文拼接
        # （具体规则见 `_content_columns_for_row`）。
        self.content_columns = [c.strip() for c in (content_columns or "").split(",") if c.strip()]
        self.metadata_columns = [c.strip() for c in (metadata_columns or "").split(",") if c.strip()]
        self.id_column = id_column.strip() if id_column else None
        self.timestamp_column = timestamp_column.strip() if timestamp_column else None
        self.batch_size = batch_size

        self._connection = None
        self._credentials: Dict[str, Any] = {}
        self._sync_connector_id: str | None = None
        self._sync_config: Dict[str, Any] | None = None
        self._pending_sync_cursor_value: Any = None

    # 用户从 Markdown 的 ```sql 代码块中粘贴查询时，前面可能混入语言标签。
    _FENCE_LANGUAGES = {"sql", "tsql", "t-sql", "mssql", "mysql", "postgresql", "psql"}

    @classmethod
    def _sanitize_query(cls, raw: Optional[str]) -> str:
        """清洗用户输入的 SQL 查询。

        允许用户直接粘贴 Markdown 代码块中的查询，例如：
        1. 外层包着 ``` ... ``` 围栏；
        2. 第一行单独写了 `sql` 这样的语言标签。
        """
        query = (raw or "").strip()
        if not query:
            return ""
        # 去掉外层的 ``` ... ``` Markdown 围栏。
        if query.startswith("```"):
            query = query[3:]
            if query.endswith("```"):
                query = query[:-3]
            query = query.strip()
        # 去掉只包含代码块语言标签的首行。
        head, _, tail = query.partition("\n")
        if tail and head.strip().lower() in cls._FENCE_LANGUAGES:
            query = tail.strip()
        return query

    def _content_columns_for_row(self, row_dict: Dict[str, Any]) -> list[str]:
        """确定某一行应由哪些列组成文档正文。

        如果没有显式配置内容列，就使用查询返回的所有列，但会排除结构性字段
        （例如 ID 列和时间戳列）。
        """
        if self.content_columns:
            return self.content_columns
        excluded = {self.id_column, self.timestamp_column}
        return [col for col in row_dict.keys() if col not in excluded]

    def load_credentials(self, credentials: Dict[str, Any]) -> Dict[str, Any] | None:
        """加载数据库凭证。"""
        logging.debug(f"Loading credentials for {self.db_type} database: {self.database}")

        required_keys = ["username", "password"]
        for key in required_keys:
            if not credentials.get(key):
                raise ConnectorMissingCredentialError(f"RDBMS ({self.db_type}): missing {key}")

        self._credentials = credentials
        return None

    def _get_connection(self):
        """创建并返回数据库连接。"""
        if self._connection is not None:
            return self._connection

        username = self._credentials.get("username")
        password = self._credentials.get("password")

        if self.db_type == DatabaseType.MYSQL:
            try:
                import mysql.connector
            except ImportError:
                raise ConnectorValidationError("MySQL connector not installed. Please install mysql-connector-python.")
            try:
                self._connection = mysql.connector.connect(
                    host=self.host,
                    port=self.port,
                    database=self.database,
                    user=username,
                    password=password,
                    charset="utf8mb4",
                    use_unicode=True,
                )
            except Exception as e:
                raise ConnectorValidationError(f"Failed to connect to MySQL: {e}")
        elif self.db_type == DatabaseType.POSTGRESQL:
            try:
                import psycopg2
            except ImportError:
                raise ConnectorValidationError("PostgreSQL connector not installed. Please install psycopg2-binary.")
            try:
                self._connection = psycopg2.connect(
                    host=self.host,
                    port=self.port,
                    dbname=self.database,
                    user=username,
                    password=password,
                )
            except Exception as e:
                raise ConnectorValidationError(f"Failed to connect to PostgreSQL: {e}")
        elif self.db_type == DatabaseType.MSSQL:
            try:
                import pymssql
            except ImportError:
                raise ConnectorValidationError("pymssql not installed. Please install pymssql.")
            try:
                self._connection = pymssql.connect(
                    server=self.host,
                    port=self.port,
                    user=username,
                    password=password,
                    database=self.database,
                    charset="UTF-8",
                )
            except Exception as e:
                raise ConnectorValidationError(f"Failed to connect to SQL Server: {e}")

        return self._connection

    def _close_connection(self):
        """关闭数据库连接。"""
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                pass
            self._connection = None

    def _get_tables(self) -> list[str]:
        """获取数据库中所有表的名称。"""
        connection = self._get_connection()
        cursor = connection.cursor()

        try:
            if self.db_type == DatabaseType.MYSQL:
                cursor.execute("SHOW TABLES")
            elif self.db_type == DatabaseType.MSSQL:
                cursor.execute("SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE = 'BASE TABLE'")
            else:
                cursor.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE'")
            tables = [row[0] for row in cursor.fetchall()]
            return tables
        finally:
            cursor.close()

    def _get_base_queries(self) -> list[str]:
        """返回需要执行的基础 SQL 查询列表。

        如果配置了自定义查询，就只返回这一条。
        否则会为数据库中的每张表生成一条 `SELECT * FROM <table>`。
        """
        if self.query:
            return [self.query.rstrip(";")]
        return [f"SELECT * FROM {table}" for table in self._get_tables()]

    @staticmethod
    def _strip_trailing_order_by(query: str) -> str:
        """移除结尾处、位于最外层的 `ORDER BY` 子句。

        SQL Server 不允许在派生表中直接出现 `ORDER BY`
        （例如 `SELECT ... FROM (<query>) AS src`），而采集过程本身又不依赖原始行顺序。
        因此这里只移除最外层的 `ORDER BY`。如果 `ORDER BY` 位于括号内部
        （例如窗口函数 `OVER(...)` 中），则不会动它。
        """
        cleaned = query.rstrip().rstrip(";").rstrip()
        for match in reversed(list(re.finditer(r"\border\s+by\b", cleaned, re.IGNORECASE))):
            prefix = cleaned[: match.start()]
            if prefix.count("(") == prefix.count(")"):
                return prefix.rstrip()
        return cleaned

    def _wrap_query(self, base_query: str, select_clause: str = "*") -> str:
        """把 *base_query* 包成派生表，以便后续拼接 `WHERE` / `SELECT`。

        在包裹前会先移除最外层的 `ORDER BY`，因为 SQL Server 不接受
        带 `ORDER BY` 的派生表子查询。
        """
        inner = self._strip_trailing_order_by(base_query)
        return f"SELECT {select_clause} FROM ({inner}) AS ragflow_src"

    @staticmethod
    def serialize_cursor_value(value: Any) -> Any:
        """把游标值序列化成 JSON 可安全保存的形式。

        基础类型（`int`、`float`、`str`）原样返回；
        `datetime` 会被包装成带类型标记的字典，以便写入 JSON 后还能正确恢复：
        `{"__ragflow_rdbms_cursor_type__": "datetime", "value": "<isoformat>"}`。
        """
        if isinstance(value, datetime):
            return {
                "__ragflow_rdbms_cursor_type__": "datetime",
                "value": value.isoformat(),
            }
        return value

    @staticmethod
    def deserialize_cursor_value(value: Any) -> Any:
        """反序列化由 :meth:`serialize_cursor_value` 生成的游标值。

        如果识别到 `__ragflow_rdbms_cursor_type__` 这层包装，就恢复成 `datetime`；
        其余值保持不变。
        """
        if isinstance(value, dict) and value.get("__ragflow_rdbms_cursor_type__") == "datetime":
            return datetime.fromisoformat(value["value"])
        return value

    def _format_sql_value(self, value: Any) -> str:
        """把 Python 值格式化成适合直接嵌入 `WHERE` 子句的 SQL 字面量。

        会处理 `datetime`、`bool`、数值和字符串，并在必要时做数据库方言差异处理，
        例如 MySQL 的时间格式与 PostgreSQL/MSSQL 使用的 ISO-8601 形式不同，
        PostgreSQL 的布尔值也要渲染为 `TRUE` / `FALSE`。
        """
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            if self.db_type == DatabaseType.MYSQL:
                rendered = value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            else:
                rendered = value.astimezone(timezone.utc).isoformat()
            return f"'{rendered}'"
        if isinstance(value, bool):
            if self.db_type == DatabaseType.POSTGRESQL:
                return "TRUE" if value else "FALSE"
            return "1" if value else "0"
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return "'" + value.replace("'", "''") + "'"
        raise ConnectorValidationError(f"Unsupported timestamp cursor value type: {type(value).__name__}")

    def _build_time_filtered_query(
        self,
        base_query: str,
        start: Any = None,
        end: Any = None,
    ) -> str:
        """构造按时间列过滤记录的查询。

        当未配置时间列，或没有提供任何时间边界时，直接原样返回基础查询，
        不额外包派生表，这样像 `ORDER BY` 之类的尾部子句就仍然能在所有数据库后端上合法执行。
        否则会把基础查询包成派生表，并追加带有 `>= start` 和/或 `<= end`
        条件的 `WHERE` 子句。
        """
        if not self.timestamp_column or (start is None and end is None):
            # 没有增量过滤条件时，直接按用户原始查询执行，
            # 这样尾部 `ORDER BY` 等子句仍然合法。
            # 如果包成派生表（`SELECT * FROM (... ORDER BY ...) AS src`），
            # SQL Server 会直接拒绝。
            return base_query

        conditions = []
        if start is not None:
            conditions.append(f"ragflow_src.{self.timestamp_column} >= {self._format_sql_value(start)}")
        if end is not None:
            conditions.append(f"ragflow_src.{self.timestamp_column} <= {self._format_sql_value(end)}")

        query = self._wrap_query(base_query)
        if conditions:
            query = f"{query} WHERE {' AND '.join(conditions)}"
        return query

    def _build_max_timestamp_query(self, base_query: str) -> str:
        """构造返回时间列最大值的查询。"""
        return f"SELECT MAX(ragflow_src.{self.timestamp_column}) FROM ({base_query}) AS ragflow_src"

    def _build_slim_query(self, base_query: str) -> str:
        """构造轻量查询，只抓取识别文档所需的列。

        优先选择 ID 列；如果没有 ID 列，就退回到内容列；
        如果两者都没配，则查询整行，因为此时需要对整行内容做哈希来推导文档 ID。
        """
        columns = [self.id_column] if self.id_column else self.content_columns
        if not columns:
            # 既没有 ID 列，也没有显式内容列时，轻量快照需要对整行做哈希，
            # 因此必须把所有列都查出来。
            return self._wrap_query(base_query, "*")
        select_clause = ", ".join(f"ragflow_src.{column}" for column in columns)
        return self._wrap_query(base_query, select_clause)

    def _build_content(self, row_dict: Dict[str, Any]) -> str:
        """根据当前行解析出的内容列，拼出最终文档正文。"""
        content_parts = []
        for col in self._content_columns_for_row(row_dict):
            if col not in row_dict or row_dict[col] is None:
                continue
            value = row_dict[col]
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            content_parts.append(f"【{col}】:\n{value}")
        return "\n\n".join(content_parts)

    def _build_document_id_from_row(self, row_dict: Dict[str, Any]) -> str:
        """根据数据库行生成稳定的文档 ID。

        如果配置了 ID 列，就使用 `<db_type>:<database>:<id_column_value>`；
        否则退化为对文档正文做 MD5 哈希。
        """
        if self.id_column and self.id_column in row_dict and row_dict[self.id_column] is not None:
            return f"{self.db_type}:{self.database}:{row_dict[self.id_column]}"
        content = self._build_content(row_dict)
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{self.db_type}:{self.database}:{content_hash}"

    def _row_to_document(
        self,
        row: Union[tuple, list, Dict[str, Any]],
        column_names: list[str],
    ) -> Document:
        """把数据库行转换成 `Document`。"""
        # `pyodbc.Row`（SQL Server 常见返回类型）既不是 tuple 也不是 dict，
        # 还不支持按字符串键访问，因此这里统一先规范化成普通 dict。
        row_dict = row if isinstance(row, dict) else dict(zip(column_names, row))
        content = self._build_content(row_dict)
        metadata = {}
        for col in self.metadata_columns:
            if col not in row_dict or row_dict[col] is None:
                continue
            value = row_dict[col]
            if isinstance(value, datetime):
                value = value.isoformat()
            elif isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            else:
                value = str(value)
            metadata[col] = value

        doc_updated_at = datetime.now(timezone.utc)
        if self.timestamp_column and self.timestamp_column in row_dict and row_dict[self.timestamp_column] is not None:
            ts_value = row_dict[self.timestamp_column]
            if isinstance(ts_value, datetime):
                if ts_value.tzinfo is None:
                    doc_updated_at = ts_value.replace(tzinfo=timezone.utc)
                else:
                    doc_updated_at = ts_value.astimezone(timezone.utc)

        resolved_content_columns = self._content_columns_for_row(row_dict)
        first_content_col = resolved_content_columns[0] if resolved_content_columns else "record"
        semantic_id = str(row_dict.get(first_content_col, "database_record")).replace("\n", " ").replace("\r", " ").strip()[:100]
        blob = content.encode("utf-8")

        return Document(
            id=self._build_document_id_from_row(row_dict),
            blob=blob,
            source=DocumentSource(self.db_type.value),
            semantic_identifier=semantic_id,
            extension=".txt",
            doc_updated_at=doc_updated_at,
            size_bytes=len(blob),
            metadata=metadata if metadata else None,
        )

    def _yield_documents_from_query(
        self,
        query: str,
    ) -> Generator[list[Document], None, None]:
        """从单条查询结果中生成文档批次。"""
        connection = self._get_connection()
        cursor = connection.cursor()

        try:
            logging.info(f"Executing query: {query[:200]}...")
            cursor.execute(query)
            column_names = [desc[0] for desc in cursor.description]

            batch: list[Document] = []
            for row in cursor:
                try:
                    doc = self._row_to_document(row, column_names)
                    batch.append(doc)

                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
                except Exception as e:
                    logging.warning(f"Error converting row to document: {e}")
                    continue

            if batch:
                yield batch

        finally:
            try:
                cursor.fetchall()
            except Exception:
                pass
            cursor.close()

    def _yield_slim_documents_from_query(
        self,
        query: str,
    ) -> Generator[list[SlimDocument], None, None]:
        """从 *query* 产出一批批 :class:`SlimDocument`。

        这里只填充文档 ID，不拉正文内容。主要用于权限同步或删除对账，
        以识别并移除已经过期的文档。
        """
        connection = self._get_connection()
        cursor = connection.cursor()

        try:
            logging.debug(f"Executing slim query: {query[:200]}...")
            cursor.execute(query)
            column_names = [desc[0] for desc in cursor.description]

            batch: list[SlimDocument] = []
            for row in cursor:
                row_dict = row if isinstance(row, dict) else dict(zip(column_names, row))
                batch.append(SlimDocument(id=self._build_document_id_from_row(row_dict)))
                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []

            if batch:
                yield batch
        finally:
            try:
                cursor.fetchall()
            except Exception:
                pass
            cursor.close()

    def get_max_cursor_value(self) -> Any:
        """返回所有基础查询中时间列的最大值。

        如果没有配置时间列，或查询结果为空，则返回 `None`。
        该值用于在真正拉文档前，先记录本轮同步窗口的上界。
        """
        if not self.timestamp_column:
            return None

        max_cursor_value = None
        connection = self._get_connection()
        cursor = connection.cursor()

        try:
            for base_query in self._get_base_queries():
                query = self._build_max_timestamp_query(base_query)
                logging.debug(f"Executing max timestamp query: {query[:200]}...")
                cursor.execute(query)
                row = cursor.fetchone()
                if row is None or row[0] is None:
                    continue
                if max_cursor_value is None or row[0] > max_cursor_value:
                    max_cursor_value = row[0]
        finally:
            cursor.close()

        return max_cursor_value

    def _yield_documents(
        self,
        start: Any = None,
        end: Any = None,
    ) -> Generator[list[Document], None, None]:
        """根据数据库查询结果生成文档批次。"""
        base_queries = self._get_base_queries()
        if not self.query:
            logging.info(f"No query specified. Loading all {len(base_queries)} tables.")

        try:
            for base_query in base_queries:
                query = self._build_time_filtered_query(base_query, start, end)
                yield from self._yield_documents_from_query(query)
        finally:
            self._close_connection()

    def load_from_state(self) -> Generator[list[Document], None, None]:
        """从数据库加载全部文档（全量同步）。"""
        logging.debug(f"Loading all records from {self.db_type} database: {self.database}")
        return self._yield_documents()

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """产出当前全部文档的轻量快照，用于识别并清理过期文档。"""
        del callback

        base_queries = self._get_base_queries()
        if not self.query:
            logging.info(f"No query specified. Retrieving slim documents from all {len(base_queries)} tables.")

        try:
            for base_query in base_queries:
                yield from self._yield_slim_documents_from_query(self._build_slim_query(base_query))
        finally:
            self._close_connection()

    def prepare_sync_state(self, connector_id: str, config: Dict[str, Any]) -> None:
        """在抓取文档前，先快照当前最大游标值。

        必须在 :meth:`load_from_cursor_range` 之前调用，这样才能以“近似原子”的方式
        记录本轮同步窗口上界，并在成功后通过 :meth:`persist_sync_state` 持久化。
        """
        self._sync_connector_id = connector_id
        self._sync_config = copy.deepcopy(config)
        if not self.timestamp_column:
            self._pending_sync_cursor_value = None
            return
        self._pending_sync_cursor_value = self.get_max_cursor_value()

    def get_saved_sync_cursor_value(self) -> Any:
        """返回上一次同步结束时持久化保存的游标值。"""
        if self._sync_config is None:
            return None
        return self.deserialize_cursor_value(self._sync_config.get("sync_cursor_value"))

    def persist_sync_state(self) -> None:
        """把待提交的游标值写回数据库中的连接器配置。

        如果没有配置时间列，或者之前没有调用 :meth:`prepare_sync_state`，
        则这里什么也不做。
        """
        if not self.timestamp_column or self._sync_connector_id is None or self._sync_config is None:
            return

        from api.db.services.connector_service import ConnectorService

        updated_conf = copy.deepcopy(self._sync_config)
        updated_conf["sync_cursor_value"] = self.serialize_cursor_value(self._pending_sync_cursor_value)
        ConnectorService.update_by_id(self._sync_connector_id, {"config": updated_conf})
        self._sync_config = updated_conf

    def load_from_cursor_range(
        self,
        start_value: Any = None,
        end_value: Any = None,
        start_id: Any = None,
    ) -> Generator[list[Document], None, None]:
        """产出时间列落在 ``[start_value, end_value]`` 范围内的文档。

        如果 *end_value* 为 `None`，或者区间为空（`end_value < start_value`），
        则返回空迭代器。
        """
        if end_value is None:
            self._close_connection()
            return iter(())
        if start_value is not None and end_value < start_value:
            self._close_connection()
            return iter(())
        return self._yield_documents(start_value, end_value)

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Generator[list[Document], None, None]:
        """轮询自上次同步以来新增或更新的文档（增量同步）。"""
        if not self.timestamp_column:
            logging.warning("No timestamp column configured for incremental sync. Falling back to full sync.")
            return self.load_from_state()
        return self._yield_documents(start, end)

    def validate_connector_settings(self) -> None:
        """通过测试连接来校验连接器配置。"""
        if not self._credentials:
            raise ConnectorMissingCredentialError("RDBMS credentials not loaded.")

        if not self.host:
            raise ConnectorValidationError("Database host is required.")

        if not self.database:
            raise ConnectorValidationError("Database name is required.")

        # `content_columns` 故意设计为可选：为空时表示
        # “使用查询返回的全部列”（见 `_content_columns_for_row`）。

        try:
            connection = self._get_connection()
            cursor = connection.cursor()

            test_query = "SELECT 1"
            cursor.execute(test_query)
            cursor.fetchone()
            cursor.close()

            logging.info(f"Successfully connected to {self.db_type} database: {self.database}")

        except ConnectorValidationError:
            self._close_connection()
            raise
        except Exception as e:
            self._close_connection()
            raise ConnectorValidationError(f"Failed to connect to {self.db_type} database: {str(e)}")
        finally:
            self._close_connection()


if __name__ == "__main__":
    import os

    credentials_dict = {
        "username": os.environ.get("DB_USERNAME", "root"),
        "password": os.environ.get("DB_PASSWORD", ""),
    }

    connector = RDBMSConnector(
        db_type="mysql",
        host=os.environ.get("DB_HOST", "localhost"),
        port=int(os.environ.get("DB_PORT", "3306")),
        database=os.environ.get("DB_NAME", "test"),
        query="SELECT * FROM products LIMIT 10",
        content_columns="name,description",
        metadata_columns="id,category,price",
        id_column="id",
        timestamp_column="updated_at",
    )

    try:
        connector.load_credentials(credentials_dict)
        connector.validate_connector_settings()

        for batch in connector.load_from_state():
            print(f"Batch of {len(batch)} documents:")
            for doc in batch:
                print(f"  - {doc.id}: {doc.semantic_identifier}")
            break

    except Exception as e:
        print(f"Error: {e}")
