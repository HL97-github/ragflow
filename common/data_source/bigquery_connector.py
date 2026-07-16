"""
【这个文件是干什么的？】
实现 Google BigQuery 数据源连接器，把 BigQuery 表或自定义查询返回的行记录转换成 RAGFlow 的 `Document` 文档对象。

【在项目中的角色】
它是 `common.data_source` 中面向云数仓/查询服务的一种 Connector。它延续了 `RDBMSConnector` 的文档建模方式，但额外处理了 BigQuery 特有的查询作业、计费保护、参数化游标和服务账号鉴权。

【几个初学者需要知道的概念】
1. BigQuery 不是传统长连接数据库，而是“提交查询作业，再异步取结果”的服务。
2. `query` 模式和 `dataset_id + table_id` 模式二选一；前者更灵活，后者更适合整表读取。
3. `maximum_bytes_billed` 是成本保护阈值，避免一次查询扫太多数据。
4. `timestamp_column` 和 `id_column` 一起使用时，可以让增量同步在“同一时间戳有多行”时也尽量稳定推进。
5. BigQuery 某些值（如 `date`、`time`、`Decimal`）不能直接安全写进 JSON，因此这里做了专门的游标序列化。

【谁调用它？】
通常由连接器运行编排层、连接器配置校验流程，以及同步任务在运行 BigQuery 数据源时实例化和调用。
"""

import base64
import copy
import hashlib
import json
import logging
from datetime import date, datetime, time, timezone
from decimal import Decimal
from typing import Any, Dict, Generator, List, Optional, Tuple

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

try:
    from google.cloud import bigquery
    from google.oauth2 import service_account
except ImportError:  # pragma: no cover - 运行时按条件导入
    bigquery = None
    service_account = None


# 连接器配置会持久化为 JSON，这个标记键用于安全往返保存
# 原生 JSON 不支持的游标类型。
_CURSOR_TYPE_KEY = "__ragflow_bq_cursor_type__"

# 默认成本保护阈值：1 GiB。用户可以显式调高。
DEFAULT_MAXIMUM_BYTES_BILLED = 1024 * 1024 * 1024

# 把 BigQuery 字段类型映射为游标参数对应的 ScalarQueryParameter 类型。
_CURSOR_PARAM_TYPE_MAP = {
    "TIMESTAMP": "TIMESTAMP",
    "DATETIME": "DATETIME",
    "DATE": "DATE",
    "TIME": "TIME",
    "INTEGER": "INT64",
    "INT64": "INT64",
    "NUMERIC": "NUMERIC",
    "BIGNUMERIC": "BIGNUMERIC",
    "FLOAT": "FLOAT64",
    "FLOAT64": "FLOAT64",
}


class BigQueryConnector(LoadConnector, PollConnector, SlimConnectorWithPermSync):
    """把 BigQuery 表或自定义查询结果导入为文档。

    整体流程与 `RDBMSConnector` 基本一致：
    1. 使用服务账号认证并创建 BigQuery Client。
    2. 从单张配置表，或一条自定义 SQL 查询中读取行数据。
    3. 从选定内容列中拼装文档正文。
    4. 把选定元数据列写入文档 metadata。
    5. 如果配置了 ID 列，就用它生成稳定文档 ID；否则对正文做哈希。
    6. 增量同步时，把时间列作为有序游标来过滤数据。
    7. 删除对账时，抓取当前行 ID 的轻量快照。

    这里故意不支持“空查询等于扫描所有表”这种行为，因为在 BigQuery 中这样做
    既危险又昂贵。必须提供自定义 `query`，或者同时提供 `dataset_id` 与 `table_id`。
    """

    def __init__(
        self,
        project_id: str,
        dataset_id: Optional[str] = None,
        table_id: Optional[str] = None,
        location: Optional[str] = None,
        query: str = "",
        content_columns: str = "",
        metadata_columns: Optional[str] = None,
        id_column: Optional[str] = None,
        timestamp_column: Optional[str] = None,
        batch_size: int = INDEX_BATCH_SIZE,
        page_size: int = 1000,
        maximum_bytes_billed: Optional[int] = DEFAULT_MAXIMUM_BYTES_BILLED,
        job_timeout_ms: Optional[int] = None,
        use_query_cache: bool = True,
    ) -> None:
        """初始化 BigQuery 连接器。

        Args:
            project_id: 发起查询作业的 GCP 项目 ID。
            dataset_id: 数据集 ID（整表模式）。
            table_id: 表 ID（整表模式）。
            location: Client 和查询作业默认使用的地域，例如 `US`、`EU`。
            query: 自定义 GoogleSQL 查询（自定义查询模式）；如果提供，则优先于整表模式。
            content_columns: 逗号分隔的列名，这些列会被拼成文档正文。
            metadata_columns: 逗号分隔的列名，这些列会作为 metadata 保存（可选）。
            id_column: 用作稳定文档 ID 的列（可选；未提供时退化为正文哈希）。
            timestamp_column: 用于增量游标同步的时间列（可选）。
            batch_size: 每次产出的文档批大小。
            page_size: BigQuery 结果分页大小（只是拉取提示，不等于批大小）。
            maximum_bytes_billed: 每个查询作业都要带上的硬性成本保护阈值。
            job_timeout_ms: 可选的单个查询作业超时时间（毫秒）。
            use_query_cache: 是否允许使用 BigQuery 查询结果缓存。
        """
        self.project_id = (project_id or "").strip()
        self.dataset_id = (dataset_id or "").strip()
        self.table_id = (table_id or "").strip()
        self.location = (location or "").strip()
        self.query = (query or "").strip()
        self.content_columns = [c.strip() for c in (content_columns or "").split(",") if c.strip()]
        self.metadata_columns = [c.strip() for c in (metadata_columns or "").split(",") if c.strip()]
        self.id_column = id_column.strip() if id_column else None
        self.timestamp_column = timestamp_column.strip() if timestamp_column else None
        self.batch_size = batch_size
        self.page_size = page_size
        self.maximum_bytes_billed = maximum_bytes_billed
        self.job_timeout_ms = job_timeout_ms
        self.use_query_cache = use_query_cache

        self._client = None
        self._credentials: Dict[str, Any] = {}
        self._cursor_param_type: Optional[str] = None
        self._sync_connector_id: str | None = None
        self._sync_config: Dict[str, Any] | None = None
        self._pending_sync_cursor_value: Any = None
        self._pending_sync_cursor_id: Any = None

    # ------------------------------------------------------------------ #
    # 凭证与客户端
    # ------------------------------------------------------------------ #
    def load_credentials(self, credentials: Dict[str, Any]) -> Dict[str, Any] | None:
        """加载 BigQuery 服务账号凭证。

        `service_account_json` 既可以传字典，也可以传 JSON 字符串。
        """
        logging.debug("Loading credentials for BigQuery project: %s", self.project_id)

        raw = (credentials or {}).get("service_account_json")
        if not raw:
            raise ConnectorMissingCredentialError("BigQuery: missing service_account_json")

        if isinstance(raw, str):
            try:
                service_account_info = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ConnectorMissingCredentialError(f"BigQuery: service_account_json is not valid JSON: {exc}")
        elif isinstance(raw, dict):
            service_account_info = raw
        else:
            raise ConnectorMissingCredentialError("BigQuery: service_account_json must be a JSON string or object")

        self._credentials = {"service_account_info": service_account_info}
        return None

    def _get_client(self):
        """基于已加载的服务账号创建并缓存 BigQuery Client。"""
        if self._client is not None:
            return self._client

        if bigquery is None or service_account is None:
            raise ConnectorValidationError("BigQuery client not installed. Please install google-cloud-bigquery.")

        service_account_info = self._credentials.get("service_account_info")
        if not service_account_info:
            raise ConnectorMissingCredentialError("BigQuery credentials not loaded.")

        try:
            creds = service_account.Credentials.from_service_account_info(service_account_info)
        except Exception as exc:
            raise ConnectorValidationError(f"Failed to build BigQuery credentials: {exc}")

        try:
            self._client = bigquery.Client(
                project=self.project_id or None,
                credentials=creds,
                location=self.location or None,
            )
        except Exception as exc:
            raise ConnectorValidationError(f"Failed to create BigQuery client: {exc}")

        return self._client

    # ------------------------------------------------------------------ #
    # 查询构造
    # ------------------------------------------------------------------ #
    def _build_base_query(self) -> str:
        """返回唯一的基础查询（自定义查询优先于整表模式）。"""
        if self.query:
            return self.query.rstrip(";")
        if self.dataset_id and self.table_id:
            return f"SELECT * FROM `{self.project_id}.{self.dataset_id}.{self.table_id}`"
        raise ConnectorValidationError("BigQuery requires either a custom query or both dataset_id and table_id.")

    @staticmethod
    def _wrap_query(base_query: str, select_clause: str = "*") -> str:
        """把基础查询包一层，便于后续追加 `SELECT` 或 `WHERE`。"""
        return f"SELECT {select_clause} FROM ({base_query}) AS ragflow_src"

    def _build_query_job_config(
        self,
        query_parameters: Optional[List[Any]] = None,
        dry_run: bool = False,
    ):
        """构造 BigQuery 查询作业配置。"""
        config = bigquery.QueryJobConfig()
        config.use_legacy_sql = False
        config.use_query_cache = self.use_query_cache
        if self.maximum_bytes_billed:
            config.maximum_bytes_billed = int(self.maximum_bytes_billed)
        if self.job_timeout_ms:
            config.job_timeout_ms = int(self.job_timeout_ms)
        if query_parameters:
            config.query_parameters = query_parameters
        if dry_run:
            config.dry_run = True
            config.use_query_cache = False
        return config

    def _resolve_schema(self, client: Any, dry_run_job: Any = None) -> List[Any]:
        """解析当前基础查询对应的 schema。"""
        if not self.query and self.dataset_id and self.table_id:
            table = client.get_table(f"{self.project_id}.{self.dataset_id}.{self.table_id}")
            return table.schema
        else:
            if dry_run_job is None:
                dry_run_job = client.query(
                    self._wrap_query(self._build_base_query()),
                    job_config=self._build_query_job_config(dry_run=True),
                    location=self.location or None,
                )
            return dry_run_job.schema or []

    def _get_cursor_column_field_type(self) -> str:
        """解析时间列在 BigQuery 中的字段类型。"""
        client = self._get_client()
        schema = self._resolve_schema(client)

        for field in schema:
            if field.name == self.timestamp_column:
                return field.field_type
        raise ConnectorValidationError(f"BigQuery timestamp column '{self.timestamp_column}' was not found in the schema.")

    def _resolve_cursor_param_type(self) -> str:
        """解析并缓存游标参数在 BigQuery 中应使用的类型。"""
        if self._cursor_param_type is not None:
            return self._cursor_param_type
        field_type = (self._get_cursor_column_field_type() or "").upper()
        param_type = _CURSOR_PARAM_TYPE_MAP.get(field_type)
        if param_type is None:
            raise ConnectorValidationError(f"BigQuery timestamp column type '{field_type}' is not supported as a cursor.")
        self._cursor_param_type = param_type
        return param_type

    def _make_cursor_param(self, name: str, value: Any, param_type: str):
        """构造一个 BigQuery 标量查询参数。"""
        return bigquery.ScalarQueryParameter(name, param_type, value)

    def _build_time_filtered_query(
        self,
        base_query: str,
        start: Any = None,
        end: Any = None,
        start_id: Any = None,
    ) -> Tuple[str, List[Any]]:
        """构造按时间窗口过滤的查询及其参数列表。"""
        wrapped = self._wrap_query(base_query)
        if not self.timestamp_column or (start is None and end is None):
            return wrapped, []

        param_type = self._resolve_cursor_param_type()
        conditions: List[str] = []
        params: List[Any] = []
        if start is not None:
            if self.id_column and start_id is not None:
                conditions.append(f"(ragflow_src.{self.timestamp_column} > @start_cursor OR (ragflow_src.{self.timestamp_column} = @start_cursor AND ragflow_src.{self.id_column} > @start_cursor_id))")
                params.append(self._make_cursor_param("start_cursor", start, param_type))
                params.append(self._make_cursor_param("start_cursor_id", start_id, "STRING"))
            else:
                conditions.append(f"ragflow_src.{self.timestamp_column} >= @start_cursor")
                params.append(self._make_cursor_param("start_cursor", start, param_type))
        if end is not None:
            conditions.append(f"ragflow_src.{self.timestamp_column} <= @end_cursor")
            params.append(self._make_cursor_param("end_cursor", end, param_type))

        if conditions:
            wrapped = f"{wrapped} WHERE {' AND '.join(conditions)}"
        return wrapped, params

    def _build_max_timestamp_query(self, base_query: str) -> str:
        """构造读取最大时间游标的查询。"""
        if self.id_column:
            # 需要同时拿到“最大时间戳”以及该时间戳下的最大 ID，
            # 这样才能在同一时间戳有多条记录时稳定推进游标。
            return (
                f"SELECT ragflow_src.{self.timestamp_column}, MAX(ragflow_src.{self.id_column}) "
                f"FROM ({base_query}) AS ragflow_src "
                f"WHERE ragflow_src.{self.timestamp_column} = ("
                f"  SELECT MAX({self.timestamp_column}) FROM ({base_query})"
                f") "
                f"GROUP BY ragflow_src.{self.timestamp_column}"
            )
        return f"SELECT MAX(ragflow_src.{self.timestamp_column}), NULL FROM ({base_query}) AS ragflow_src"

    def _build_slim_query(self, base_query: str) -> str:
        """构造轻量查询，只抓取识别文档所需的列。"""
        columns = [self.id_column] if self.id_column else self.content_columns
        select_clause = ", ".join(f"ragflow_src.{column}" for column in columns)
        return self._wrap_query(base_query, select_clause)

    # ------------------------------------------------------------------ #
    # 游标序列化 / 反序列化
    # ------------------------------------------------------------------ #
    @staticmethod
    def serialize_cursor_value(value: Any) -> Any:
        # 连接器配置会落成 JSON，因此 datetime/date/time/Decimal 需要包装。
        # 其他标量游标（int/float/str）本身即可安全往返。
        if isinstance(value, datetime):
            return {_CURSOR_TYPE_KEY: "datetime", "value": value.isoformat()}
        if isinstance(value, date):
            return {_CURSOR_TYPE_KEY: "date", "value": value.isoformat()}
        if isinstance(value, time):
            return {_CURSOR_TYPE_KEY: "time", "value": value.isoformat()}
        if isinstance(value, Decimal):
            return {_CURSOR_TYPE_KEY: "decimal", "value": str(value)}
        return value

    @staticmethod
    def deserialize_cursor_value(value: Any) -> Any:
        """恢复由 `serialize_cursor_value()` 包装过的游标值。"""
        if isinstance(value, dict) and _CURSOR_TYPE_KEY in value:
            kind = value.get(_CURSOR_TYPE_KEY)
            if kind == "datetime":
                return datetime.fromisoformat(value["value"])
            if kind == "date":
                return date.fromisoformat(value["value"])
            if kind == "time":
                return time.fromisoformat(value["value"])
            if kind == "decimal":
                return Decimal(value["value"])
        return value

    # ------------------------------------------------------------------ #
    # 值渲染
    # ------------------------------------------------------------------ #
    @staticmethod
    def _render_content_value(value: Any) -> Optional[str]:
        """把字段值渲染为文档正文字符串；返回 `None` 表示跳过该值。"""
        if isinstance(value, (bytes, bytearray)):
            # 二进制内容不适合作为文档正文，直接跳过。
            return None
        if isinstance(value, (datetime, date, time)):
            return value.isoformat()
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, default=str)
        return str(value)

    @staticmethod
    def _render_metadata_value(value: Any) -> str:
        """把字段值渲染为 metadata 可保存的字符串。"""
        if isinstance(value, (bytes, bytearray)):
            return base64.b64encode(bytes(value)).decode("ascii")
        if isinstance(value, (datetime, date, time)):
            return value.isoformat()
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, default=str)
        return str(value)

    def _build_content(self, row_dict: Dict[str, Any]) -> str:
        """根据配置的内容列拼出文档正文。"""
        content_parts = []
        for col in self.content_columns:
            if col not in row_dict or row_dict[col] is None:
                continue
            rendered = self._render_content_value(row_dict[col])
            if rendered is None:
                continue
            content_parts.append(f"【{col}】:\n{rendered}")
        return "\n\n".join(content_parts)

    def _id_prefix(self) -> str:
        """返回当前文档 ID 的统一前缀。"""
        if not self.query and self.dataset_id and self.table_id:
            return f"bigquery:{self.project_id}:{self.dataset_id}.{self.table_id}"
        return f"bigquery:{self.project_id}:query"

    def _build_document_id_from_row(self, row_dict: Dict[str, Any]) -> str:
        """根据一行数据生成稳定的文档 ID。"""
        prefix = self._id_prefix()
        if self.id_column and self.id_column in row_dict and row_dict[self.id_column] is not None:
            return f"{prefix}:{row_dict[self.id_column]}"
        content = self._build_content(row_dict)
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{prefix}:{content_hash}"

    def _row_to_document(self, row_dict: Dict[str, Any]) -> Document:
        """把 BigQuery 的一行结果转换成 `Document`。"""
        content = self._build_content(row_dict)
        metadata = {}
        for col in self.metadata_columns:
            if col not in row_dict or row_dict[col] is None:
                continue
            metadata[col] = self._render_metadata_value(row_dict[col])

        doc_updated_at = datetime.now(timezone.utc)
        if self.timestamp_column and row_dict.get(self.timestamp_column) is not None:
            ts_value = row_dict[self.timestamp_column]
            if isinstance(ts_value, datetime):
                if ts_value.tzinfo is None:
                    doc_updated_at = ts_value.replace(tzinfo=timezone.utc)
                else:
                    doc_updated_at = ts_value.astimezone(timezone.utc)
            elif isinstance(ts_value, date):
                doc_updated_at = datetime(ts_value.year, ts_value.month, ts_value.day, tzinfo=timezone.utc)

        first_content_col = self.content_columns[0] if self.content_columns else "record"
        semantic_id = str(row_dict.get(first_content_col, "bigquery_record")).replace("\n", " ").replace("\r", " ").strip()[:100]
        blob = content.encode("utf-8")

        return Document(
            id=self._build_document_id_from_row(row_dict),
            blob=blob,
            source=DocumentSource.BIGQUERY,
            semantic_identifier=semantic_id,
            extension=".txt",
            doc_updated_at=doc_updated_at,
            size_bytes=len(blob),
            metadata=metadata if metadata else None,
        )

    # ------------------------------------------------------------------ #
    # 查询执行
    # ------------------------------------------------------------------ #
    def _yield_rows_from_query(
        self,
        query: str,
        query_parameters: Optional[List[Any]] = None,
    ) -> Generator[list[Document], None, None]:
        """执行查询并按批产出文档。"""
        client = self._get_client()
        logging.info("Executing BigQuery query: %s...", query[:200])
        job = client.query(
            query,
            job_config=self._build_query_job_config(query_parameters=query_parameters),
            location=self.location or None,
        )
        result = job.result(page_size=self.page_size)

        batch: list[Document] = []
        for row in result:
            try:
                doc = self._row_to_document(dict(row))
                batch.append(doc)
                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []
            except Exception as exc:
                logging.warning("Error converting BigQuery row to document: %s", exc)
                continue

        if batch:
            yield batch

    def _yield_slim_documents_from_query(
        self,
        query: str,
    ) -> Generator[list[SlimDocument], None, None]:
        """执行轻量查询并按批产出 `SlimDocument`。"""
        client = self._get_client()
        logging.debug("Executing BigQuery slim query: %s...", query[:200])
        job = client.query(
            query,
            job_config=self._build_query_job_config(),
            location=self.location or None,
        )
        result = job.result(page_size=self.page_size)

        batch: list[SlimDocument] = []
        for row in result:
            batch.append(SlimDocument(id=self._build_document_id_from_row(dict(row))))
            if len(batch) >= self.batch_size:
                yield batch
                batch = []

        if batch:
            yield batch

    def _yield_documents(
        self,
        start: Any = None,
        end: Any = None,
        start_id: Any = None,
    ) -> Generator[list[Document], None, None]:
        """按给定游标范围产出文档批次。"""
        base_query = self._build_base_query()
        query, params = self._build_time_filtered_query(base_query, start, end, start_id)
        yield from self._yield_rows_from_query(query, params)

    def get_max_cursor_value(self) -> Tuple[Any, Any]:
        """返回当前最大游标值，以及同一游标下的最大 ID。"""
        if not self.timestamp_column:
            return None, None

        client = self._get_client()
        query = self._build_max_timestamp_query(self._build_base_query())
        logging.debug("Executing BigQuery max timestamp query: %s...", query[:200])
        job = client.query(
            query,
            job_config=self._build_query_job_config(),
            location=self.location or None,
        )
        row = next(iter(job.result()), None)
        if row is None or row[0] is None:
            return None, None
        return row[0], row[1]

    # ------------------------------------------------------------------ #
    # `LoadConnector` / `PollConnector` 接口实现
    # ------------------------------------------------------------------ #
    def load_from_state(self) -> Generator[list[Document], None, None]:
        """从配置的表或查询中加载全部行（全量同步）。"""
        logging.debug("Loading all records from BigQuery project: %s", self.project_id)
        return self._yield_documents()

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Generator[list[Document], None, None]:
        """轮询新增或更新的行；该方法主要是为了接口完整性而提供。

        实际编排层主要通过 `load_from_state` / `load_from_cursor_range`
        驱动全量或增量同步；如果没有时间列，这里会退回全量同步。
        """
        if not self.timestamp_column:
            logging.warning("No timestamp column configured for incremental sync. Falling back to full sync.")
            return self.load_from_state()
        start_dt = datetime.fromtimestamp(start, tz=timezone.utc) if start else None
        end_dt = datetime.fromtimestamp(end, tz=timezone.utc) if end else None
        return self._yield_documents(start_dt, end_dt)

    def load_from_cursor_range(
        self,
        start_value: Any = None,
        end_value: Any = None,
        start_id: Any = None,
    ) -> Generator[list[Document], None, None]:
        """按游标区间加载文档。"""
        if end_value is None:
            return iter(())
        if start_value is not None and end_value < start_value:
            return iter(())
        return self._yield_documents(start_value, end_value, start_id)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """抓取当前全部文档的轻量快照，用于删除对账或权限同步。"""
        del callback
        yield from self._yield_slim_documents_from_query(self._build_slim_query(self._build_base_query()))

    # ------------------------------------------------------------------ #
    # 同步状态持久化（成功后推进游标）
    # ------------------------------------------------------------------ #
    def prepare_sync_state(self, connector_id: str, config: Dict[str, Any]) -> None:
        """在正式抓取前记录本轮待持久化的游标状态。"""
        self._sync_connector_id = connector_id
        self._sync_config = copy.deepcopy(config)
        if not self.timestamp_column:
            self._pending_sync_cursor_value = None
            self._pending_sync_cursor_id = None
            return
        self._pending_sync_cursor_value, self._pending_sync_cursor_id = self.get_max_cursor_value()

    def get_saved_sync_cursor_value(self) -> Any:
        """读取上次同步成功后保存的游标值。"""
        if self._sync_config is None:
            return None
        return self.deserialize_cursor_value(self._sync_config.get("sync_cursor_value"))

    def get_saved_sync_cursor_id(self) -> Any:
        """读取上次同步成功后保存的游标 ID。"""
        if self._sync_config is None:
            return None
        return self._sync_config.get("sync_cursor_id")

    def persist_sync_state(self) -> None:
        """把待提交的游标状态写回连接器配置。"""
        if not self.timestamp_column or self._sync_connector_id is None or self._sync_config is None:
            return

        from api.db.services.connector_service import ConnectorService

        updated_conf = copy.deepcopy(self._sync_config)
        updated_conf["sync_cursor_value"] = self.serialize_cursor_value(self._pending_sync_cursor_value)
        updated_conf["sync_cursor_id"] = self._pending_sync_cursor_id
        ConnectorService.update_by_id(self._sync_connector_id, {"config": updated_conf})
        self._sync_config = updated_conf

    # ------------------------------------------------------------------ #
    # 配置校验
    # ------------------------------------------------------------------ #
    def validate_connector_settings(self) -> None:
        """通过 `SELECT 1` 和基础查询 dry-run 来校验配置是否正确。"""
        if not self._credentials:
            raise ConnectorMissingCredentialError("BigQuery credentials not loaded.")
        if not self.project_id:
            raise ConnectorValidationError("BigQuery project_id is required.")
        if not self.content_columns:
            raise ConnectorValidationError("At least one content column must be specified.")
        if not self.query and not (self.dataset_id and self.table_id):
            raise ConnectorValidationError("BigQuery requires either a custom query or both dataset_id and table_id.")

        try:
            client = self._get_client()

            # 成本很低的连通性检查。
            client.query(
                "SELECT 1",
                job_config=self._build_query_job_config(),
                location=self.location or None,
            ).result()

            # 对真实基础查询做 dry-run，既能校验 SQL，也能估算扫描成本。
            dry_run_job = client.query(
                self._wrap_query(self._build_base_query()),
                job_config=self._build_query_job_config(dry_run=True),
                location=self.location or None,
            )
            estimated_bytes = getattr(dry_run_job, "total_bytes_processed", None)
            if estimated_bytes is not None:
                logging.info("BigQuery base query dry-run estimate: %s bytes processed.", estimated_bytes)

            schema = self._resolve_schema(client, dry_run_job)
            schema_columns = {field.name for field in schema}

            required = set(self.content_columns)
            optional = set(self.metadata_columns)
            if self.id_column:
                optional.add(self.id_column)
            if self.timestamp_column:
                optional.add(self.timestamp_column)

            missing = (required | optional) - schema_columns
            if missing:
                raise ConnectorValidationError(f"BigQuery configured columns not found in schema: {', '.join(sorted(missing))}")

            if self.timestamp_column:
                self._resolve_cursor_param_type()
        except (ConnectorValidationError, ConnectorMissingCredentialError):
            raise
        except Exception as exc:
            raise ConnectorValidationError(f"BigQuery validation failed: {exc}")
