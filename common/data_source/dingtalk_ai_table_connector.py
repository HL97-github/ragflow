"""钉钉 AI 表（Notable）数据源连接器。

【这个文件是干什么的？】
- 负责从钉钉 AI 表中读取表格记录，把每条记录转换成 JSON 文档供 RAGFlow 同步。

【在项目中的角色】
- 它是一个业务表格类连接器：先枚举某个 table 下的全部 sheet，再分页读取每个 sheet 中的 record。

【几个初学者需要知道的概念】
- 这里的 “notable” 指的是钉钉 AI 表开放平台接口名称。
- 一张 AI 表可能包含多个 sheet，因此文档 ID 需要同时带上 `table_id`、`sheet_id` 和 `record_id`。
- 文档正文不是二进制附件，而是把字段字典序列化为 JSON 文本。
- 鉴权依赖钉钉访问令牌和操作人 `operator_id`。
- 当前所谓“增量同步”实际上仍是全量列记录后再按文档时间做窗口过滤；由于这里的更新时间目前取的是同步当下时间，所以更适合理解为全量重扫型连接器。

【谁调用它？】
- 一般由数据源同步任务、失效文档清理流程和配置校验逻辑调用。

补充说明：
- 对接系统：钉钉 AI 表（Notable）。
- 数据类型：sheet 中的表记录字段。
- 鉴权方式：钉钉 access token + operator_id。
- 增量同步：当前实现不依赖服务端变更游标，主要是全量扫描后做时间窗口判断。

接口文档：
- `GetAllSheets`: https://open.dingtalk.com/document/development/api-notable-getallsheets
- `ListRecords`: https://open.dingtalk.com/document/development/api-notable-listrecords
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any

from alibabacloud_dingtalk.notable_1_0.client import Client as NotableClient
from alibabacloud_dingtalk.notable_1_0 import models as notable_models
from alibabacloud_tea_openapi import models as open_api_models
from alibabacloud_tea_util import models as util_models
from alibabacloud_tea_util.client import Client as UtilClient

from common.data_source.config import INDEX_BATCH_SIZE, DocumentSource
from common.data_source.exceptions import ConnectorMissingCredentialError, ConnectorValidationError
from common.data_source.interfaces import LoadConnector, PollConnector, SecondsSinceUnixEpoch, SlimConnectorWithPermSync
from common.data_source.models import Document, GenerateDocumentsOutput, GenerateSlimDocumentOutput, SlimDocument

logger = logging.getLogger(__name__)

# 钉钉 AI 表文档 ID 前缀，确保和其他连接器的文档命名空间隔离。
_DINGTALK_AI_TABLE_DOC_ID_PREFIX = "dingtalk_ai_table:"


class DingTalkAITableClientNotSetUpError(PermissionError):
    """钉钉 AI 表客户端尚未初始化时抛出的异常。"""

    def __init__(self) -> None:
        super().__init__("DingTalk Notable client is not set up. Did you forget to call load_credentials()?")


class DingTalkAITableConnector(LoadConnector, PollConnector, SlimConnectorWithPermSync):
    """用于访问钉钉 AI 表记录的连接器。

    这个连接器会：
    1. 用 `GetAllSheets` 取出指定 table 下的全部 sheet；
    2. 对每个 sheet 用 `ListRecords` 分页拉取全部记录；
    3. 把每条记录转换成 `Document`，交给 RAGFlow 后续流水线处理。

    必需凭证：
    - `access_token`: 钉钉访问令牌（`x-acs-dingtalk-access-token`）
    - `operator_id`: 发起 API 调用的用户 `unionId`

    关键配置：
    - `table_id`: AI 表 ID，例如 `qnYxxx`
    """

    def __init__(
        self,
        table_id: str,
        operator_id: str,
        batch_size: int = INDEX_BATCH_SIZE,
    ) -> None:
        """初始化钉钉 AI 表连接器。

        参数：
            table_id: AI 表 ID
            operator_id: 调用接口所用用户的 `unionId`
            batch_size: 每批生成文档的记录数
        """
        self.table_id = table_id
        self.operator_id = operator_id
        self.batch_size = batch_size
        self._client: NotableClient | None = None
        self._access_token: str | None = None

    def _document_id(self, sheet_id: str, record_id: str) -> str:
        return f"{_DINGTALK_AI_TABLE_DOC_ID_PREFIX}{self.table_id}:{sheet_id}:{record_id}"

    def _create_client(self) -> NotableClient:
        """创建钉钉 AI 表 API 客户端。"""
        config = open_api_models.Config()
        config.protocol = "https"
        config.region_id = "central"
        return NotableClient(config)

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        """加载钉钉凭证。

        参数：
            credentials: 包含 `access_token` 的字典

        返回：
            `None`
        """
        access_token = credentials.get("access_token")
        if not access_token:
            raise ConnectorMissingCredentialError("DingTalk access_token is required")

        self._access_token = access_token
        self._client = self._create_client()
        return None

    @property
    def client(self) -> NotableClient:
        """获取钉钉 AI 表客户端。"""
        if self._client is None:
            raise DingTalkAITableClientNotSetUpError()
        return self._client

    @property
    def access_token(self) -> str:
        """获取当前访问令牌。"""
        if self._access_token is None:
            raise ConnectorMissingCredentialError("DingTalk access_token not loaded")
        return self._access_token

    def validate_connector_settings(self) -> None:
        """通过尝试读取全部 sheet 来校验连接器配置。"""
        if self._client is None or self._access_token is None:
            raise ConnectorMissingCredentialError("DingTalk Notable")

        try:
            # 直接调用读取 sheet 接口，验证 token、operator_id 和 table_id 是否可用。
            headers = notable_models.GetAllSheetsHeaders()
            headers.x_acs_dingtalk_access_token = self._access_token

            request = notable_models.GetAllSheetsRequest(
                operator_id=self.operator_id,
            )

            self.client.get_all_sheets_with_options(
                self.table_id,
                request,
                headers,
                util_models.RuntimeOptions(),
            )
        except Exception as e:
            logger.exception("[DingTalk Notable]: Failed to validate credentials")
            raise ConnectorValidationError(f"DingTalk Notable credential validation failed: {e}")

    def _get_all_sheets(self) -> list[dict[str, Any]]:
        """获取 AI 表中的全部 sheet。"""
        headers = notable_models.GetAllSheetsHeaders()
        headers.x_acs_dingtalk_access_token = self._access_token

        request = notable_models.GetAllSheetsRequest(
            operator_id=self.operator_id,
        )

        try:
            response = self.client.get_all_sheets_with_options(
                self.table_id,
                request,
                headers,
                util_models.RuntimeOptions(),
            )

            sheets = []
            if response.body and response.body.value:
                for sheet in response.body.value:
                    sheets.append(
                        {
                            "id": sheet.id,
                            "name": sheet.name,
                        }
                    )

            logger.info(f"[DingTalk Notable]: Found {len(sheets)} sheets in table {self.table_id}")
            return sheets

        except Exception as e:
            logger.exception(f"[DingTalk Notable]: Failed to get sheets: {e}")
            raise

    def _list_records(
        self,
        sheet_id: str,
        next_token: str | None = None,
        max_results: int = 100,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """分页获取某个 sheet 下的记录。"""
        headers = notable_models.ListRecordsHeaders()
        headers.x_acs_dingtalk_access_token = self._access_token

        request = notable_models.ListRecordsRequest(
            operator_id=self.operator_id,
            max_results=max_results,
            next_token=next_token or "",
        )

        try:
            response = self.client.list_records_with_options(
                self.table_id,
                sheet_id,
                request,
                headers,
                util_models.RuntimeOptions(),
            )

            records = []
            new_next_token = None

            if response.body:
                if response.body.records:
                    for record in response.body.records:
                        records.append(
                            {
                                "id": record.id,
                                "fields": record.fields,
                            }
                        )
                if response.body.next_token:
                    new_next_token = response.body.next_token

            return records, new_next_token

        except Exception as e:
            if not UtilClient.empty(getattr(e, "code", None)) and not UtilClient.empty(getattr(e, "message", None)):
                logger.error(f"[DingTalk AITable]: API error - code: {e.code}, message: {e.message}")
            raise

    def _get_all_records(self, sheet_id: str) -> list[dict[str, Any]]:
        """通过分页把一个 sheet 的全部记录都取回来。"""
        all_records = []
        next_token = None

        while True:
            records, next_token = self._list_records(
                sheet_id=sheet_id,
                next_token=next_token,
            )
            all_records.extend(records)

            if not next_token:
                break

        logger.info(f"[DingTalk Notable]: Retrieved {len(all_records)} records from sheet {sheet_id}")
        return all_records

    def _convert_record_to_document(
        self,
        record: dict[str, Any],
        sheet_id: str,
        sheet_name: str,
    ) -> Document:
        """把一条 AI 表记录转换成 `Document`。"""
        record_id = record.get("id", "unknown")
        fields = record.get("fields", {})

        doc_id = self._document_id(sheet_id, str(record_id))

        # 钉钉 AI 表的字段本质是结构化记录，这里直接序列化成 JSON 文本正文。
        content = json.dumps(fields, ensure_ascii=False, indent=2)
        blob = content.encode("utf-8")

        # 尽量从字段里挑一个较短、可读性较好的字符串作为展示名称。
        semantic_identifier = f"{sheet_name} - Record {record_id}"

        # 这里是启发式挑选“看起来像标题”的字段。
        for key, value in fields.items():
            if isinstance(value, str) and len(value) > 0 and len(value) < 100:
                semantic_identifier = f"{sheet_name} - {value[:50]}"
                break

        # 元数据里保留表、sheet、record 三层定位信息。
        metadata: dict[str, str | list[str]] = {
            "table_id": self.table_id,
            "sheet_id": sheet_id,
            "sheet_name": sheet_name,
            "record_id": record_id,
        }

        # 最终输出一个 JSON 文档。
        doc = Document(
            id=doc_id,
            source=DocumentSource.DINGTALK_AI_TABLE,
            semantic_identifier=semantic_identifier,
            extension=".json",
            blob=blob,
            size_bytes=len(blob),
            doc_updated_at=datetime.now(timezone.utc),
            metadata=metadata,
        )

        return doc

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        """列出所有 sheet 的当前记录 ID，但不构造完整文档正文。

        这里返回的 ID 与 `_convert_record_to_document` / 全量同步保持一致。
        """
        del callback
        logger.info(
            "[DingTalk Notable]: slim snapshot table_id=%s operator_id=%s",
            self.table_id,
            self.operator_id,
        )
        sheets = self._get_all_sheets()
        batch: list[SlimDocument] = []
        for sheet in sheets:
            sheet_id = sheet["id"]
            next_token: str | None = None
            while True:
                records, next_token = self._list_records(
                    sheet_id=sheet_id,
                    next_token=next_token,
                )
                for record in records:
                    rid = record.get("id")
                    if not rid:
                        continue
                    batch.append(SlimDocument(id=self._document_id(sheet_id, str(rid))))
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
                if not next_token:
                    break
        if batch:
            yield batch

    def _yield_documents_from_table(
        self,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> GenerateDocumentsOutput:
        """从整张 AI 表的所有 sheet 中产出文档批次。"""
        # 先取出当前表下的全部 sheet。
        sheets = self._get_all_sheets()

        batch: list[Document] = []

        for sheet in sheets:
            sheet_id = sheet["id"]
            sheet_name = sheet["name"]

            # 再把该 sheet 中的所有记录都拉回来。
            records = self._get_all_records(sheet_id)

            for record in records:
                doc = self._convert_record_to_document(
                    record=record,
                    sheet_id=sheet_id,
                    sheet_name=sheet_name,
                )

                # 当前实现没有服务端更新时间字段，这里的时间过滤只能基于生成出来的文档时间做。
                if start is not None or end is not None:
                    doc_time = doc.doc_updated_at.timestamp() if doc.doc_updated_at else None
                    if doc_time is not None:
                        if start is not None and doc_time < start:
                            continue
                        if end is not None and doc_time > end:
                            continue

                batch.append(doc)

                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []

        if batch:
            yield batch

    def load_from_state(self) -> GenerateDocumentsOutput:
        """执行一次全量加载。"""
        return self._yield_documents_from_table()

    def poll_source(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
    ) -> GenerateDocumentsOutput:
        """按时间窗口轮询文档。"""
        return self._yield_documents_from_table(start=start, end=end)


if __name__ == "__main__":
    import os

    logging.basicConfig(level=logging.DEBUG)

    # 示例用法
    table_id = os.environ.get("DINGTALK_AI_TABLE_BASE_ID", "")
    operator_id = os.environ.get("DINGTALK_OPERATOR_ID", "")
    access_token = os.environ.get("DINGTALK_ACCESS_TOKEN", "")

    if not all([table_id, operator_id, access_token]):
        print("Please set DINGTALK_AI_TABLE_BASE_ID, DINGTALK_OPERATOR_ID, and DINGTALK_ACCESS_TOKEN environment variables")
        exit(1)

    connector = DingTalkAITableConnector(
        table_id=table_id,
        operator_id=operator_id,
    )
    connector.load_credentials({"access_token": access_token})

    try:
        connector.validate_connector_settings()
        print("Connector settings validated successfully")
    except Exception as e:
        print(f"Validation failed: {e}")
        exit(1)

    document_batches = connector.load_from_state()
    try:
        first_batch = next(document_batches)
        print(f"Loaded {len(first_batch)} documents in first batch.")
        for doc in first_batch[:5]:  # Print first 5 docs
            print(f"- {doc.semantic_identifier} ({doc.size_bytes} bytes)")
            print(f"  Metadata: {doc.metadata}")
    except StopIteration:
        print("No documents available in DingTalk Notable table.")
