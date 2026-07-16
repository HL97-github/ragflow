"""SharePoint 数据源连接器。

【这个文件是干什么的？】
- 负责通过 Microsoft Graph 访问 SharePoint 站点下的文档库，遍历文件并下载内容，转换为可进入 RAGFlow 索引链路的 `Document`。

【在项目中的角色】
- 它实现了带 checkpoint 的文件型连接器接口，但当前一次运行会完整遍历站点下的文档库；checkpoint 主要用于和统一同步框架对齐。

【几个初学者需要知道的概念】
- SharePoint 站点下通常会暴露多个文档库，在 Graph 里对应多个 `drive`。
- `driveItem` 的 ID 只在单个 drive 内唯一，所以代码里会用 `drive_id:item_id` 组合成全局文档 ID。
- 这里既读取元数据，也会把文件二进制内容真正下载下来。
- 权限同步虽然暴露了接口，但当前 ACL 到 `ExternalAccess` 的映射链路还没有打通，所以权限同步与普通加载行为一致。
- 增量同步目前通过 `lastModifiedDateTime` 与 `start/end` 时间窗口比较实现。

【谁调用它？】
- 一般由同步 worker、连接器服务和清理失效文档的流程调用。

补充说明：
- 对接系统：Microsoft SharePoint。
- 数据类型：站点文档库中的文件内容与文件元数据。
- 鉴权方式：Azure AD 应用的 client credentials（MSAL）。
- 增量同步：按文件 `lastModifiedDateTime` 做时间窗过滤。
"""

import logging
from datetime import datetime, timezone
from typing import Any, Generator

import msal
from office365.graph_client import GraphClient

from common.data_source.config import INDEX_BATCH_SIZE
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
)
from common.data_source.interfaces import (
    CheckpointedConnectorWithPermSync,
    SecondsSinceUnixEpoch,
    SlimConnectorWithPermSync,
)
from common.data_source.models import (
    ConnectorCheckpoint,
    ConnectorFailure,
    Document,
    DocumentFailure,
    SlimDocument,
)

GRAPH_SCOPES = ["https://graph.microsoft.com/.default"]


class SharePointConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """用于访问 SharePoint 站点和文档库的连接器。"""

    def __init__(self, batch_size: int = INDEX_BATCH_SIZE) -> None:
        self.batch_size = batch_size
        self.graph_client: GraphClient | None = None
        self._site_url: str | None = None

    # -- 鉴权 ---------------------------------------------------------

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        """使用应用凭证配置 Microsoft Graph 客户端。

        `GraphClient` 需要一个“按需取 token”的回调，所以这里不会立刻发网络请求；
        真正第一次访问 SharePoint 时，才会触发 `acquire_token_for_client`。
        """
        tenant_id = credentials.get("tenant_id")
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")
        site_url = credentials.get("site_url")

        if not all([tenant_id, client_id, client_secret, site_url]):
            raise ConnectorMissingCredentialError("SharePoint credentials are incomplete")

        self._site_url = site_url
        authority = f"https://login.microsoftonline.com/{tenant_id}"

        def _acquire_token() -> dict[str, Any]:
            app = msal.ConfidentialClientApplication(
                client_id=client_id,
                client_credential=client_secret,
                authority=authority,
            )
            token = app.acquire_token_for_client(scopes=GRAPH_SCOPES)
            if "access_token" not in token:
                detail = token.get("error_description") or token.get("error") or token
                raise ConnectorMissingCredentialError(f"Failed to acquire SharePoint access token: {detail}")
            return token

        self.graph_client = GraphClient(_acquire_token)
        return None

    def validate_connector_settings(self) -> None:
        """通过解析目标站点来校验凭证是否可用。"""
        if self.graph_client is None or not self._site_url:
            raise ConnectorMissingCredentialError("SharePoint")

        try:
            site = self.graph_client.sites.get_by_url(self._site_url).execute_query()
            if not site:
                raise ConnectorValidationError("Failed to access SharePoint site")
        except ConnectorValidationError:
            raise
        except Exception as e:
            message = str(e)
            if "401" in message or "403" in message:
                raise ConnectorValidationError("Invalid credentials or insufficient permissions for SharePoint")
            raise ConnectorValidationError(f"SharePoint validation error: {e}")

    # -- 遍历辅助方法 ---------------------------------------------------

    def _iter_drives(self):
        site = self.graph_client.sites.get_by_url(self._site_url).execute_query()
        return site.drives.get().execute_query()

    @staticmethod
    def _is_folder(drive_item: Any) -> bool:
        return "folder" in getattr(drive_item, "properties", {})

    def _walk_files(self, root_item: Any) -> Generator[Any, None, None]:
        """对 drive 做深度优先遍历，只产出文件类型的 `driveItem`。"""
        stack = [root_item]
        while stack:
            folder = stack.pop()
            children = folder.children.get().execute_query()
            for child in children:
                if self._is_folder(child):
                    stack.append(child)
                else:
                    yield child

    @staticmethod
    def _modified_dt(drive_item: Any) -> datetime | None:
        value = getattr(drive_item, "last_modified_datetime", None)
        if value is None:
            value = getattr(drive_item, "properties", {}).get("lastModifiedDateTime")
        if value is None:
            return None
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value

    @staticmethod
    def _composite_doc_id(drive_id: Any, drive_item: Any) -> str:
        # Graph 的 driveItem ID 只在单个 drive 内唯一。
        # 一个 SharePoint 站点可能有多个文档库（多个 drive），所以这里要把
        # drive ID 拼进文档 ID，保证整个连接器范围内的唯一性。
        return f"{drive_id}:{drive_item.id}"

    def _drive_item_to_document(self, drive_item: Any, drive_id: Any, drive_name: str) -> Document:
        name = drive_item.name or str(drive_item.id)
        content_result = drive_item.get_content().execute_query()
        blob = content_result.value or b""
        if isinstance(blob, str):
            blob = blob.encode("utf-8")

        extension = ""
        if "." in name:
            extension = "." + name.rsplit(".", 1)[1]

        size_bytes = getattr(drive_item, "properties", {}).get("size")
        if not size_bytes:
            size_bytes = len(blob)

        modified = self._modified_dt(drive_item) or datetime.now(timezone.utc)

        metadata = {"drive": drive_name, "drive_id": str(drive_id), "drive_item_id": str(drive_item.id)}
        web_url = getattr(drive_item, "web_url", None)
        if web_url:
            metadata["web_url"] = web_url

        return Document(
            id=self._composite_doc_id(drive_id, drive_item),
            source="sharepoint",
            semantic_identifier=name,
            extension=extension,
            blob=blob,
            size_bytes=int(size_bytes),
            doc_updated_at=modified,
            metadata=metadata,
        )

    def _generate_documents(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
    ) -> Generator[Document | ConnectorFailure, None, None]:
        if self.graph_client is None or not self._site_url:
            raise ConnectorMissingCredentialError("SharePoint")

        for drive in self._iter_drives():
            drive_name = getattr(drive, "name", None) or getattr(drive, "properties", {}).get("name", "")
            drive_id = getattr(drive, "id", None) or getattr(drive, "properties", {}).get("id", "")
            for drive_item in self._walk_files(drive.root):
                try:
                    modified = self._modified_dt(drive_item)
                    if modified is not None:
                        ts = modified.timestamp()
                        # `start` 是严格下界；全量重建时通常会传 `start=0`。
                        if not (start < ts <= end):
                            continue
                    yield self._drive_item_to_document(drive_item, drive_id, drive_name)
                except Exception as e:
                    logging.exception("SharePoint failed to process drive item")
                    yield ConnectorFailure(
                        failed_document=DocumentFailure(
                            document_id=self._composite_doc_id(drive_id, drive_item) if getattr(drive_item, "id", None) is not None else "unknown",
                            document_link=getattr(drive_item, "web_url", "") or "",
                        ),
                        failure_message=str(e),
                        exception=e,
                    )

    # -- checkpointed connector 接口 ------------------------------------

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """把站点下的每个文件都作为 `Document` 产出，然后结束。

        当前实现会在一次运行里完整遍历所有文档库，因此返回的 checkpoint
        总是 `has_more=False`。
        """
        yield from self._generate_documents(start, end)
        return ConnectorCheckpoint(has_more=False)

    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """带权限感知的变体。

        目前 SharePoint ACL 到 `ExternalAccess` 的映射尚未接入同步流水线，
        因此这里暂时与 `load_from_checkpoint` 返回相同的数据。
        """
        return self.load_from_checkpoint(start, end, checkpoint)

    def build_dummy_checkpoint(self) -> ConnectorCheckpoint:
        return ConnectorCheckpoint(has_more=True)

    def validate_checkpoint_json(self, checkpoint_json: str) -> ConnectorCheckpoint:
        return ConnectorCheckpoint(has_more=True)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """按批返回瘦文档（仅 ID），供清理失效文档或权限同步使用。"""
        if self.graph_client is None or not self._site_url:
            raise ConnectorMissingCredentialError("SharePoint")

        batch: list[SlimDocument] = []
        for drive in self._iter_drives():
            drive_id = getattr(drive, "id", None) or getattr(drive, "properties", {}).get("id", "")
            for drive_item in self._walk_files(drive.root):
                batch.append(SlimDocument(id=self._composite_doc_id(drive_id, drive_item)))
                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch
