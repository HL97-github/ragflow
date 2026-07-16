"""Azure Blob Storage 数据源连接器。

【这个文件是干什么的？】
- 负责从用户自己的 Azure Blob 容器中读取对象（blob），并把它们转换为 RAGFlow 知识库可索引的文档。

【在项目中的角色】
- 它是一个带 checkpoint 的对象存储型连接器。它与 RAGFlow 自己拿来存内部文件的 Azure 存储后端不同，这里接的是“用户的业务数据源”。

【几个初学者需要知道的概念】
- Azure Blob 里的“文件”在 SDK 里通常叫 blob，本质上是对象存储里的对象。
- 这个连接器支持三种互斥鉴权方式：连接串、账号名+账号 key、容器 URL + SAS token。
- `prefix` 可以把同步范围限制在容器内的某个路径前缀下。
- 每个 blob 的 ETag 会作为 `fingerprint` 输出，后续索引链路可用它判断内容是否真的变化。
- 这里的增量同步主要依赖 `last_modified` 与轮询时间窗口比较，而不是本连接器自己持久化 ETag 状态。

【谁调用它？】
- 一般由带 checkpoint 的同步任务、权限同步流程和清理流程调用。

补充说明：
- 对接系统：Azure Blob Storage。
- 数据类型：容器中的 blob 内容及其元数据。
- 鉴权方式：连接串 / account key / SAS token 三选一。
- 增量同步：比较 `last_modified` 与 `since_epoch/until_epoch` 时间窗口。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Generator

from common.data_source.config import INDEX_BATCH_SIZE
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from common.data_source.interfaces import (
    CheckpointedConnectorWithPermSync,
    SecondsSinceUnixEpoch,
    SlimConnectorWithPermSync,
)
from common.data_source.models import ConnectorCheckpoint, SlimDocument

logger = logging.getLogger(__name__)

# 受支持扩展名与 OneDrive 连接器尽量保持一致，减少跨文件源行为差异。
_SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".doc",
    ".xlsx",
    ".xls",
    ".pptx",
    ".ppt",
    ".txt",
    ".md",
    ".csv",
    ".html",
    ".htm",
    ".json",
    ".xml",
}

_AZURE_ENDPOINT_SUFFIX = "blob.core.windows.net"


class AzureBlobCheckpoint(ConnectorCheckpoint):
    """Azure Blob 连接器使用的 checkpoint 标记。

    这个连接器本身并不持久化复杂的跨轮状态：一次 `load_from_checkpoint`
    会把容器列举一遍，然后把 `has_more` 设为 `False`。

    增量范围主要来自轮询时间窗口，而单个 blob 是否发生内容变化，则依赖后续
    索引链路持久化的 `fingerprint`（即 ETag）。
    """


class AzureBlobConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """Azure Blob Storage 数据源连接器。

    通过 `auth_mode` 选择三种鉴权模式之一（连接串、账号 key、SAS token），
    然后遍历指定容器及其可选 `prefix` 下的 blob。

    每个 blob 的 ETag 会作为文档指纹暴露出去，使后续流水线能够跳过未变化内容，
    避免重复 embedding。
    """

    def __init__(
        self,
        batch_size: int = INDEX_BATCH_SIZE,
        prefix: str | None = None,
        allow_images: bool = False,
        auth_mode: str | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.prefix = (prefix or "").lstrip("/")
        self.allow_images = allow_images
        # 显式选择的鉴权模式只能是 "connection_string"、"account_key"、
        # "sas_token" 三种之一；若为空，再回退到字段优先级推断。
        self.auth_mode = (auth_mode or "").strip().lower()
        self._container_client = None

    # ------------------------------------------------------------------
    # 鉴权
    # ------------------------------------------------------------------

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        from azure.storage.blob import BlobServiceClient, ContainerClient

        conn_str = credentials.get("connection_string")
        account_name = credentials.get("account_name")
        account_key = credentials.get("account_key")
        container_url = (credentials.get("container_url") or "").rstrip("/")
        sas_token = credentials.get("sas_token")
        container_name = credentials.get("container_name") or ""

        # 优先遵循显式选择的鉴权模式。
        # 原因是前端界面虽然会隐藏未选中的字段，但不一定会清空它们；
        # 如果只按“哪个字段有值”来猜，可能会误用旧凭证。
        # 只有旧配置没传 auth_mode 时，才回退到字段优先级推断。
        mode = self.auth_mode
        if not mode:
            if conn_str:
                mode = "connection_string"
            elif account_name and account_key:
                mode = "account_key"
            elif container_url and sas_token:
                mode = "sas_token"

        try:
            if mode == "connection_string":
                if not conn_str:
                    raise ConnectorMissingCredentialError("Azure Blob: connection_string is required for the connection_string auth mode")
                if not container_name:
                    raise ConnectorMissingCredentialError("Azure Blob: container_name is required together with connection_string")
                svc = BlobServiceClient.from_connection_string(conn_str)
                self._container_client = svc.get_container_client(container_name)
            elif mode == "account_key":
                if not (account_name and account_key):
                    raise ConnectorMissingCredentialError("Azure Blob: account_name and account_key are required for the account_key auth mode")
                if not container_name:
                    raise ConnectorMissingCredentialError("Azure Blob: container_name is required together with account_name + account_key")
                account_url = f"https://{account_name}.{_AZURE_ENDPOINT_SUFFIX}"
                svc = BlobServiceClient(
                    account_url=account_url,
                    credential=account_key,
                )
                self._container_client = svc.get_container_client(container_name)
            elif mode == "sas_token":
                if not (container_url and sas_token):
                    raise ConnectorMissingCredentialError("Azure Blob: container_url and sas_token are required for the sas_token auth mode")
                # 与 RAGFlowAzureSasBlob 的处理保持一致，去掉前导 `?`，
                # 避免拼接出双问号导致 SAS 鉴权失效。
                normalized_sas = str(sas_token).lstrip("?")
                full_url = f"{container_url}?{normalized_sas}"
                self._container_client = ContainerClient.from_container_url(full_url)
            else:
                raise ConnectorMissingCredentialError(
                    "Azure Blob credentials are incomplete. Provide one of: (a) connection_string + container_name, (b) account_name + account_key + container_name, (c) container_url + sas_token."
                )
        except ConnectorMissingCredentialError:
            raise
        except Exception as exc:
            raise ConnectorMissingCredentialError(f"Failed to initialise Azure Blob client: {exc}") from exc

        return None

    # ------------------------------------------------------------------
    # 配置校验
    # ------------------------------------------------------------------

    def validate_connector_settings(self) -> None:
        if self._container_client is None:
            raise ConnectorMissingCredentialError("Azure Blob")

        try:
            # 通过一次轻量 API 调用同时验证容器存在性与凭证可用性。
            self._container_client.get_container_properties()
        except Exception as exc:
            msg = str(exc)
            code = getattr(getattr(exc, "error_code", None), "value", None) or getattr(exc, "error_code", "")
            if "AuthenticationFailed" in msg or "InvalidAuthenticationInfo" in msg:
                raise ConnectorMissingCredentialError(f"Azure Blob credential rejected: {msg[:300]}") from exc
            if "AuthorizationPermissionMismatch" in msg or "403" in msg:
                raise InsufficientPermissionsError(f"Azure Blob: insufficient permissions on container: {msg[:300]}") from exc
            if "ContainerNotFound" in msg or "404" in msg:
                raise ConnectorValidationError(f"Azure Blob: container not found: {msg[:300]}") from exc
            raise UnexpectedValidationError(f"Azure Blob validation failed ({code}): {msg[:300]}") from exc

    # ------------------------------------------------------------------
    # Checkpoint 辅助方法
    # ------------------------------------------------------------------

    def build_dummy_checkpoint(self) -> AzureBlobCheckpoint:
        return AzureBlobCheckpoint(has_more=True)

    def validate_checkpoint_json(self, checkpoint_json: str) -> AzureBlobCheckpoint:
        try:
            return AzureBlobCheckpoint.model_validate_json(checkpoint_json)
        except Exception:
            return self.build_dummy_checkpoint()

    # ------------------------------------------------------------------
    # 核心加载逻辑
    # ------------------------------------------------------------------

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Any:
        return self._iter_documents(since_epoch=start, until_epoch=end)

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        if not isinstance(checkpoint, AzureBlobCheckpoint):
            checkpoint = self.build_dummy_checkpoint()
        since = start if start else None
        until = end if end else None
        return self._iter_documents(checkpoint=checkpoint, since_epoch=since, until_epoch=until)

    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        return self.load_from_checkpoint(start, end, checkpoint)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """按批返回瘦文档，用于清理失效索引或权限同步。"""
        if self._container_client is None:
            raise ConnectorMissingCredentialError("Azure Blob")

        batch: list[SlimDocument] = []
        try:
            for blob_props in self._container_client.list_blobs(name_starts_with=self.prefix or None):
                name = blob_props.name
                if not _has_supported_extension(name, self.allow_images):
                    continue
                if callback:
                    callback(name, name)
                batch.append(SlimDocument(id=name))
                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []
        except Exception as exc:
            raise UnexpectedValidationError(f"Azure Blob prune listing failed: {exc}") from exc

        if batch:
            yield batch

    # ------------------------------------------------------------------
    # 内部文档迭代逻辑
    # ------------------------------------------------------------------

    def _iter_documents(
        self,
        checkpoint: AzureBlobCheckpoint | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
    ):
        from common.data_source.models import Document

        if self._container_client is None:
            raise ConnectorMissingCredentialError("Azure Blob")

        batch: list[Document] = []

        try:
            for blob_props in self._container_client.list_blobs(name_starts_with=self.prefix or None):
                name: str = blob_props.name

                if not _has_supported_extension(name, self.allow_images):
                    continue

                # Azure 会在每次写入时更新 ETag。
                # 这里把它作为文档指纹输出，方便后续把它持久化成 content_hash，
                # 从而跳过内容未变化的重复 embedding。
                current_etag = (blob_props.etag or "").strip('"')

                # 时间窗口使用“下界严格大于、上界小于等于”：
                # `since_epoch < last_modified <= until_epoch`。
                # 这样可避免边界重复抓取，也能避免运行中途新写入的数据落入时间缝隙。
                last_modified: datetime | None = blob_props.last_modified
                if last_modified:
                    ts = last_modified.timestamp()
                    if since_epoch and ts <= since_epoch:
                        continue
                    if until_epoch and ts > until_epoch:
                        continue

                # 接下来真正下载 blob 内容。
                # 如果它在“列举后、下载前”被删除，说明对象确实不存在了，可以安全跳过；
                # 但其他错误（限流、5xx、网络异常）必须中止同步，避免水位推进后永久漏数。
                try:
                    blob_client = self._container_client.get_blob_client(name)
                    data = blob_client.download_blob().readall()
                except Exception as exc:
                    if _is_blob_gone(exc):
                        logger.warning(
                            "Azure Blob: %s vanished between listing and fetch; skipping",
                            name,
                        )
                        continue
                    raise UnexpectedValidationError(f"Azure Blob: failed to download {name}: {exc}") from exc

                doc_updated_at = last_modified.astimezone(timezone.utc) if last_modified else datetime.now(timezone.utc)

                ext = _extension(name)
                doc = Document(
                    id=name,
                    source="azure_blob",
                    semantic_identifier=name,
                    extension=ext,
                    blob=data,
                    doc_updated_at=doc_updated_at,
                    size_bytes=len(data),
                    fingerprint=current_etag or None,
                    metadata={
                        "container": _container_name(self._container_client),
                        "etag": current_etag,
                        "prefix": self.prefix,
                    },
                )
                batch.append(doc)

                if len(batch) >= self.batch_size:
                    yield batch
                    batch = []
        except UnexpectedValidationError:
            raise
        except Exception as exc:
            raise UnexpectedValidationError(f"Azure Blob listing failed: {exc}") from exc

        if batch:
            yield batch

        if checkpoint is not None:
            checkpoint.has_more = False


# ----------------------------------------------------------------------
# 模块级辅助函数
# ----------------------------------------------------------------------


def _extension(name: str) -> str:
    if "." not in name:
        return ""
    return "." + name.rsplit(".", 1)[-1].lower()


def _has_supported_extension(name: str, allow_images: bool) -> bool:
    ext = _extension(name)
    if ext in _SUPPORTED_EXTENSIONS:
        return True
    if allow_images and ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}:
        return True
    return False


def _is_blob_gone(exc: Exception) -> bool:
    """判断下载失败是否因为 blob 已经不存在。

    Azure 在“刚刚列出来的 blob 随后被删除”时，通常会抛出 404 / `BlobNotFound`。
    这种情况不是数据丢失，而是对象确实已经没了，因此可以安全跳过。

    这里通过属性和字符串判断，而不是在模块加载时直接导入 Azure 异常类型。
    """
    if getattr(exc, "status_code", None) == 404:
        return True
    code = getattr(exc, "error_code", "") or ""
    if "BlobNotFound" in str(code):
        return True
    msg = str(exc)
    return "BlobNotFound" in msg or "ResourceNotFound" in msg


def _container_name(client: Any) -> str:
    """在不于模块级导入 Azure SDK 的前提下，从 `ContainerClient` 取出容器名。"""
    try:
        return client.container_name
    except AttributeError:
        return ""
