"""OneDrive 数据源连接器。

【这个文件是干什么的？】
- 负责通过 Microsoft Graph 读取 OneDrive / OneDrive for Business 中的文件变化，并把可索引文件转换为同步流水线可消费的数据。

【在项目中的角色】
- 它是带 checkpoint 的文件型连接器，核心价值是保存每个 drive 的 delta link，让后续增量同步只拉取变化项。

【几个初学者需要知道的概念】
- Microsoft Graph 的 delta query 会返回 `@odata.nextLink` 和 `@odata.deltaLink`。
- `nextLink` 表示“这一轮还有下一页”，`deltaLink` 表示“下一次同步从这里续传”。
- 一个租户里可能有多个 drive，所以 checkpoint 要按 drive 维度保存。
- 这里主要面向文件元数据与增量扫描；当前 `Document.blob` 为空字节，重点在变化发现而非立即下载内容。
- 只处理一组受支持的办公文档/文本扩展名。

【谁调用它？】
- 一般由带 checkpoint 的同步任务、权限同步流程或清理流程调用。

补充说明：
- 对接系统：Microsoft OneDrive / OneDrive for Business。
- 数据类型：Graph 返回的 drive item 文件元数据。
- 鉴权方式：Azure AD 应用的 client credentials（`tenant_id/client_id/client_secret`）。
- 增量同步：依赖 Microsoft Graph delta query + 每个 drive 的 `deltaLink`。
"""

import logging
from typing import Any, Generator

import msal
import requests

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

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_GRAPH_SCOPE = ["https://graph.microsoft.com/.default"]

# 仅处理当前接入链路支持解析的扩展名。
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
}


def _normalize_folder_path(folder_path: str | None) -> str | None:
    """规范化 Graph 路径寻址片段，供 `root:{path}:/delta` 使用。"""
    if folder_path is None:
        return None
    path = folder_path.strip()
    if not path:
        return None
    segments = [segment for segment in path.split("/") if segment]
    if ".." in segments:
        raise ConnectorValidationError("folder_path must not contain '..' segments.")
    if not segments:
        return None
    return "/" + "/".join(segments)


class OneDriveCheckpoint(ConnectorCheckpoint):
    """OneDrive 专用 checkpoint，按 drive 记录 delta link。"""

    delta_links: dict[str, str] | None = None


class OneDriveConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """OneDrive / OneDrive for Business 连接器。

    借助 Microsoft Graph 的 delta query，只拉取发生变化的条目。
    需要 Azure AD 应用具备 `Files.Read.All` 应用权限。
    """

    def __init__(
        self,
        batch_size: int = INDEX_BATCH_SIZE,
        folder_path: str | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.folder_path = _normalize_folder_path(folder_path)
        self._access_token: str | None = None
        self._tenant_id: str | None = None

    # ------------------------------------------------------------------
    # 鉴权
    # ------------------------------------------------------------------

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        tenant_id = credentials.get("tenant_id")
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")

        if not all([tenant_id, client_id, client_secret]):
            raise ConnectorMissingCredentialError("OneDrive credentials are incomplete (tenant_id, client_id, client_secret required)")

        self._tenant_id = tenant_id

        app = msal.ConfidentialClientApplication(
            client_id=client_id,
            client_credential=client_secret,
            authority=f"https://login.microsoftonline.com/{tenant_id}",
        )
        result = app.acquire_token_for_client(scopes=_GRAPH_SCOPE)

        if "access_token" not in result:
            error = result.get("error_description", result.get("error", "unknown"))
            raise ConnectorMissingCredentialError(f"Failed to acquire OneDrive access token: {error}")

        self._access_token = result["access_token"]
        return None

    # ------------------------------------------------------------------
    # 配置校验
    # ------------------------------------------------------------------

    def validate_connector_settings(self) -> None:
        if not self._access_token:
            raise ConnectorMissingCredentialError("OneDrive")

        # 探测请求：读取租户中的 drive 首页。
        # 这里能验证 token 是否有效，以及是否具备 Files.Read.All 权限。
        resp = self._get(f"{_GRAPH_BASE}/drives?$top=1")
        if resp.status_code == 401:
            raise ConnectorMissingCredentialError("OneDrive access token is invalid or expired.")
        if resp.status_code == 403:
            raise InsufficientPermissionsError("The service principal lacks the 'Files.Read.All' permission required by the OneDrive connector.")
        if not resp.ok:
            raise UnexpectedValidationError(f"OneDrive validation failed (HTTP {resp.status_code}): {resp.text[:200]}")

        data = resp.json()
        if "value" not in data:
            raise ConnectorValidationError("Unexpected response format from Microsoft Graph /drives.")

    # ------------------------------------------------------------------
    # Checkpoint 辅助方法
    # ------------------------------------------------------------------

    def build_dummy_checkpoint(self) -> OneDriveCheckpoint:
        return OneDriveCheckpoint(has_more=True, delta_links={})

    def validate_checkpoint_json(self, checkpoint_json: str) -> OneDriveCheckpoint:
        try:
            return OneDriveCheckpoint.model_validate_json(checkpoint_json)
        except Exception:
            return self.build_dummy_checkpoint()

    # ------------------------------------------------------------------
    # 核心加载逻辑
    # ------------------------------------------------------------------

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Any:
        """返回在 `start` 之后更新的文档。

        这是给偏好“时间窗口接口”的调用方使用的外观方法；
        内部仍复用与 `load_from_checkpoint` 相同的 delta 遍历逻辑，
        再按 `lastModifiedDateTime` 做窗口过滤。
        """
        return self._iter_documents(since_epoch=start)

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        """从 checkpoint 的 `delta_links` 续跑，并叠加 `start` 下界过滤。

        `delta_links` 里保存的是每个 drive 上一次同步得到的
        `@odata.deltaLink`。有了它，下一轮就不必重新从 drive 根目录全量爬取，
        这正是增量同步成本低的关键。

        同时仍保留 `start_time` 的过滤能力，这样即使调用方暂时还没有持久化
        delta link，也不必重复处理整个盘里的历史文件。
        """
        if not isinstance(checkpoint, OneDriveCheckpoint):
            checkpoint = self.build_dummy_checkpoint()
        since = start if start else None
        return self._iter_documents(checkpoint=checkpoint, since_epoch=since)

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
        """按批返回瘦文档，用于清理失效索引或权限同步。

        调用方既会对每一批执行 `list.extend(batch)`，也会在后续读取每个对象的
        `.id`。因此这里必须返回 `list[SlimDocument]`，而不是普通字典列表。
        """
        if not self._access_token:
            raise ConnectorMissingCredentialError("OneDrive")

        batch: list[SlimDocument] = []
        for drive_id in self._list_drive_ids():
            url: str | None = self._delta_url(drive_id)
            while url:
                data = self._get_json(url, context=f"prune drive={drive_id}")
                for item in data.get("value", []):
                    if "file" not in item or item.get("deleted"):
                        continue
                    item_id = item.get("id")
                    if not item_id:
                        continue
                    if callback:
                        callback(item_id, item.get("name", ""))
                    batch.append(SlimDocument(id=item_id))
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
                url = data.get("@odata.nextLink")
        if batch:
            yield batch

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _get(self, url: str) -> requests.Response:
        return requests.get(
            url,
            headers={"Authorization": f"Bearer {self._access_token}"},
            timeout=60,
        )

    def _get_json(self, url: str, *, context: str) -> dict:
        """请求 `url` 并解析 JSON。

        遇到非 2xx 状态码时直接抛错，避免调用方把 429/5xx 误当成“空页”，
        从而错误推进 checkpoint，造成数据缺失。
        """
        resp = self._get(url)
        if not resp.ok:
            body_snippet = resp.text[:200] if resp.text else ""
            logger.error(
                "OneDrive Graph request failed (%s): HTTP %s url=%s body=%s",
                context,
                resp.status_code,
                url,
                body_snippet,
            )
            raise UnexpectedValidationError(f"OneDrive Graph request failed ({context}): HTTP {resp.status_code} {body_snippet}")
        try:
            return resp.json()
        except ValueError as exc:
            raise UnexpectedValidationError(f"OneDrive Graph response is not JSON ({context}): {exc}")

    def _list_drive_ids(self) -> list[str]:
        """返回当前服务主体可见的全部 drive ID。"""
        ids: list[str] = []
        url: str | None = f"{_GRAPH_BASE}/drives"
        while url:
            data = self._get_json(url, context="list drives")
            ids.extend(d["id"] for d in data.get("value", []) if d.get("id"))
            url = data.get("@odata.nextLink")
        return ids

    def _delta_url(self, drive_id: str, delta_link: str | None = None) -> str:
        if delta_link:
            return delta_link
        base = f"{_GRAPH_BASE}/drives/{drive_id}/root/delta"
        if self.folder_path:
            # 如果配置了子目录，则把增量范围限制在该目录下，而不是整盘。
            base = f"{_GRAPH_BASE}/drives/{drive_id}/root:{self.folder_path}:/delta"
        return base

    def _iter_documents(
        self,
        checkpoint: OneDriveCheckpoint | None = None,
        since_epoch: float | None = None,
    ):
        """按批产出 `Document`。

        底层依赖 Graph delta query。有 checkpoint 时优先使用其中的 delta link；
        没有时则从头执行一次全量遍历。
        """
        from datetime import datetime, timezone

        from common.data_source.models import Document

        delta_links: dict[str, str] = {}
        if checkpoint and checkpoint.delta_links:
            delta_links = dict(checkpoint.delta_links)

        batch: list[Document] = []

        for drive_id in self._list_drive_ids():
            start_url = self._delta_url(drive_id, delta_links.get(drive_id))
            url: str | None = start_url
            next_delta: str | None = None

            while url:
                data = self._get_json(url, context=f"delta drive={drive_id}")

                for item in data.get("value", []):
                    # delta 返回的既可能是文件，也可能是文件夹或删除标记，这里只保留实际文件。
                    if "file" not in item or item.get("deleted"):
                        continue

                    name: str = item.get("name", "")
                    ext = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
                    if ext not in _SUPPORTED_EXTENSIONS:
                        continue

                    modified_str: str = item.get("lastModifiedDateTime", "")
                    modified_ts: float | None = None
                    if modified_str:
                        try:
                            dt = datetime.fromisoformat(modified_str.replace("Z", "+00:00"))
                            modified_ts = dt.timestamp()
                        except ValueError:
                            pass

                    # `poll_source` 模式下，需要把时间窗之外的项目过滤掉。
                    if since_epoch and modified_ts and modified_ts < since_epoch:
                        continue

                    doc_updated_at = datetime.fromtimestamp(modified_ts, tz=timezone.utc) if modified_ts else datetime.now(timezone.utc)
                    doc = Document(
                        id=item["id"],
                        source="onedrive",
                        semantic_identifier=name,
                        extension=ext,
                        blob=b"",
                        doc_updated_at=doc_updated_at,
                        size_bytes=int(item.get("size", 0) or 0),
                        metadata={
                            "drive_id": drive_id,
                            "web_url": item.get("webUrl", ""),
                            "created_by": (item.get("createdBy", {}).get("user", {}).get("displayName", "")),
                        },
                    )
                    batch.append(doc)
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []

                next_delta = data.get("@odata.deltaLink")
                url = data.get("@odata.nextLink")

            if next_delta:
                delta_links[drive_id] = next_delta

        if batch:
            yield batch

        # 当前轮所有 drive 的最新 delta link 会写回 checkpoint，供下次增量同步复用。
        if checkpoint is not None:
            checkpoint.delta_links = delta_links
            checkpoint.has_more = False
