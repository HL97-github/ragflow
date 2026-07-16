"""Outlook / Microsoft 365 邮件数据源连接器。

【这个文件是干什么的？】
- 负责通过 Microsoft Graph 读取 Outlook / Microsoft 365 邮箱中的邮件，并把邮件消息转换成 RAGFlow 可索引的文档。

【在项目中的角色】
- 它是一个带 checkpoint 的邮件类连接器，核心能力是按用户邮箱保存 delta link，让后续同步只抓取变化消息。

【几个初学者需要知道的概念】
- Outlook 邮件增量同步依赖 Graph 的 message delta API，而不是单纯按时间全量扫描。
- 如果没有显式指定 `user_ids`，连接器会先枚举租户用户，再逐个邮箱同步。
- `folder` 默认是 `inbox`，也可以换成别的邮件文件夹。
- 邮件正文可能是 HTML，这里会做一个轻量的 HTML 转纯文本处理。
- 瘦文档快照同样走 delta 列表接口，用于清理索引或权限同步。

【谁调用它？】
- 一般由带 checkpoint 的同步任务、权限同步流程和连接器服务调用。

补充说明：
- 对接系统：Outlook / Microsoft 365 / Exchange Online。
- 数据类型：邮件消息、收发件人、正文、会话等元数据。
- 鉴权方式：Azure AD 应用的 client credentials。
- 增量同步：依赖每个邮箱的 `@odata.deltaLink`。
"""

import logging
from datetime import datetime, timezone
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
from common.data_source.models import (
    BasicExpertInfo,
    ConnectorCheckpoint,
    Document,
    SlimDocument,
)

logger = logging.getLogger(__name__)

_GRAPH_BASE = "https://graph.microsoft.com/v1.0"
_GRAPH_SCOPE = ["https://graph.microsoft.com/.default"]

# 默认同步 `inbox`；它是 Graph 里的已知文件夹标识。
_DEFAULT_FOLDER = "inbox"


def _redact(value: str | None) -> str:
    """返回适合日志输出的脱敏标识。

    这样即使日志里出现错误堆栈，也不会把完整邮箱地址或对象 ID 直接泄露出来。
    对邮箱地址会保留本地部分前两位；对非邮箱值则保留前四位，便于排查。
    """
    if not value:
        return "<empty>"
    if "@" in value:
        local, _, domain = value.partition("@")
        if len(local) <= 2:
            local_mask = local
        else:
            local_mask = local[:2] + "***"
        return f"{local_mask}@***"
    return f"{value[:4]}***" if len(value) > 4 else "***"


class OutlookCheckpoint(ConnectorCheckpoint):
    """Outlook 专用 checkpoint，按用户邮箱保存 delta link。"""

    delta_links: dict[str, str] | None = None


def _strip_html(html: str) -> str:
    """一个轻量的 HTML 转文本兜底实现，避免仅为此引入 BeautifulSoup。"""
    if not html:
        return ""
    text = html
    # 先粗略移除 script/style 块，避免把脚本或样式文本带入正文。
    for tag in ("script", "style"):
        while True:
            start = text.lower().find(f"<{tag}")
            if start == -1:
                break
            end = text.lower().find(f"</{tag}>", start)
            if end == -1:
                text = text[:start]
                break
            text = text[:start] + text[end + len(tag) + 3 :]
    # 再把剩余 HTML 标签整体剥离。
    out: list[str] = []
    in_tag = False
    for ch in text:
        if ch == "<":
            in_tag = True
            continue
        if ch == ">":
            in_tag = False
            continue
        if not in_tag:
            out.append(ch)
    return "".join(out).strip()


class OutlookConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """Outlook / Microsoft 365 邮件连接器。

    通过 Microsoft Graph 的
    `/users/{id}/mailFolders/{folder}/messages/delta`
    接口获取变化消息，并为每个邮箱持久化 delta link，从而只同步新增或变更的邮件。

    需要的 Azure AD 应用权限：
      - `Mail.Read`
      - `User.Read.All`（仅当未显式传 `user_ids`、需要自动枚举邮箱时才需要）
    """

    def __init__(
        self,
        batch_size: int = INDEX_BATCH_SIZE,
        folder: str = _DEFAULT_FOLDER,
        user_ids: list[str] | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.folder = folder or _DEFAULT_FOLDER
        # 可选：把同步范围限制在指定 UPN / object ID 的邮箱集合内。
        self.user_ids = user_ids or []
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
            raise ConnectorMissingCredentialError("Outlook credentials are incomplete (tenant_id, client_id, client_secret required)")

        self._tenant_id = tenant_id

        app = msal.ConfidentialClientApplication(
            client_id=client_id,
            client_credential=client_secret,
            authority=f"https://login.microsoftonline.com/{tenant_id}",
        )
        result = app.acquire_token_for_client(scopes=_GRAPH_SCOPE)

        if "access_token" not in result:
            error = result.get("error_description", result.get("error", "unknown"))
            raise ConnectorMissingCredentialError(f"Failed to acquire Outlook access token: {error}")

        self._access_token = result["access_token"]
        return None

    # ------------------------------------------------------------------
    # 配置校验
    # ------------------------------------------------------------------

    def validate_connector_settings(self) -> None:
        if not self._access_token:
            raise ConnectorMissingCredentialError("Outlook")

        # 探测请求：要么读取一个用户，要么校验显式指定的邮箱是否存在。
        probe_url = f"{_GRAPH_BASE}/users/{self.user_ids[0]}" if self.user_ids else f"{_GRAPH_BASE}/users?$top=1"
        resp = self._get(probe_url)

        if resp.status_code == 401:
            raise ConnectorMissingCredentialError("Outlook access token is invalid or expired.")
        if resp.status_code == 403:
            raise InsufficientPermissionsError("The service principal lacks the 'Mail.Read' (and possibly 'User.Read.All') permission required by the Outlook connector.")
        if resp.status_code == 404 and self.user_ids:
            raise ConnectorValidationError(f"Configured Outlook mailbox '{self.user_ids[0]}' does not exist in this tenant.")
        if not resp.ok:
            raise UnexpectedValidationError(f"Outlook validation failed (HTTP {resp.status_code}): {resp.text[:200]}")

    # ------------------------------------------------------------------
    # Checkpoint 辅助方法
    # ------------------------------------------------------------------

    def build_dummy_checkpoint(self) -> OutlookCheckpoint:
        return OutlookCheckpoint(has_more=True, delta_links={})

    def validate_checkpoint_json(self, checkpoint_json: str) -> OutlookCheckpoint:
        try:
            return OutlookCheckpoint.model_validate_json(checkpoint_json)
        except Exception:
            return self.build_dummy_checkpoint()

    # ------------------------------------------------------------------
    # 核心加载逻辑
    # ------------------------------------------------------------------

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Any:
        """返回在 `start` 之后接收的邮件消息。

        这是给偏好时间窗口接口的调用方使用的外观方法；
        内部仍复用与 `load_from_checkpoint` 相同的 delta 遍历逻辑。
        """
        return self._iter_documents(since_epoch=start)

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        """从 checkpoint 的 `delta_links` 续跑，并叠加 `start` 下界。

        `delta_links` 保存的是每个邮箱上一次同步得到的 `@odata.deltaLink`。
        有了它，下一轮就不必再从邮箱根部重新扫描，这也是增量同步高效的关键。

        同时仍保留 `receivedDateTime` 的时间下界过滤，确保即便暂时没有持久化的
        delta link，也不需要重扫全部历史邮件。
        """
        if not isinstance(checkpoint, OutlookCheckpoint):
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

        调用方既会执行 `file_list.extend(batch)`，也会在后续读取每个对象的 `.id`，
        所以这里必须返回 `list[SlimDocument]`。
        """
        if not self._access_token:
            raise ConnectorMissingCredentialError("Outlook")

        batch: list[SlimDocument] = []
        for user_id in self._list_user_ids():
            url: str | None = self._delta_url(user_id)
            while url:
                data = self._get_json(url, context=f"prune user={_redact(user_id)}")
                for msg in data.get("value", []):
                    if msg.get("@removed"):
                        continue
                    msg_id = msg.get("id")
                    if not msg_id:
                        continue
                    if callback:
                        callback(msg_id, msg.get("subject", ""))
                    batch.append(SlimDocument(id=msg_id))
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

        遇到非 2xx 状态码时直接抛错，避免把 429/5xx 错误误当成空页，
        从而错误推进 checkpoint。
        """
        resp = self._get(url)
        if not resp.ok:
            body_snippet = resp.text[:200] if resp.text else ""
            logger.error(
                "Outlook Graph request failed (%s): HTTP %s body=%s",
                context,
                resp.status_code,
                body_snippet,
            )
            raise UnexpectedValidationError(f"Outlook Graph request failed ({context}): HTTP {resp.status_code} {body_snippet}")
        try:
            return resp.json()
        except ValueError as exc:
            raise UnexpectedValidationError(f"Outlook Graph response is not JSON ({context}): {exc}")

    def _list_user_ids(self) -> list[str]:
        """返回需要同步的邮箱标识列表。"""
        if self.user_ids:
            return list(self.user_ids)

        ids: list[str] = []
        url: str | None = f"{_GRAPH_BASE}/users?$select=id,userPrincipalName,mail"
        while url:
            data = self._get_json(url, context="list users")
            for user in data.get("value", []):
                # 没有实际邮箱的用户无需进入邮件同步。
                if user.get("mail") or user.get("userPrincipalName"):
                    ids.append(user["id"])
            url = data.get("@odata.nextLink")
        return ids

    def _delta_url(self, user_id: str, delta_link: str | None = None) -> str:
        if delta_link:
            return delta_link
        return f"{_GRAPH_BASE}/users/{user_id}/mailFolders/{self.folder}/messages/delta"

    def _message_to_document(self, msg: dict[str, Any], user_id: str) -> Document | None:
        subject: str = msg.get("subject") or "(no subject)"

        body_obj = msg.get("body") or {}
        body_content_type: str = body_obj.get("contentType", "text").lower()
        body_content: str = body_obj.get("content") or ""
        if body_content_type == "html":
            body_text = _strip_html(body_content)
        else:
            body_text = body_content

        received_str: str = msg.get("receivedDateTime") or ""
        received_dt: datetime | None = None
        if received_str:
            try:
                received_dt = datetime.fromisoformat(received_str.replace("Z", "+00:00"))
            except ValueError:
                pass

        from_addr = msg.get("from", {}).get("emailAddress", {}) if msg.get("from") else {}
        to_recipients: list[str] = [r.get("emailAddress", {}).get("address", "") for r in (msg.get("toRecipients") or []) if r.get("emailAddress", {}).get("address")]
        cc_recipients: list[str] = [r.get("emailAddress", {}).get("address", "") for r in (msg.get("ccRecipients") or []) if r.get("emailAddress", {}).get("address")]

        header_lines = [
            f"From: {from_addr.get('name', '')} <{from_addr.get('address', '')}>",
            f"To: {', '.join(to_recipients)}",
        ]
        if cc_recipients:
            header_lines.append(f"Cc: {', '.join(cc_recipients)}")
        header_lines.append(f"Subject: {subject}")

        section_text = "\n".join(header_lines) + "\n\n" + body_text

        primary_owners: list[BasicExpertInfo] = []
        if from_addr.get("address"):
            primary_owners.append(
                BasicExpertInfo(
                    email=from_addr["address"],
                    display_name=from_addr.get("name") or None,
                )
            )

        blob = section_text.encode("utf-8")
        return Document(
            id=msg["id"],
            source="outlook",
            semantic_identifier=subject,
            extension=".html" if body_content_type == "html" else ".txt",
            blob=blob,
            doc_updated_at=received_dt or datetime.now(timezone.utc),
            size_bytes=len(blob),
            primary_owners=primary_owners or None,
            metadata={
                "user_id": user_id,
                "folder": self.folder,
                "from": from_addr.get("address", ""),
                "to": ",".join(to_recipients),
                "cc": ",".join(cc_recipients),
                "has_attachments": str(bool(msg.get("hasAttachments"))),
                "conversation_id": msg.get("conversationId", ""),
                "web_link": msg.get("webLink", ""),
            },
        )

    def _iter_documents(
        self,
        checkpoint: OutlookCheckpoint | None = None,
        since_epoch: float | None = None,
    ):
        """按批产出 `Document` 对象。"""
        delta_links: dict[str, str] = {}
        if checkpoint and checkpoint.delta_links:
            delta_links = dict(checkpoint.delta_links)

        batch: list[Document] = []

        for user_id in self._list_user_ids():
            start_url = self._delta_url(user_id, delta_links.get(user_id))
            url: str | None = start_url
            next_delta: str | None = None

            while url:
                data = self._get_json(url, context=f"delta user={_redact(user_id)}")

                for msg in data.get("value", []):
                    # delta 语义下会显式返回删除标记，这里只保留仍存在的消息。
                    if msg.get("@removed"):
                        continue

                    received_str = msg.get("receivedDateTime") or ""
                    received_ts: float | None = None
                    if received_str:
                        try:
                            received_ts = datetime.fromisoformat(received_str.replace("Z", "+00:00")).timestamp()
                        except ValueError:
                            pass

                    if since_epoch and received_ts and received_ts < since_epoch:
                        continue

                    doc = self._message_to_document(msg, user_id)
                    if doc is None:
                        continue
                    if doc.doc_updated_at is None:
                        doc.doc_updated_at = datetime.now(timezone.utc)
                    batch.append(doc)
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []

                next_delta = data.get("@odata.deltaLink")
                url = data.get("@odata.nextLink")

            if next_delta:
                delta_links[user_id] = next_delta

        if batch:
            yield batch

        if checkpoint is not None:
            checkpoint.delta_links = delta_links
            checkpoint.has_more = False
