"""
================================================================================
Microsoft Teams 连接器。
================================================================================

【这个文件是干什么的？】
  - 对接 Microsoft Graph，抓取 Teams 频道中的帖子与回复，并转成内部文档。

【在项目中的角色】
  - 它是 Teams 数据源的适配层，负责应用级鉴权、消息遍历、轻量文档输出与基础 checkpoint。

【几个初学者需要知道的概念】
  - Graph API：微软统一 API，Teams 数据也通过它访问。
- App-only Auth：应用凭证模式，不依赖具体用户登录。
- Thread Flattening：把一个主贴及其回复拼成一份文档。

【谁调用它？】
  - 索引任务、增量同步任务、轻量文档/裁剪流程。
================================================================================
"""

import logging
from datetime import datetime, timezone
from typing import Any, Generator

import msal
from office365.graph_client import GraphClient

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
    ConnectorCheckpoint,
    ConnectorFailure,
    Document,
    DocumentFailure,
    SlimDocument,
)

_SLIM_DOC_BATCH_SIZE = 5000
GRAPH_SCOPES = ["https://graph.microsoft.com/.default"]


class TeamsCheckpoint(ConnectorCheckpoint):
    """Teams 专用的 checkpoint。"""

    todo_team_ids: list[str] | None = None


class TeamsConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """用于读取 Teams 消息和频道的连接器。"""

    def __init__(self, batch_size: int = _SLIM_DOC_BATCH_SIZE) -> None:
        self.batch_size = batch_size
        self.graph_client: GraphClient | None = None

    # -- 凭证相关 ---------------------------------------------------------

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        """用应用凭证配置 Microsoft Graph 客户端。

        这里传给 `GraphClient` 的是一个惰性取 token 的回调，
        因此在 `load_credentials` 阶段不会立刻发网络请求；第一次真正调用 API 时才取 token。
        """
        tenant_id = credentials.get("tenant_id")
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")

        if not all([tenant_id, client_id, client_secret]):
            raise ConnectorMissingCredentialError("Microsoft Teams credentials are incomplete")

        authority = f"https://login.microsoftonline.com/{tenant_id}"
        # MSAL 应用对象只创建一次，后续复用它的内存 token 缓存
        # 如果每次取 token 都重建应用对象，就享受不到缓存收益
        # 还会导致每次都向 Azure AD 发起一次新请求
        # 
        app = msal.ConfidentialClientApplication(
            client_id=client_id,
            client_credential=client_secret,
            authority=authority,
        )

        def _acquire_token() -> dict[str, Any]:
            """返回缓存中的，或新申请到的 Graph 应用级 token。"""
            token = app.acquire_token_for_client(scopes=GRAPH_SCOPES)
            if "access_token" not in token:
                detail = token.get("error_description") or token.get("error") or token
                raise ConnectorMissingCredentialError(f"Failed to acquire Microsoft Teams access token: {detail}")
            return token

        self.graph_client = GraphClient(_acquire_token)
        return None

    def validate_connector_settings(self) -> None:
        """通过列出团队列表来校验凭证是否可用。"""
        if self.graph_client is None:
            raise ConnectorMissingCredentialError("Microsoft Teams")

        try:
            self.graph_client.teams.get().execute_query()
        except ConnectorValidationError:
            raise
        except Exception as e:
            message = str(e)
            if "401" in message or "403" in message:
                raise InsufficientPermissionsError("Invalid credentials or insufficient permissions for Microsoft Teams")
            raise UnexpectedValidationError(f"Microsoft Teams validation error: {e}")

    # -- 辅助方法 -------------------------------------------------------------

    @staticmethod
    def _prop(obj: Any, name: str) -> Any:
        """按属性名读取字段；如果对象上没有，就回退到 OData `properties` 字典。"""
        value = getattr(obj, name, None)
        if value is None:
            value = getattr(obj, "properties", {}).get(name)
        return value

    @staticmethod
    def _parse_dt(value: Any) -> datetime | None:
        """把 Graph 返回的时间（ISO 字符串或 datetime）解析成带 UTC 时区的 datetime。"""
        if value is None:
            return None
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
        else:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    @classmethod
    def _message_body(cls, message: Any) -> tuple[str, str]:
        """从消息的 `ItemBody` 中提取 `(内容, 内容类型)`。"""
        body = getattr(message, "body", None)
        if body is None:
            return "", "text"
        content = getattr(body, "content", None)
        if content is None:
            content = getattr(body, "properties", {}).get("content")
        content_type = getattr(body, "contentType", None)
        if content_type is None:
            content_type = getattr(body, "properties", {}).get("contentType")
        return content or "", (content_type or "text").lower()

    def _message_to_document(
        self,
        message: Any,
        replies: list[Any],
        team_id: str,
        team_name: str,
        channel_id: str,
        channel_name: str,
    ) -> Document:
        """把一个主贴及其所有回复压平成一份 blob 文档。"""
        thread = [message, *replies]

        contents = []
        content_type = "text"
        latest = None
        for item in thread:
            text, ctype = self._message_body(item)
            if text:
                contents.append(text)
            if ctype == "html":
                content_type = "html"
            modified = self._parse_dt(self._prop(item, "lastModifiedDateTime")) or self._parse_dt(self._prop(item, "createdDateTime"))
            if modified is not None and (latest is None or modified > latest):
                latest = modified

        joined = "\n\n".join(contents)
        blob = joined.encode("utf-8")

        snippet = joined.strip().replace("\n", " ")
        if len(snippet) > 50:
            snippet = snippet[:50].rstrip() + "..."
        semantic_identifier = f"{channel_name}: {snippet}" if snippet else f"{channel_name} message"

        metadata = {"team": team_name, "channel": channel_name}
        web_url = self._prop(message, "web_url") or self._prop(message, "webUrl")
        if web_url:
            metadata["web_url"] = web_url

        return Document(
            id=f"{team_id}__{channel_id}__{message.id}",
            source="teams",
            semantic_identifier=semantic_identifier,
            extension=".html" if content_type == "html" else ".txt",
            blob=blob,
            size_bytes=len(blob),
            doc_updated_at=latest or datetime.now(timezone.utc),
            metadata=metadata,
        )

    def _iter_channel_messages(self):
        """依次产出 `(team_id, team_name, channel_id, channel_name, message)` 元组。

        这里对每一层集合都使用 `get_all()`，这样才能跟随 Microsoft Graph 的
        `@odata.nextLink` 把所有分页结果取全；如果只用 `get().execute_query()`，
        在租户规模较大时通常只会拿到第一页。
        """
        teams = self.graph_client.teams.get_all().execute_query()
        for team in teams:
            team_id = str(team.id)
            team_name = self._prop(team, "displayName") or team_id
            channels = team.channels.get_all().execute_query()
            for channel in channels:
                channel_id = str(channel.id)
                channel_name = self._prop(channel, "displayName") or channel_id
                messages = channel.messages.get_all().execute_query()
                for message in messages:
                    yield team_id, team_name, channel_id, channel_name, message

    def _generate_documents(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
    ) -> Generator[Document | ConnectorFailure, None, None]:
        """对时间窗口内的每条频道主贴产出一个文档；出错时产出对应失败对象。"""
        if self.graph_client is None:
            raise ConnectorMissingCredentialError("Microsoft Teams")

        for team_id, team_name, channel_id, channel_name, message in self._iter_channel_messages():
            try:
                modified = self._parse_dt(self._prop(message, "lastModifiedDateTime")) or self._parse_dt(self._prop(message, "createdDateTime"))
                if modified is not None:
                    ts = modified.timestamp()
                    # `start` 是排他的下界；全量重建时通常传入 0
                    if not (start < ts <= end):
                        continue

                replies = list(message.replies.get_all().execute_query())
                yield self._message_to_document(message, replies, team_id, team_name, channel_id, channel_name)
            except Exception as e:
                logging.exception("Microsoft Teams failed to process message")
                yield ConnectorFailure(
                    failed_document=DocumentFailure(
                        document_id=str(getattr(message, "id", "unknown")),
                        document_link=self._prop(message, "web_url") or "",
                    ),
                    failure_message=str(e),
                    exception=e,
                )

    # -- 断点续传接口实现 ------------------------------------

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """为每条频道主贴（连同回复）产出一个文档，然后结束。

        当前实现会一次性遍历所有 team/channel，因此返回的 checkpoint
        总是 `has_more=False`。
        """
        yield from self._generate_documents(start, end)
        return TeamsCheckpoint(has_more=False)

    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """带权限同步语义的变体。

        目前 Teams 的 ACL 还没有真正映射并持久化到 `ExternalAccess`，
        所以这里暂时和 `load_from_checkpoint` 返回相同内容。
        """
        return self.load_from_checkpoint(start, end, checkpoint)

    def build_dummy_checkpoint(self) -> ConnectorCheckpoint:
        return TeamsCheckpoint(has_more=True)

    def validate_checkpoint_json(self, checkpoint_json: str) -> ConnectorCheckpoint:
        return TeamsCheckpoint(has_more=True)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """按批次产出轻量文档（仅 ID），供裁剪或权限同步使用。"""
        if self.graph_client is None:
            raise ConnectorMissingCredentialError("Microsoft Teams")

        batch: list[SlimDocument] = []
        for team_id, _team_name, channel_id, _channel_name, message in self._iter_channel_messages():
            batch.append(SlimDocument(id=f"{team_id}__{channel_id}__{message.id}"))
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
