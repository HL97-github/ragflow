"""Box 数据源连接器。

【这个文件是干什么的？】
- 负责连接 Box 网盘，递归遍历指定文件夹，把文件下载为 RAGFlow 可索引的 `Document`。

【在项目中的角色】
- 它是 `common.data_source` 里的一个文件型连接器实现，给同步任务提供“全量加载”“时间窗口轮询”“瘦文档快照”三类能力。

【几个初学者需要知道的概念】
- Box 里的对象分为文件和文件夹，代码通过递归遍历整棵目录树。
- `Document` 是进入后续解析/切分/索引流水线的统一数据结构。
- `SlimDocument` 只保留 ID，常用于权限同步或清理已经失效的索引文档。
- 增量同步这里不是依赖 Box 的事件流，而是按文件时间字段做时间窗过滤。
- 鉴权依赖外部传入的 Box SDK `auth` 对象，本文件只负责消费，不负责 OAuth 流程本身。

【谁调用它？】
- 一般由数据源同步任务、连接器服务或调度器实例化后调用。

补充说明：
- 对接系统：Box 云盘。
- 数据类型：主要是 Box 文件二进制内容及其元数据。
- 鉴权方式：调用方先完成 Box 授权，再把 `auth` 传给 `BoxClient`。
- 增量同步：使用文件创建/内容创建时间，与 `start/end` 时间窗口比较。
"""

import logging
from datetime import datetime, timezone
from typing import Any, Generator

from box_sdk_gen import BoxClient
from common.data_source.config import DocumentSource, INDEX_BATCH_SIZE
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
)
from common.data_source.interfaces import LoadConnector, PollConnector, SecondsSinceUnixEpoch
from common.data_source.models import Document, GenerateDocumentsOutput, GenerateSlimDocumentOutput, SlimDocument
from common.data_source.utils import get_file_ext


class BoxConnector(LoadConnector, PollConnector):
    def __init__(self, folder_id: str, batch_size: int = INDEX_BATCH_SIZE, use_marker: bool = True) -> None:
        self.batch_size = batch_size
        self.folder_id = "0" if not folder_id else folder_id
        self.use_marker = use_marker
        self.box_client: BoxClient | None = None

    def load_credentials(self, auth: Any):
        self.box_client = BoxClient(auth=auth)
        return None

    def validate_connector_settings(self):
        if self.box_client is None:
            raise ConnectorMissingCredentialError("Box")

        try:
            self.box_client.users.get_user_me()
        except Exception as e:
            logging.exception("[Box]: Failed to validate Box credentials")
            raise ConnectorValidationError(f"Unexpected error during Box settings validation: {e}")

    def _iter_files_recursive(
        self,
        folder_id: str,
        relative_folder_path: str = "",
    ) -> Generator[tuple[Any, str], None, None]:
        if self.box_client is None:
            raise ConnectorMissingCredentialError("Box")

        result = self.box_client.folders.get_folder_items(
            folder_id=folder_id,
            limit=self.batch_size,
            usemarker=self.use_marker,
        )

        while True:
            for entry in result.entries:
                if entry.type == "file":
                    file = self.box_client.files.get_file_by_id(entry.id)
                    # 当出现重名文件时，使用相对目录路径帮助后续区分语义名称。
                    semantic_identifier = f"{relative_folder_path} / {file.name}" if relative_folder_path else file.name
                    yield file, semantic_identifier
                elif entry.type == "folder":
                    # 继续深度优先遍历子文件夹。
                    child_relative_path = f"{relative_folder_path} / {entry.name}" if relative_folder_path else entry.name
                    yield from self._iter_files_recursive(
                        folder_id=entry.id,
                        relative_folder_path=child_relative_path,
                    )

            if not result.next_marker:
                break

            result = self.box_client.folders.get_folder_items(
                folder_id=folder_id,
                limit=self.batch_size,
                marker=result.next_marker,
                usemarker=True,
            )

    def _yield_files_recursive(
        self,
        folder_id: str,
        start: SecondsSinceUnixEpoch | None,
        end: SecondsSinceUnixEpoch | None,
        relative_folder_path: str = "",
    ) -> GenerateDocumentsOutput:
        if self.box_client is None:
            raise ConnectorMissingCredentialError("Box")

        batch: list[Document] = []
        for file, semantic_identifier in self._iter_files_recursive(
            folder_id=folder_id,
            relative_folder_path=relative_folder_path,
        ):
            modified_time: SecondsSinceUnixEpoch | None = None
            raw_time = getattr(file, "created_at", None) or getattr(file, "content_created_at", None)

            if raw_time:
                modified_time = self._box_datetime_to_epoch_seconds(raw_time)
                if start is not None and modified_time <= start:
                    continue
                if end is not None and modified_time > end:
                    continue

            content_bytes = self.box_client.downloads.download_file(file.id)
            batch.append(
                Document(
                    id=f"box:{file.id}",
                    blob=content_bytes.read(),
                    source=DocumentSource.BOX,
                    semantic_identifier=semantic_identifier,
                    extension=get_file_ext(file.name),
                    doc_updated_at=modified_time,
                    size_bytes=file.size,
                    metadata=file.metadata,
                )
            )
            if len(batch) >= self.batch_size:
                yield batch
                batch = []

        if batch:
            yield batch

    def _box_datetime_to_epoch_seconds(self, dt: datetime) -> SecondsSinceUnixEpoch:
        """把 Box SDK 的时间对象转换为 Unix 时间戳秒数（UTC）。

        这里只接受 `datetime`；如果调用方传来别的类型，应当先在外层过滤掉。
        """
        if not isinstance(dt, datetime):
            raise TypeError(f"box_datetime_to_epoch_seconds expects datetime, got {type(dt)}")

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)

        return SecondsSinceUnixEpoch(int(dt.timestamp()))

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        del callback

        batch: list[SlimDocument] = []
        for file, _semantic_identifier in self._iter_files_recursive(folder_id=self.folder_id):
            batch.append(SlimDocument(id=f"box:{file.id}"))
            if len(batch) >= self.batch_size:
                yield batch
                batch = []

        if batch:
            yield batch

    def poll_source(self, start, end):
        return self._yield_files_recursive(folder_id=self.folder_id, start=start, end=end)

    def load_from_state(self):
        return self._yield_files_recursive(folder_id=self.folder_id, start=None, end=None)


# from flask import Flask, request, redirect

# from box_sdk_gen import BoxClient, BoxOAuth, OAuthConfig, GetAuthorizeUrlOptions

# app = Flask(__name__)

# AUTH = BoxOAuth(
#     OAuthConfig(client_id="8suvn9ik7qezsq2dub0ye6ubox61081z", client_secret="QScvhLgBcZrb2ck1QP1ovkutpRhI2QcN")
# )


# @app.route("/")
# def get_auth():
#     auth_url = AUTH.get_authorize_url(
#         options=GetAuthorizeUrlOptions(redirect_uri="http://localhost:4999/oauth2callback")
#     )
#     return redirect(auth_url, code=302)


# @app.route("/oauth2callback")
# def callback():
#     AUTH.get_tokens_authorization_code_grant(request.args.get("code"))
#     box = BoxConnector()
#     box.load_credentials({"auth": AUTH})

#     lst = []
#     for file in box.load_from_state():
#        for f in file:
#            lst.append(f.semantic_identifier)

#     return lst

if __name__ == "__main__":
    pass
    # app.run(port=4999)
