"""WebDAV 数据源连接器。

【这个文件是干什么的？】
- 负责连接任意支持 WebDAV 协议的文件服务器，递归列目录、下载文件，并转换为 RAGFlow 使用的 `Document`。

【在项目中的角色】
- 它是一个典型的文件型连接器，支持全量加载、按修改时间轮询、以及瘦文档快照，适合 NAS、网盘、协作文件库等通用 WebDAV 场景。

【几个初学者需要知道的概念】
- WebDAV 是建立在 HTTP 之上的文件访问协议，目录遍历通常依赖 `PROPFIND`。
- 不同 WebDAV 服务端返回的文件大小字段名字可能不同，所以代码会兼容 `size`、`content_length`、`getcontentlength`。
- 连接器可以按扩展名过滤文件，还会根据 `size_threshold` 跳过过大文件。
- 如果文件重名，`semantic_identifier` 会使用相对路径帮助区分。
- 增量同步依赖文件的 `modified` 时间，而不是服务器事件通知。

【谁调用它？】
- 一般由同步任务、权限同步/清理流程或连接器服务调用。

补充说明：
- 对接系统：任意兼容 WebDAV 的文件服务器。
- 数据类型：远端文件内容、路径、大小、修改时间等元数据。
- 鉴权方式：用户名 + 密码。
- 增量同步：比较 `modified` 时间与 `start/end` 时间窗口。
"""

import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from webdav4.client import Client as WebDAVClient

from common.data_source.utils import (
    get_file_ext,
    is_accepted_file_ext,
)
from common.data_source.config import DocumentSource, INDEX_BATCH_SIZE, BLOB_STORAGE_SIZE_THRESHOLD
from common.data_source.exceptions import ConnectorMissingCredentialError, ConnectorValidationError, CredentialExpiredError, InsufficientPermissionsError
from common.data_source.interfaces import LoadConnector, OnyxExtensionType, PollConnector, SlimConnectorWithPermSync
from common.data_source.models import Document, GenerateDocumentsOutput, GenerateSlimDocumentOutput, SecondsSinceUnixEpoch, SlimDocument


class WebDAVConnector(LoadConnector, PollConnector, SlimConnectorWithPermSync):
    """用于从 WebDAV 服务器同步文件的连接器。"""

    def __init__(
        self,
        base_url: str,
        remote_path: str = "/",
        batch_size: int = INDEX_BATCH_SIZE,
    ) -> None:
        """初始化 WebDAV 连接器。

        参数：
            base_url: WebDAV 服务根地址，例如 `https://webdav.example.com`
            remote_path: 需要同步的远端目录，默认是根目录 `/`
            batch_size: 每批产出的文档数量
        """
        self.base_url = base_url.rstrip("/")
        if not remote_path:
            remote_path = "/"
        if not remote_path.startswith("/"):
            remote_path = f"/{remote_path}"
        if remote_path.endswith("/") and remote_path != "/":
            remote_path = remote_path.rstrip("/")
        self.remote_path = remote_path
        self.batch_size = batch_size
        self.client: Optional[WebDAVClient] = None
        self._allow_images: bool | None = None
        self.size_threshold: int | None = BLOB_STORAGE_SIZE_THRESHOLD

    def _build_extension_type(self) -> OnyxExtensionType:
        extension_type = OnyxExtensionType.Plain | OnyxExtensionType.Document
        if bool(self._allow_images):
            extension_type |= OnyxExtensionType.Multimedia
        return extension_type

    def _is_supported_file(self, file_name: str) -> bool:
        file_ext = get_file_ext(file_name)
        return is_accepted_file_ext(file_ext, self._build_extension_type())

    @staticmethod
    def _coerce_size_bytes(size_bytes: Any) -> int | None:
        if isinstance(size_bytes, bool):
            return None
        if isinstance(size_bytes, int):
            return size_bytes if size_bytes >= 0 else None
        if isinstance(size_bytes, str):
            size_text = size_bytes.strip()
            if not size_text or len(size_text) > 20 or not size_text.isdecimal():
                return None
            parsed_size = int(size_text)
            return parsed_size if parsed_size >= 0 else None
        return None

    @classmethod
    def _get_size_bytes(cls, file_info: dict[str, Any]) -> int | None:
        # `webdav4` 的 `Client.ls(detail=True)` 通常会把大小放在 `content_length`
        # 字段里（见 `webdav4.multistatus.Response.as_dict`）；但其他服务端、库实现，
        # 甚至 `webdav4` 的 fsspec 包装层，也可能使用 `size` 或原始的
        # `getcontentlength` 属性。这里逐个尝试，避免大小保护逻辑被悄悄绕过。
        for key in ("size", "content_length", "getcontentlength"):
            if key not in file_info:
                continue
            size_bytes = cls._coerce_size_bytes(file_info[key])
            if size_bytes is not None:
                return size_bytes
        return None

    @staticmethod
    def _get_log_file_identifier(file_info: dict[str, Any], fallback_path: str) -> str:
        raw_identifier = str(file_info.get("name") or file_info.get("href") or fallback_path)
        try:
            parsed_identifier = urlsplit(raw_identifier)
            identifier_path = parsed_identifier.path if parsed_identifier.scheme else raw_identifier
        except ValueError:
            identifier_path = fallback_path if "://" not in fallback_path else ""
        identifier_path = identifier_path.split("?", 1)[0].split("#", 1)[0]
        fallback_identifier = "" if "://" in fallback_path else os.path.basename(fallback_path.rstrip("/"))
        identifier = os.path.basename(identifier_path.rstrip("/")) or fallback_identifier or "<unknown>"
        return identifier.encode("unicode_escape").decode("ascii")

    def set_allow_images(self, allow_images: bool) -> None:
        """设置是否把图片也纳入处理范围。"""
        logging.info(f"Setting allow_images to {allow_images}.")
        self._allow_images = allow_images

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        """加载凭证并初始化 WebDAV 客户端。

        参数：
            credentials: 包含 `username` 和 `password` 的字典

        返回：
            `None`

        异常：
            `ConnectorMissingCredentialError`: 缺少必要凭证时抛出
        """
        logging.debug(f"Loading credentials for WebDAV server {self.base_url}")

        username = credentials.get("username")
        password = credentials.get("password")

        if not username or not password:
            raise ConnectorMissingCredentialError("WebDAV requires 'username' and 'password' credentials")

        try:
            # 这里只创建客户端对象，真正的目录访问会在后续列表/下载时发生。
            self.client = WebDAVClient(base_url=self.base_url, auth=(username, password))
        except Exception as e:
            logging.error(f"Failed to connect to WebDAV server: {e}")
            raise ConnectorMissingCredentialError(f"Failed to authenticate with WebDAV server: {e}")

        return None

    def _list_files_recursive(
        self,
        path: str,
        start: datetime,
        end: datetime,
        *,
        filter_by_mtime: bool = True,
    ) -> list[tuple[str, dict]]:
        """递归列出指定路径下的所有文件。

        参数：
            path: 要遍历的远端路径
            start: 过滤起始时间；`filter_by_mtime=False` 时忽略
            end: 过滤结束时间；`filter_by_mtime=False` 时忽略
            filter_by_mtime: 为 False 时不过滤修改时间，直接返回所有受支持文件

        返回：
            `(file_path, file_info)` 元组列表
        """
        if self.client is None:
            raise ConnectorMissingCredentialError("WebDAV client not initialized")

        files = []

        try:
            logging.debug(f"Listing directory: {path}")
            for item in self.client.ls(path, detail=True):
                item_path = item["name"]

                if item_path == path or item_path == path + "/":
                    continue

                logging.debug(f"Found item: {item_path}, type: {item.get('type')}")

                if item.get("type") == "directory":
                    try:
                        files.extend(
                            self._list_files_recursive(
                                item_path,
                                start,
                                end,
                                filter_by_mtime=filter_by_mtime,
                            )
                        )
                    except Exception as e:
                        logging.error(f"Error recursing into directory {item_path}: {e}")
                        continue
                else:
                    try:
                        file_name = os.path.basename(item_path)
                        if not self._is_supported_file(file_name):
                            logging.debug(f"Skipping file {item_path} due to unsupported extension.")
                            continue

                        modified_time = item.get("modified")
                        if modified_time:
                            if isinstance(modified_time, datetime):
                                modified = modified_time
                                if modified.tzinfo is None:
                                    modified = modified.replace(tzinfo=timezone.utc)
                            elif isinstance(modified_time, str):
                                try:
                                    modified = datetime.strptime(modified_time, "%a, %d %b %Y %H:%M:%S %Z")
                                    modified = modified.replace(tzinfo=timezone.utc)
                                except (ValueError, TypeError):
                                    try:
                                        modified = datetime.fromisoformat(modified_time.replace("Z", "+00:00"))
                                    except (ValueError, TypeError):
                                        logging.warning(f"Could not parse modified time for {item_path}: {modified_time}")
                                        modified = datetime.now(timezone.utc)
                            else:
                                modified = datetime.now(timezone.utc)
                        else:
                            modified = datetime.now(timezone.utc)

                        logging.debug(f"File {item_path}: modified={modified}, start={start}, end={end}, include={start < modified <= end}")
                        if filter_by_mtime:
                            if start < modified <= end:
                                files.append((item_path, item))
                            else:
                                logging.debug(f"File {item_path} filtered out by time range")
                        else:
                            files.append((item_path, item))
                    except Exception as e:
                        logging.error(f"Error processing file {item_path}: {e}")
                        continue

        except Exception as e:
            logging.error(f"Error listing directory {path}: {e}")

        return files

    def _yield_webdav_documents(
        self,
        start: datetime,
        end: datetime,
    ) -> GenerateDocumentsOutput:
        """从 WebDAV 服务器生成文档批次。

        参数：
            start: 时间窗口起点
            end: 时间窗口终点

        产出：
            若干批 `Document`
        """
        if self.client is None:
            raise ConnectorMissingCredentialError("WebDAV client not initialized")

        logging.info(f"Searching for files in {self.remote_path} between {start} and {end}")
        files = self._list_files_recursive(self.remote_path, start, end)
        logging.info(f"Found {len(files)} files matching time criteria")

        filename_counts: dict[str, int] = {}
        for file_path, _ in files:
            file_name = os.path.basename(file_path)
            filename_counts[file_name] = filename_counts.get(file_name, 0) + 1

        batch: list[Document] = []
        for file_path, file_info in files:
            file_name = os.path.basename(file_path)

            if not self._is_supported_file(file_name):
                logging.debug(f"Skipping file {file_path} due to unsupported extension.")
                continue

            size_bytes = self._get_size_bytes(file_info)
            if self.size_threshold is not None and size_bytes is None:
                file_identifier = self._get_log_file_identifier(file_info, file_path)
                logging.warning(f"{file_identifier}: size metadata missing from WebDAV server response, skipping to avoid processing potentially large files.")
                continue
            if self.size_threshold is not None and size_bytes is not None and size_bytes > self.size_threshold:
                file_identifier = self._get_log_file_identifier(file_info, file_path)
                logging.warning(f"{file_identifier} exceeds size threshold of {self.size_threshold} (size_bytes={size_bytes}). Skipping.")
                continue

            try:
                logging.debug(f"Downloading file: {file_path}")
                from io import BytesIO

                buffer = BytesIO()
                self.client.download_fileobj(file_path, buffer)
                blob = buffer.getvalue()

                if blob is None or len(blob) == 0:
                    logging.warning(f"Downloaded content is empty for {file_path}")
                    continue

                modified_time = file_info.get("modified")
                if modified_time:
                    if isinstance(modified_time, datetime):
                        modified = modified_time
                        if modified.tzinfo is None:
                            modified = modified.replace(tzinfo=timezone.utc)
                    elif isinstance(modified_time, str):
                        try:
                            modified = datetime.strptime(modified_time, "%a, %d %b %Y %H:%M:%S %Z")
                            modified = modified.replace(tzinfo=timezone.utc)
                        except (ValueError, TypeError):
                            try:
                                modified = datetime.fromisoformat(modified_time.replace("Z", "+00:00"))
                            except (ValueError, TypeError):
                                logging.warning(f"Could not parse modified time for {file_path}: {modified_time}")
                                modified = datetime.now(timezone.utc)
                    else:
                        modified = datetime.now(timezone.utc)
                else:
                    modified = datetime.now(timezone.utc)

                if filename_counts.get(file_name, 0) > 1:
                    relative_path = file_path
                    if file_path.startswith(self.remote_path):
                        relative_path = file_path[len(self.remote_path) :]
                    if relative_path.startswith("/"):
                        relative_path = relative_path[1:]
                    semantic_id = relative_path.replace("/", " / ") if relative_path else file_name
                else:
                    semantic_id = file_name

                batch.append(
                    Document(
                        id=f"webdav:{self.base_url}:{file_path}",
                        blob=blob,
                        source=DocumentSource.WEBDAV,
                        semantic_identifier=semantic_id,
                        extension=get_file_ext(file_name),
                        doc_updated_at=modified,
                        size_bytes=size_bytes if size_bytes is not None else 0,
                    )
                )

                if len(batch) == self.batch_size:
                    yield batch
                    batch = []

            except Exception as e:
                logging.exception(f"Error downloading file {file_path}: {e}")

        if batch:
            yield batch

    def load_from_state(self) -> GenerateDocumentsOutput:
        """执行一次全量加载，返回 WebDAV 上的全部可索引文档。"""
        logging.debug(f"Loading documents from WebDAV server {self.base_url}")
        return self._yield_webdav_documents(
            start=datetime(1970, 1, 1, tzinfo=timezone.utc),
            end=datetime.now(timezone.utc),
        )

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> GenerateDocumentsOutput:
        """按时间窗口轮询 WebDAV 中更新过的文档。

        参数：
            start: 起始时间戳（Unix 秒）
            end: 结束时间戳（Unix 秒）

        产出：
            若干批 `Document`
        """
        if self.client is None:
            raise ConnectorMissingCredentialError("WebDAV client not initialized")

        start_datetime = datetime.fromtimestamp(start, tz=timezone.utc)
        end_datetime = datetime.fromtimestamp(end, tz=timezone.utc)

        for batch in self._yield_webdav_documents(start_datetime, end_datetime):
            yield batch

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        """生成当前整棵目录树的瘦快照，用于清理失效文档。

        这里使用与 `_yield_webdav_documents` 相同的
        `webdav:{base_url}:{file_path}` 作为文档 ID，但不会下载文件内容。
        """
        del callback
        if self.client is None:
            raise ConnectorMissingCredentialError("WebDAV client not initialized")

        logging.info(
            "Starting WebDAV slim snapshot: base_url=%s path=%s",
            self.base_url,
            self.remote_path,
        )

        files = self._list_files_recursive(
            self.remote_path,
            datetime(1970, 1, 1, tzinfo=timezone.utc),
            datetime.now(timezone.utc),
            filter_by_mtime=False,
        )
        batch: list[SlimDocument] = []
        total = 0
        for file_path, file_info in files:
            file_name = os.path.basename(file_path)
            if not self._is_supported_file(file_name):
                continue
            size_bytes = self._get_size_bytes(file_info)
            if self.size_threshold is not None and size_bytes is None:
                file_identifier = self._get_log_file_identifier(file_info, file_path)
                logging.warning(f"{file_identifier}: size metadata missing from WebDAV server response, skipping to avoid processing potentially large files.")
                continue
            if self.size_threshold is not None and size_bytes is not None and size_bytes > self.size_threshold:
                file_identifier = self._get_log_file_identifier(file_info, file_path)
                logging.warning(f"{file_identifier} exceeds size threshold of {self.size_threshold} (size_bytes={size_bytes}). Skipping.")
                continue
            batch.append(SlimDocument(id=f"webdav:{self.base_url}:{file_path}"))
            total += 1
            if len(batch) >= self.batch_size:
                yield batch
                batch = []

        if batch:
            yield batch

        logging.info(
            "Completed WebDAV slim snapshot: %d documents (listed_paths=%d)",
            total,
            len(files),
        )

    def validate_connector_settings(self) -> None:
        """校验 WebDAV 连接器配置。

        校验过程会走与实际同步相同的目录列举路径（即 `PROPFIND` 风格的 `ls`），
        避免使用某些服务器兼容性不稳定的 `exists()` 探测方式。
        """
        if self.client is None:
            raise ConnectorMissingCredentialError("WebDAV credentials not loaded.")

        if not self.base_url:
            raise ConnectorValidationError("No base URL was provided in connector settings.")

        # 目录型资源通常带尾斜杠更稳妥，很多 WebDAV 服务端对这种写法兼容更好。
        test_path = self.remote_path or "/"
        if not test_path.startswith("/"):
            test_path = f"/{test_path}"
        if test_path != "/" and not test_path.endswith("/"):
            test_path = f"{test_path}/"

        try:
            # 复用真实同步时的列目录行为，以便尽早暴露协议兼容性问题。
            self.client.ls(test_path, detail=True)

        except Exception as e:
            # 尽量优先读取结构化状态码，而不是依赖脆弱的字符串匹配。
            status = None
            for attr in ("status_code", "code"):
                v = getattr(e, attr, None)
                if isinstance(v, int):
                    status = v
                    break
            if status is None:
                resp = getattr(e, "response", None)
                v = getattr(resp, "status_code", None)
                if isinstance(v, int):
                    status = v

            # 能按 HTTP 状态码归类时，就给出更明确的连接器错误。
            if status == 401:
                raise CredentialExpiredError("WebDAV credentials appear invalid or expired.")
            if status == 403:
                raise InsufficientPermissionsError(f"Insufficient permissions to access path '{self.remote_path}' on WebDAV server.")
            if status == 404:
                raise ConnectorValidationError(f"Remote path '{self.remote_path}' does not exist on WebDAV server.")

            # 否则回退到原始异常，避免误判。
            raise ConnectorValidationError(f"WebDAV validation failed for path '{test_path}': {repr(e)}")


if __name__ == "__main__":
    credentials_dict = {
        "username": os.environ.get("WEBDAV_USERNAME"),
        "password": os.environ.get("WEBDAV_PASSWORD"),
    }

    credentials_dict = {
        "username": "user",
        "password": "pass",
    }

    connector = WebDAVConnector(
        base_url="http://172.17.0.1:8080/",
        remote_path="/",
    )

    try:
        connector.load_credentials(credentials_dict)
        connector.validate_connector_settings()

        document_batch_generator = connector.load_from_state()
        for document_batch in document_batch_generator:
            print("First batch of documents:")
            for doc in document_batch:
                print(f"Document ID: {doc.id}")
                print(f"Semantic Identifier: {doc.semantic_identifier}")
                print(f"Source: {doc.source}")
                print(f"Updated At: {doc.doc_updated_at}")
                print("---")
            break

    except ConnectorMissingCredentialError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
