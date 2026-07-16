"""
================================================================================
定义数据源连接器体系里的核心抽象接口、基类、Checkpoint 协议和若干通用类型。
================================================================================

【这个文件是干什么的？】
  定义数据源连接器体系里的核心抽象接口、基类、Checkpoint 协议和若干通用类型。

【在项目中的角色】
  它约束不同 Connector 应该实现哪些方法，从而让上层编排器可以用统一方式驱动全量同步、增量同步和权限同步。

【几个初学者需要知道的概念】
  - `LoadConnector` / `PollConnector` / `CheckpointedConnector` 分别代表不同抓取模型。
  - Checkpoint 是“同步进度快照”，用于断点续跑和增量抓取。
  - `FingerprintConnector` 是更高效的增量能力：先列 key，再按指纹判断是否真的需要下载内容。

【谁调用它？】
  具体的各类 Connector、`connector_runner.py`、公共工具函数，以及上层索引任务编排逻辑。
================================================================================
"""

import abc
import uuid
from abc import ABC, abstractmethod
from enum import IntEnum, IntFlag, auto
from types import TracebackType
from typing import Any, Dict, Generator, TypeVar, Generic, Callable, TypeAlias
from collections.abc import Iterator
from anthropic import BaseModel

from common.data_source.models import Document, KeyRecord, SlimDocument, ConnectorCheckpoint, ConnectorFailure, SecondsSinceUnixEpoch, GenerateSlimDocumentOutput


class IncrementalCapability(IntEnum):
    """连接器处理增量同步的能力分级。

    FULL_RESYNC  -- 每次同步都重新全量拉取，不保存逐 key 的状态。
    CURSOR       -- 通过“给我自 cursor X 之后的所有内容”来增量获取，cursor 会持久化保存。
    FINGERPRINT  -- `list_keys()` 可低成本返回 `(key, fingerprint)`，正文按需懒加载。
    """

    FULL_RESYNC = 0
    CURSOR = 1
    FINGERPRINT = 2


GenerateDocumentsOutput = Iterator[list[Document]]


class LoadConnector(ABC):
    """全量加载型连接器接口。"""

    @abstractmethod
    def load_credentials(self, credentials: Dict[str, Any]) -> Dict[str, Any] | None:
        """加载并规范化凭证。"""
        pass

    @abstractmethod
    def load_from_state(self) -> Generator[list[Document], None, None]:
        """基于当前内部状态加载文档。"""
        pass

    def validate_connector_settings(self) -> None:
        """校验连接器配置。"""
        pass


class PollConnector(ABC):
    """按时间窗口轮询的连接器接口。"""

    @abstractmethod
    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Generator[list[Document], None, None]:
        """按时间范围轮询源系统并产出文档。"""
        pass


class CredentialsConnector(ABC):
    """仅负责处理凭证的连接器接口。"""

    @abstractmethod
    def load_credentials(self, credentials: Dict[str, Any]) -> Dict[str, Any] | None:
        """加载并规范化凭证。"""
        pass


class SlimConnectorWithPermSync(ABC):
    """支持权限同步的轻量连接器接口。"""

    @abstractmethod
    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """抓取所有轻量文档，并携带权限同步信息。"""
        pass


class CheckpointedConnectorWithPermSync(ABC):
    """支持权限同步的 Checkpoint 连接器接口。"""

    @abstractmethod
    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """从指定 Checkpoint 开始加载文档。"""
        pass

    @abstractmethod
    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Generator[Document | ConnectorFailure, None, ConnectorCheckpoint]:
        """从指定 Checkpoint 开始加载文档，并同步权限信息。"""
        pass

    @abstractmethod
    def build_dummy_checkpoint(self) -> ConnectorCheckpoint:
        """构造一个初始占位 Checkpoint。"""
        pass

    @abstractmethod
    def validate_checkpoint_json(self, checkpoint_json: str) -> ConnectorCheckpoint:
        """校验 Checkpoint JSON 并恢复对象。"""
        pass


T = TypeVar("T", bound="CredentialsProviderInterface")


class CredentialsProviderInterface(abc.ABC, Generic[T]):
    @abc.abstractmethod
    def __enter__(self) -> T:
        raise NotImplementedError

    @abc.abstractmethod
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def get_tenant_id(self) -> str | None:
        raise NotImplementedError

    @abc.abstractmethod
    def get_provider_key(self) -> str:
        """返回一个唯一 key，供连接器在凭证可能被并发使用时加锁。

        通常会直接使用凭证 id；如果本身没有需要加锁的共享对象
        （例如静态凭证），也可以只是一个随机值。
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_credentials(self) -> dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def set_credentials(self, credential_json: dict[str, Any]) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def is_dynamic(self) -> bool:
        """如果凭证是动态的，那么它在使用过程中可能发生变化，
        调用方就需要借助凭证提供器的加锁能力来保证正确性。

        如果是静态凭证，则调用方只需读取一次，随后在整轮索引中复用即可。
        """
        raise NotImplementedError


class StaticCredentialsProvider(CredentialsProviderInterface["StaticCredentialsProvider"]):
    """静态凭证提供器的简单实现。"""

    def __init__(
        self,
        tenant_id: str | None,
        connector_name: str,
        credential_json: dict[str, Any],
    ):
        self._tenant_id = tenant_id
        self._connector_name = connector_name
        self._credential_json = credential_json

        self._provider_key = str(uuid.uuid4())

    def __enter__(self) -> "StaticCredentialsProvider":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        pass

    def get_tenant_id(self) -> str | None:
        return self._tenant_id

    def get_provider_key(self) -> str:
        return self._provider_key

    def get_credentials(self) -> dict[str, Any]:
        return self._credential_json

    def set_credentials(self, credential_json: dict[str, Any]) -> None:
        self._credential_json = credential_json

    def is_dynamic(self) -> bool:
        return False


CT = TypeVar("CT", bound=ConnectorCheckpoint)


class BaseConnector(abc.ABC, Generic[CT]):
    REDIS_KEY_PREFIX = "da_connector_data:"
    # 多数 Connector 共同支持的图片后缀名。
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

    @abc.abstractmethod
    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError

    @staticmethod
    def parse_metadata(metadata: dict[str, Any]) -> list[str]:
        """把文档或分块的 metadata 解析成字符串，供生成式 AI 作为额外上下文使用。"""
        custom_parser_req_msg = "Specific metadata parsing required, connector has not implemented it."
        metadata_lines = []
        for metadata_key, metadata_value in metadata.items():
            if isinstance(metadata_value, str):
                metadata_lines.append(f"{metadata_key}: {metadata_value}")
            elif isinstance(metadata_value, list):
                if not all([isinstance(val, str) for val in metadata_value]):
                    raise RuntimeError(custom_parser_req_msg)
                metadata_lines.append(f"{metadata_key}: {', '.join(metadata_value)}")
            else:
                raise RuntimeError(custom_parser_req_msg)
        return metadata_lines

    def validate_connector_settings(self) -> None:
        """
        Override this if your connector needs to validate credentials or settings.
        Raise an exception if invalid, otherwise do nothing.

        Default is a no-op (always successful).
        """

    def validate_perm_sync(self) -> None:
        """
        Permission-sync validation hook.

        RAGFlow doesn't ship the Onyx EE permission-sync validation package.
        Connectors that support permission sync should override
        `validate_connector_settings()` as needed.
        """
        return None

    def set_allow_images(self, value: bool) -> None:
        """Implement if the underlying connector wants to skip/allow image downloading
        based on the application level image analysis setting."""

    def build_dummy_checkpoint(self) -> CT:
        # TODO：后续想办法去掉这里的 `type: ignore`。
        return ConnectorCheckpoint(has_more=True)  # type: ignore


CheckpointOutput: TypeAlias = Generator[Document | ConnectorFailure, None, CT]
LoadFunction = Callable[[CT], CheckpointOutput[CT]]


class CheckpointedConnector(BaseConnector[CT]):
    @abc.abstractmethod
    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: CT,
    ) -> CheckpointOutput[CT]:
        """逐条产出文档或失败对象，最终的 `return` 值是新的 Checkpoint。

        最终返回值既可以这样读取：

        ```
        try:
            for document_or_failure in connector.load_from_checkpoint(start, end, checkpoint):
                print(document_or_failure)
        except StopIteration as e:
            checkpoint = e.value  # 取出生成器的 return 值
            print(checkpoint)
        ```

        也可以这样读取：

        ```
        checkpoint = yield from connector.load_from_checkpoint(start, end, checkpoint)
        ```
        """
        raise NotImplementedError

    @abc.abstractmethod
    def build_dummy_checkpoint(self) -> CT:
        raise NotImplementedError

    @abc.abstractmethod
    def validate_checkpoint_json(self, checkpoint_json: str) -> CT:
        """校验 Checkpoint JSON，并返回对应的 Checkpoint 对象。"""
        raise NotImplementedError


class CheckpointOutputWrapper(Generic[CT]):
    """
    对 `CheckpointOutput` 生成器做一层包装，把输出整理成更容易消费的格式。
    这种 Connector 原生格式对实现者更友好，例如它强制要求只返回一个新的 checkpoint，
    且该 checkpoint 必须出现在生成器末尾，因此这里需要转换成上层更顺手的三元组格式。
    """

    def __init__(self) -> None:
        self.next_checkpoint: CT | None = None

    def __call__(
        self,
        checkpoint_connector_generator: CheckpointOutput[CT],
    ) -> Generator[
        tuple[Document | None, ConnectorFailure | None, CT | None],
        None,
        None,
    ]:
        # 取出生成器最终的 return 值，并保存到 `next_checkpoint`。
        def _inner_wrapper(
            checkpoint_connector_generator: CheckpointOutput[CT],
        ) -> CheckpointOutput[CT]:
            self.next_checkpoint = yield from checkpoint_connector_generator
            return self.next_checkpoint  # not used

        for document_or_failure in _inner_wrapper(checkpoint_connector_generator):
            if isinstance(document_or_failure, Document):
                yield document_or_failure, None, None
            elif isinstance(document_or_failure, ConnectorFailure):
                yield None, document_or_failure, None
            else:
                raise ValueError(f"Invalid document_or_failure type: {type(document_or_failure)}")

        if self.next_checkpoint is None:
            raise RuntimeError("Checkpoint is None. This should never happen - the connector should always return a checkpoint.")

        yield None, None, self.next_checkpoint


class CheckpointedConnectorWithPermSyncGH(CheckpointedConnector[CT]):
    @abc.abstractmethod
    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: CT,
    ) -> CheckpointOutput[CT]:
        raise NotImplementedError


# Slim Connector 只抓取文档 ID 等轻量信息。
class SlimConnector(BaseConnector):
    @abc.abstractmethod
    def retrieve_all_slim_docs(
        self,
    ) -> GenerateSlimDocumentOutput:
        raise NotImplementedError


class ConfluenceUser(BaseModel):
    user_id: str  # accountId in Cloud, userKey in Server
    username: str | None  # Confluence Cloud doesn't give usernames
    display_name: str
    # Confluence Data Center 默认不会返回邮箱地址。
    # 需要额外调用其他 endpoint 才能补齐。
    email: str | None
    type: str


class TokenResponse(BaseModel):
    access_token: str
    expires_in: int
    token_type: str
    refresh_token: str
    scope: str


class OnyxExtensionType(IntFlag):
    Plain = auto()
    Document = auto()
    Multimedia = auto()
    All = Plain | Document | Multimedia


class AttachmentProcessingResult(BaseModel):
    """
    A container for results after processing a Confluence attachment.
    'text' is the textual content of the attachment.
    'file_name' is the final file name used in FileStore to store the content.
    'error' holds an exception or string if something failed.
    """

    text: str | None
    file_blob: bytes | bytearray | None
    file_name: str | None
    error: str | None = None

    model_config = {"arbitrary_types_allowed": True}


class IndexingHeartbeatInterface(ABC):
    """定义传给索引入口的心跳回调接口。"""

    @abstractmethod
    def should_stop(self) -> bool:
        """通知正在运行的循环逻辑尽快停止。"""

    @abstractmethod
    def progress(self, tag: str, amount: int) -> None:
        """向调用方汇报进度。
        `amount` 可以是正数，表示实际进度；也可以小于等于 0，仅用于保活。
        """


class FingerprintConnector(ABC):
    """一级增量能力连接器：可以低成本全量列举 key，并附带逐 key 指纹。

    如果某个数据源可以通过“只看元数据”的接口枚举完整 key 空间
    （例如 S3 `list_objects_v2` 返回 ETag + LastModified），就可以实现该接口，
    让编排器对“自上次同步以来指纹没变”的 key 直接跳过 `GetObject`。

    fingerprint 是一个黑盒相等性标记：两个指纹相等，就表示从编排器视角看内容没有变化。
    这里约定使用 32 位十六进制字符串，以便复用现有的 `Document.content_hash` 字段；
    具体如何把源系统暴露的值归一化成这种格式，由各个 Connector 自己负责
    （通常会借助 `xxhash128`）。
    """

    INCREMENTAL_CAPABILITY: IncrementalCapability = IncrementalCapability.FINGERPRINT

    @abstractmethod
    def list_keys(self) -> Iterator[KeyRecord]:
        """为源系统当前的每个对象产出一个 `KeyRecord`。

        必须枚举出完整的当前 key 空间，因为编排器会把结果与持久化状态做 diff，
        从而识别新增、更新和删除。
        """
        raise NotImplementedError

    @abstractmethod
    def get_value(self, key: str) -> Document:
        """抓取单个 key 的正文，并返回填充完整的 `Document`。

        只有在 `list_keys()` 返回的 fingerprint 与持久化的 `content_hash` 不一致时
        （或此前根本没有保存过 fingerprint），编排器才会调用它。
        """
        raise NotImplementedError
