"""
================================================================================
定义数据源层共享的数据模型，包括文档结构、失败信息、权限信息、Checkpoint 和若干第三方系统的辅助模型。
================================================================================

【这个文件是干什么的？】
  定义数据源层共享的数据模型，包括文档结构、失败信息、权限信息、Checkpoint 和若干第三方系统的辅助模型。

【在项目中的角色】
  它把不同 Connector 的输出统一成稳定的内部表示，供索引流程、权限同步和错误处理代码复用。

【几个初学者需要知道的概念】
  - `Document` 是最核心的标准产物，表示一个待索引文档。
  - `ExternalAccess` 用于描述外部系统中的可见性与权限范围。
  - `ConnectorFailure` 不会直接中断所有任务，而是用于把局部失败显式向上汇报。

【谁调用它？】
  所有具体 Connector、公共工具函数、索引编排器，以及 API/任务层的数据交换逻辑。
================================================================================
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, List, Sequence, NamedTuple
from typing_extensions import TypedDict, NotRequired
from pydantic import BaseModel
from enum import Enum


@dataclass(frozen=True)
class ExternalAccess:
    # 一个经验性上限，用于避免权限集合过大。
    # 模型内部不会强制拦截，调用方在使用前可自行检查。
    MAX_NUM_ENTRIES = 5000

    # 在外部系统中有权访问该文档的外部用户邮箱集合。
    external_user_emails: set[str]
    # 有权访问该文档的外部群组名称或外部 ID 集合。
    external_user_group_ids: set[str]
    # 文档在外部系统中是否公开可见。
    is_public: bool

    def __str__(self) -> str:
        """避免日志过长。"""

        def truncate_set(s: set[str], max_len: int = 100) -> str:
            s_str = str(s)
            if len(s_str) > max_len:
                return f"{s_str[:max_len]}... ({len(s)} items)"
            return s_str

        return f"ExternalAccess(external_user_emails={truncate_set(self.external_user_emails)}, external_user_group_ids={truncate_set(self.external_user_group_ids)}, is_public={self.is_public})"

    @property
    def num_entries(self) -> int:
        return len(self.external_user_emails) + len(self.external_user_group_ids)

    @classmethod
    def public(cls) -> "ExternalAccess":
        return cls(
            external_user_emails=set(),
            external_user_group_ids=set(),
            is_public=True,
        )

    @classmethod
    def empty(cls) -> "ExternalAccess":
        """
        返回一个“空”的外部用户邮箱集合和群组 ID 集合，并把 `is_public` 设为 `False`。
        这等价于把当前文档视为“私有”或对其他任何人都不可访问。

        当你在执行权限同步、但某个文档的权限因为各种原因无法确定时，
        把它的 `ExternalAccess` 回退为“私有”通常是一个可接受的保守兜底。
        """

        return cls(
            external_user_emails=set(),
            external_user_group_ids=set(),
            is_public=False,
        )


class ExtractionResult(NamedTuple):
    """从不同文件类型中抽取文本和图片后的结构化结果。"""

    text_content: str
    embedded_images: Sequence[tuple[bytes, str]]
    metadata: dict[str, Any]


class TextSection(BaseModel):
    """文本分段模型。"""

    link: str
    text: str


class ImageSection(BaseModel):
    """图片分段模型。"""

    link: str
    image_file_id: str


class Document(BaseModel):
    """标准文档模型。"""

    id: str
    source: str
    semantic_identifier: str
    extension: str
    blob: bytes
    doc_updated_at: datetime
    size_bytes: int
    externale_access: Optional[ExternalAccess] = None
    primary_owners: Optional[list] = None
    metadata: Optional[dict[str, Any]] = None
    doc_metadata: Optional[dict[str, Any]] = None
    # 由 Connector 提供的“黑盒指纹”，会存入 `Document.content_hash` 用于变更检测。
    # 其格式通常是 32 位十六进制字符串；不同来源可以自行定义生成方式，例如
    # 本地上传对文件字节做 xxhash128，Blob Storage 对 ETag 做 xxhash128 等。若此字段已设置，
    # 编排器会直接持久化为 `content_hash`，
    # 从而跳过“下载后再对 blob 做 xxhash128”的重复计算。
    fingerprint: Optional[str] = None


class KeyRecord(BaseModel):
    """`FingerprintConnector.list_keys()` 返回的一条记录。

    `KeyRecord` 是低成本枚举的基础单元：Connector 列出自己拥有的所有 key，
    如果源系统能提供指纹就顺带附上；编排器仅在该指纹与持久化值不一致时才真正拉正文。
    """

    key: str
    fingerprint: Optional[str] = None
    deleted: bool = False


class BasicExpertInfo(BaseModel):
    """专家信息模型。"""

    display_name: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[str] = None

    def get_semantic_name(self) -> str:
        """获取更适合展示的语义名称。"""
        if self.display_name:
            return self.display_name
        elif self.first_name and self.last_name:
            return f"{self.first_name} {self.last_name}"
        elif self.first_name:
            return self.first_name
        elif self.last_name:
            return self.last_name
        else:
            return "Unknown"


class SlimDocument(BaseModel):
    """轻量文档模型，只包含 ID 与权限信息。"""

    id: str
    external_access: Optional[Any] = None


class ConnectorCheckpoint(BaseModel):
    """连接器 Checkpoint 模型。"""

    has_more: bool = True


class DocumentFailure(BaseModel):
    """文档处理失败信息。"""

    document_id: str
    document_link: str


class EntityFailure(BaseModel):
    """实体处理失败信息。"""

    entity_id: str
    missed_time_range: tuple[datetime, datetime]


class ConnectorFailure(BaseModel):
    """连接器失败信息。"""

    failed_document: Optional[DocumentFailure] = None
    failed_entity: Optional[EntityFailure] = None
    failure_message: str
    exception: Optional[Exception] = None

    model_config = {"arbitrary_types_allowed": True}


# Gmail 相关模型。
class GmailCredentials(BaseModel):
    """Gmail 认证凭证模型。"""

    primary_admin_email: str
    credentials: dict[str, Any]


class GmailThread(BaseModel):
    """Gmail 线程数据模型。"""

    id: str
    messages: list[dict[str, Any]]


class GmailMessage(BaseModel):
    """Gmail 消息数据模型。"""

    id: str
    payload: dict[str, Any]
    label_ids: Optional[list[str]] = None


# Notion 相关模型。
class NotionPage(BaseModel):
    """表示一个 Notion Page 对象。"""

    id: str
    created_time: str
    last_edited_time: str
    archived: bool
    properties: dict[str, Any]
    url: str
    parent: Optional[dict[str, Any]] = None  # 父级引用，用于重建层级路径
    database_name: Optional[str] = None  # 仅适用于 database 类型页面


class NotionBlock(BaseModel):
    """表示一个 Notion Block 对象。"""

    id: str  # 用于构造 URL
    text: str
    prefix: str  # 该 block 应如何与现有文本拼接


class NotionSearchResponse(BaseModel):
    """表示 Notion Search API 的返回结果。"""

    results: list[dict[str, Any]]
    next_cursor: Optional[str]
    has_more: bool = False


class NotionCredentials(BaseModel):
    """Notion 认证凭证模型。"""

    integration_token: str


# Slack 相关模型。
class ChannelTopicPurposeType(TypedDict):
    """Slack 频道主题或用途字段。"""

    value: str
    creator: str
    last_set: int


class ChannelType(TypedDict):
    """Slack 频道信息。"""

    id: str
    name: str
    is_channel: bool
    is_group: bool
    is_im: bool
    created: int
    creator: str
    is_archived: bool
    is_general: bool
    unlinked: int
    name_normalized: str
    is_shared: bool
    is_ext_shared: bool
    is_org_shared: bool
    pending_shared: List[str]
    is_pending_ext_shared: bool
    is_member: bool
    is_private: bool
    is_mpim: bool
    updated: int
    topic: ChannelTopicPurposeType
    purpose: ChannelTopicPurposeType
    previous_names: List[str]
    num_members: int


class AttachmentType(TypedDict):
    """Slack 消息附件。"""

    service_name: NotRequired[str]
    text: NotRequired[str]
    fallback: NotRequired[str]
    thumb_url: NotRequired[str]
    thumb_width: NotRequired[int]
    thumb_height: NotRequired[int]
    id: NotRequired[int]


class BotProfileType(TypedDict):
    """Slack 机器人资料。"""

    id: NotRequired[str]
    deleted: NotRequired[bool]
    name: NotRequired[str]
    updated: NotRequired[int]
    app_id: NotRequired[str]
    team_id: NotRequired[str]


class MessageType(TypedDict):
    """Slack 消息。"""

    type: str
    user: str
    text: str
    ts: str
    attachments: NotRequired[List[AttachmentType]]
    bot_id: NotRequired[str]
    app_id: NotRequired[str]
    bot_profile: NotRequired[BotProfileType]
    thread_ts: NotRequired[str]
    subtype: NotRequired[str]


# 线程消息列表类型别名。
ThreadType = List[MessageType]


class SlackCheckpoint(TypedDict):
    """Slack 同步 Checkpoint。"""

    channel_ids: List[str] | None
    channel_completion_map: dict[str, str]
    current_channel: ChannelType | None
    current_channel_access: Any | None
    seen_thread_ts: List[str]
    has_more: bool


class SlackMessageFilterReason(str):
    """Slack 消息被过滤的原因。"""

    BOT = "bot"
    DISALLOWED = "disallowed"


class ProcessedSlackMessage:
    """处理后的 Slack 消息。"""

    def __init__(self, doc=None, thread_or_message_ts=None, filter_reason=None, failure=None):
        self.doc = doc
        self.thread_or_message_ts = thread_or_message_ts
        self.filter_reason = filter_reason
        self.failure = failure


class SeafileSyncScope(str, Enum):
    """定义 SeaFile 需要同步的范围。"""

    ACCOUNT = "account"  # token 可见的全部资料库
    LIBRARY = "library"  # 单个资料库（repo）
    DIRECTORY = "directory"  # 资料库内的单个目录


# 供类型标注使用的类型别名。
SecondsSinceUnixEpoch = float
GenerateDocumentsOutput = Any
GenerateSlimDocumentOutput = Any
CheckpointOutput = Any
