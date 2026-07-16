"""
================================================================================
定义 Google Drive Connector 运行时使用的枚举、Checkpoint、阶段状态和中间结果模型。
================================================================================

【这个文件是干什么的？】
  定义 Google Drive Connector 运行时使用的枚举、Checkpoint、阶段状态和中间结果模型。

【在项目中的角色】
  它承载 Drive 抓取流程的状态表达，使断点续跑、分阶段遍历和多用户检索能够被准确描述。

【几个初学者需要知道的概念】
  - Google Drive 抓取不是单阶段任务，通常会经历列用户、列共享盘、列文件夹等多个阶段。
  - Checkpoint 既要记录“抓到哪里了”，也要记录“当前在哪个阶段”。
  - `RetrievedDriveFile` 是“已发现但还未完全转换为 Document”的中间态。

【谁调用它？】
  Google Drive Connector、文件发现逻辑、文档转换逻辑，以及 Checkpoint 序列化/恢复流程。
================================================================================
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, field_serializer, field_validator

from common.data_source.google_util.util_threadpool_concurrency import ThreadSafeDict
from common.data_source.models import ConnectorCheckpoint, SecondsSinceUnixEpoch

GoogleDriveFileType = dict[str, Any]


class GDriveMimeType(str, Enum):
    DOC = "application/vnd.google-apps.document"
    SPREADSHEET = "application/vnd.google-apps.spreadsheet"
    SPREADSHEET_OPEN_FORMAT = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    SPREADSHEET_MS_EXCEL = "application/vnd.ms-excel"
    PDF = "application/pdf"
    WORD_DOC = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    PPT = "application/vnd.google-apps.presentation"
    POWERPOINT = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    PLAIN_TEXT = "text/plain"
    MARKDOWN = "text/markdown"


# 这些枚举值对应 Google Drive 检索流程中的主要阶段。
# OAuth 流程大致会经历这些阶段：
# get_all_files_for_oauth(),
# get_all_drive_ids(),
# get_files_in_shared_drive(),
# crawl_folders_for_files()
#
# Service Account 流程大致会经历这些阶段：
# get_all_user_emails(),
# get_all_drive_ids(),
# get_files_in_shared_drive(),
# 然后对每个用户执行：
#   get_files_in_my_drive()
#   get_files_in_shared_drive()
#   crawl_folders_for_files()
class DriveRetrievalStage(str, Enum):
    START = "start"
    DONE = "done"
    # OAuth 专属阶段
    OAUTH_FILES = "oauth_files"

    # Service Account 专属阶段
    USER_EMAILS = "user_emails"
    MY_DRIVE_FILES = "my_drive_files"

    # OAuth 与 Service Account 共同使用的阶段
    DRIVE_IDS = "drive_ids"
    SHARED_DRIVE_FILES = "shared_drive_files"
    FOLDER_FILES = "folder_files"


class StageCompletion(BaseModel):
    """
    描述连接器在“检索 + 索引”流程中的当前位置。
    `completed_until` 记录当前已完成到的最新文件时间戳或最近一次已产出的错误时间点。
    某些阶段恢复运行时，除了时间戳外还需要更多信息，因此保留了额外可选字段。
    """

    stage: DriveRetrievalStage
    completed_until: SecondsSinceUnixEpoch
    current_folder_or_drive_id: str | None = None
    next_page_token: str | None = None

    # 仅用于 Shared Drive 场景
    processed_drive_ids: set[str] = set()

    def update(
        self,
        stage: DriveRetrievalStage,
        completed_until: SecondsSinceUnixEpoch,
        current_folder_or_drive_id: str | None = None,
    ) -> None:
        self.stage = stage
        self.completed_until = completed_until
        self.current_folder_or_drive_id = current_folder_or_drive_id


class GoogleDriveCheckpoint(ConnectorCheckpoint):
    # `_retrieved_ids` 在 Checkpoint 中的持久化版本。
    retrieved_folder_and_drive_ids: set[str]

    # 描述当前处在检索与索引流程的哪个位置。
    # 当该字段处于某个阶段时，意味着前一个阶段已经产出完成。
    # 上层可以据此安全恢复。
    completion_stage: DriveRetrievalStage

    # 按用户邮箱记录最近已检索到的文件时间戳。
    # `StageCompletion` 用于跟踪阶段完成情况，但其中的时间戳部分
    # 在文件夹递归阶段并不会真正参与判断。
    completion_map: ThreadSafeDict[str, StageCompletion]

    # 所有已经检索到的文件 ID。
    all_retrieved_file_ids: set[str] = set()

    # 待检索 drive / folder id 的缓存版本。
    drive_ids_to_retrieve: list[str] | None = None
    folder_ids_to_retrieve: list[str] | None = None

    # 用户邮箱缓存。
    user_emails: list[str] | None = None

    @field_serializer("completion_map")
    def serialize_completion_map(self, completion_map: ThreadSafeDict[str, StageCompletion], _info: Any) -> dict[str, StageCompletion]:
        return completion_map._dict

    @field_validator("completion_map", mode="before")
    def validate_completion_map(cls, v: Any) -> ThreadSafeDict[str, StageCompletion]:
        assert isinstance(v, dict) or isinstance(v, ThreadSafeDict)
        return ThreadSafeDict({k: StageCompletion.model_validate(val) for k, val in v.items()})


class RetrievedDriveFile(BaseModel):
    """
    描述一个已经从 Google Drive 发现/取回的文件。
    `user_email` 表示检索该文件时所模拟的用户邮箱。
    如果遇到值得上报的异常，应把 `error` 填上，后续再转换成 `ConnectorFailure`。
    """

    # 该文件是在哪个阶段被检索到的。
    completion_stage: DriveRetrievalStage

    # 被检索到的文件对象。
    drive_file: GoogleDriveFileType

    # 通过模拟哪个用户邮箱检索到了这个文件。
    user_email: str

    # 该文件所属父文件夹或父共享盘的 ID
    parent_id: str | None = None

    # 检索该文件时出现的非预期错误。
    # 特别地，403/404 不会放这里，因为在“模拟多个用户检索”场景下，
    # 这类错误属于预期现象之一。
    # 系统会尝试从所有用户的盘和文件夹里尽量补齐文件。
    error: Exception | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)
