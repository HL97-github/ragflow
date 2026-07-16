"""
================================================================================
集中定义数据源接入层使用的配置常量、环境变量读取逻辑，以及若干枚举类型。
================================================================================

【这个文件是干什么的？】
  集中定义数据源接入层使用的配置常量、环境变量读取逻辑，以及若干枚举类型。

【在项目中的角色】
  它为各个 Connector 提供统一的超时、大小阈值、OAuth 配置、同步窗口和 MIME/链接处理策略。

【几个初学者需要知道的概念】
  - `DocumentSource` 用来标识文档来自哪个外部系统。
  - 很多配置来自环境变量，Connector 在运行时会直接读取这里的常量。
  - 增量同步通常依赖“时间缓冲区”和“大小阈值”来避免漏数或卡住任务。

【谁调用它？】
  几乎所有 `common/data_source/` 下的 Connector、公共工具函数，以及 API 层的连接器配置流程。
================================================================================
"""

import json
import os
from datetime import datetime, timezone
from enum import Enum
from typing import cast


def get_current_tz_offset() -> int:
    # `datetime.now()` 取本地时间，`datetime.now(timezone.utc)` 取 UTC 时间。
    # 去掉 `tzinfo`，这样才能和无时区对象进行比较。
    time_diff = datetime.now() - datetime.now(timezone.utc).replace(tzinfo=None)
    return round(time_diff.total_seconds() / 3600)


# 默认请求超时时间，主要供各类 Connector 使用。
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("REQUEST_TIMEOUT_SECONDS") or 60)

ONE_MINUTE = 60
ONE_HOUR = 3600
ONE_DAY = ONE_HOUR * 24

# Slack API 限制。
_SLACK_LIMIT = 900

# Redis 锁配置。
ONYX_SLACK_LOCK_TTL = 1800
ONYX_SLACK_LOCK_BLOCKING_TIMEOUT = 60
ONYX_SLACK_LOCK_TOTAL_BLOCKING_TIMEOUT = 3600


class BlobType(str, Enum):
    """支持的对象存储类型。"""

    S3 = "s3"
    R2 = "r2"
    GOOGLE_CLOUD_STORAGE = "google_cloud_storage"
    OCI_STORAGE = "oci_storage"
    S3_COMPATIBLE = "s3_compatible"


class DocumentSource(str, Enum):
    """文档来源类型。"""

    RSS = "rss"
    S3 = "s3"
    NOTION = "notion"
    REST_API = "rest_api"
    R2 = "r2"
    GOOGLE_CLOUD_STORAGE = "google_cloud_storage"
    OCI_STORAGE = "oci_storage"
    SLACK = "slack"
    CONFLUENCE = "confluence"
    JIRA = "jira"
    GOOGLE_DRIVE = "google_drive"
    GMAIL = "gmail"
    DISCORD = "discord"
    WEBDAV = "webdav"
    MOODLE = "moodle"
    S3_COMPATIBLE = "s3_compatible"
    DROPBOX = "dropbox"
    BOX = "box"
    AIRTABLE = "airtable"
    ASANA = "asana"
    GITHUB = "github"
    GITLAB = "gitlab"
    IMAP = "imap"
    BITBUCKET = "bitbucket"
    ZENDESK = "zendesk"
    SEAFILE = "seafile"
    MYSQL = "mysql"
    POSTGRESQL = "postgresql"
    BIGQUERY = "bigquery"
    DINGTALK_AI_TABLE = "dingtalk_ai_table"
    ONEDRIVE = "onedrive"
    OUTLOOK = "outlook"
    SALESFORCE = "salesforce"
    AZURE_BLOB = "azure_blob"


class FileOrigin(str, Enum):
    """文件来源类型。"""

    CONNECTOR = "connector"


# 大多数视觉 LLM 支持的标准图片 MIME type。
IMAGE_MIME_TYPES = [
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
]

# 应当从处理流程中排除的图片类型。
EXCLUDED_IMAGE_TYPES = [
    "image/bmp",
    "image/tiff",
    "image/gif",
    "image/svg+xml",
    "image/avif",
]


_PAGE_EXPANSION_FIELDS = [
    "body.storage.value",
    "version",
    "space",
    "metadata.labels",
    "history.lastUpdated",
    "ancestors",
]


# 通用配置常量。
try:
    BLOB_STORAGE_SIZE_THRESHOLD = int(os.environ.get("BLOB_STORAGE_SIZE_THRESHOLD", 20 * 1024 * 1024))
except ValueError as error:
    raise ValueError("BLOB_STORAGE_SIZE_THRESHOLD must be an integer number of bytes") from error
INDEX_BATCH_SIZE = 2
SLACK_NUM_THREADS = 4
ENABLE_EXPENSIVE_EXPERT_CALLS = False

# Slack 相关常量。
_SLACK_LIMIT = 900
FAST_TIMEOUT = 1
MAX_RETRIES = 7
MAX_CHANNELS_TO_LOG = 50
BOT_CHANNEL_MIN_BATCH_SIZE = 256
BOT_CHANNEL_PERCENTAGE_THRESHOLD = 0.95

# 下载相关配置。
DOWNLOAD_CHUNK_SIZE = 1024 * 1024  # 1MB
SIZE_THRESHOLD_BUFFER = 64

NOTION_CONNECTOR_DISABLE_RECURSIVE_PAGE_LOOKUP = os.environ.get("NOTION_CONNECTOR_DISABLE_RECURSIVE_PAGE_LOOKUP", "").lower() == "true"

SLIM_BATCH_SIZE = 100

# Notion API 常量。
_NOTION_PAGE_SIZE = 100
_NOTION_CALL_TIMEOUT = 30  # 30 seconds

_ITERATION_LIMIT = 100_000

#####
# Indexing Configs
#####
# 注意：目前只在 Confluence 和 Google Drive Connector 中支持。
# 目前也只覆盖部分失败场景（Confluence 处理 API 调用失败，Google
# Drive 处理拉文件或解析文件时的失败）。
CONTINUE_ON_CONNECTOR_FAILURE = os.environ.get("CONTINUE_ON_CONNECTOR_FAILURE", "").lower() not in ["false", ""]


#####
# Confluence Connector Configs
#####

CONFLUENCE_CONNECTOR_LABELS_TO_SKIP = [ignored_tag for ignored_tag in os.environ.get("CONFLUENCE_CONNECTOR_LABELS_TO_SKIP", "").split(",") if ignored_tag]

# 避免抓取已归档页面。
CONFLUENCE_CONNECTOR_INDEX_ARCHIVED_PAGES = os.environ.get("CONFLUENCE_CONNECTOR_INDEX_ARCHIVED_PAGES", "").lower() == "true"

# 超过该大小的附件不会被拉取（单位：字节）。
CONFLUENCE_CONNECTOR_ATTACHMENT_SIZE_THRESHOLD = int(os.environ.get("CONFLUENCE_CONNECTOR_ATTACHMENT_SIZE_THRESHOLD", 10 * 1024 * 1024))
# 超过该字符数的附件不会被索引，用于避免超大文件拖慢或卡住索引。
# 200,000 字符大约相当于 100 页 Google Docs 文档。
CONFLUENCE_CONNECTOR_ATTACHMENT_CHAR_COUNT_THRESHOLD = int(os.environ.get("CONFLUENCE_CONNECTOR_ATTACHMENT_CHAR_COUNT_THRESHOLD", 200_000))

_RAW_CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE = os.environ.get("CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE", "")
CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE = cast(
    list[dict[str, str]] | None,
    (json.loads(_RAW_CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE) if _RAW_CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE else None),
)

# 以相对 UTC 的小时偏移量填写（-24 < val < 24）。
# 该配置会全局生效，未来更合理的方向可能是改成按 Connector 配置。
# 这是因为不同 Connector 可能处在不同时区。
# 默认情况下，我们假设用户本地时区比 UTC 更可能是正确的。
# 例如配置用户的时区，或服务器默认时区，通常都比强行使用 UTC 更可靠。
# https://developer.atlassian.com/cloud/confluence/cql-fields/#created
CONFLUENCE_TIMEZONE_OFFSET = float(os.environ.get("CONFLUENCE_TIMEZONE_OFFSET", get_current_tz_offset()))

CONFLUENCE_SYNC_TIME_BUFFER_SECONDS = int(os.environ.get("CONFLUENCE_SYNC_TIME_BUFFER_SECONDS", ONE_DAY))

GOOGLE_DRIVE_SYNC_TIME_BUFFER_SECONDS = int(os.environ.get("GOOGLE_DRIVE_SYNC_TIME_BUFFER_SECONDS", ONE_DAY))

GOOGLE_DRIVE_CONNECTOR_SIZE_THRESHOLD = int(os.environ.get("GOOGLE_DRIVE_CONNECTOR_SIZE_THRESHOLD", 10 * 1024 * 1024))

JIRA_CONNECTOR_LABELS_TO_SKIP = [ignored_tag for ignored_tag in os.environ.get("JIRA_CONNECTOR_LABELS_TO_SKIP", "").split(",") if ignored_tag]
JIRA_CONNECTOR_MAX_TICKET_SIZE = int(os.environ.get("JIRA_CONNECTOR_MAX_TICKET_SIZE", 100 * 1024))
JIRA_SYNC_TIME_BUFFER_SECONDS = int(os.environ.get("JIRA_SYNC_TIME_BUFFER_SECONDS", ONE_MINUTE))
JIRA_TIMEZONE_OFFSET = float(os.environ.get("JIRA_TIMEZONE_OFFSET", get_current_tz_offset()))

OAUTH_SLACK_CLIENT_ID = os.environ.get("OAUTH_SLACK_CLIENT_ID", "")
OAUTH_SLACK_CLIENT_SECRET = os.environ.get("OAUTH_SLACK_CLIENT_SECRET", "")
OAUTH_CONFLUENCE_CLOUD_CLIENT_ID = os.environ.get("OAUTH_CONFLUENCE_CLOUD_CLIENT_ID", "")

OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET = os.environ.get("OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET", "")

OAUTH_JIRA_CLOUD_CLIENT_ID = os.environ.get("OAUTH_JIRA_CLOUD_CLIENT_ID", "")
OAUTH_JIRA_CLOUD_CLIENT_SECRET = os.environ.get("OAUTH_JIRA_CLOUD_CLIENT_SECRET", "")
OAUTH_GOOGLE_DRIVE_CLIENT_ID = os.environ.get("OAUTH_GOOGLE_DRIVE_CLIENT_ID", "")
OAUTH_GOOGLE_DRIVE_CLIENT_SECRET = os.environ.get("OAUTH_GOOGLE_DRIVE_CLIENT_SECRET", "")
GOOGLE_DRIVE_WEB_OAUTH_REDIRECT_URI = os.environ.get("GOOGLE_DRIVE_WEB_OAUTH_REDIRECT_URI", "http://localhost:9380/v1/connector/google-drive/oauth/web/callback")
GMAIL_WEB_OAUTH_REDIRECT_URI = os.environ.get("GMAIL_WEB_OAUTH_REDIRECT_URI", "http://localhost:9380/v1/connector/gmail/oauth/web/callback")

CONFLUENCE_OAUTH_TOKEN_URL = "https://auth.atlassian.com/oauth/token"
RATE_LIMIT_MESSAGE_LOWERCASE = "Rate limit exceeded".lower()

_DEFAULT_PAGINATION_LIMIT = 1000

_PROBLEMATIC_EXPANSIONS = "body.storage.value"
_REPLACEMENT_EXPANSIONS = "body.view.value"

BOX_WEB_OAUTH_REDIRECT_URI = os.environ.get("BOX_WEB_OAUTH_REDIRECT_URI", "http://localhost:9380/v1/connector/box/oauth/web/callback")

GITHUB_CONNECTOR_BASE_URL = os.environ.get("GITHUB_CONNECTOR_BASE_URL") or None


class HtmlBasedConnectorTransformLinksStrategy(str, Enum):
    # 完全移除链接。
    STRIP = "strip"
    # 把 HTML 链接转成 Markdown 链接。
    MARKDOWN = "markdown"


HTML_BASED_CONNECTOR_TRANSFORM_LINKS_STRATEGY = os.environ.get(
    "HTML_BASED_CONNECTOR_TRANSFORM_LINKS_STRATEGY",
    HtmlBasedConnectorTransformLinksStrategy.STRIP,
)

PARSE_WITH_TRAFILATURA = os.environ.get("PARSE_WITH_TRAFILATURA", "").lower() == "true"

WEB_CONNECTOR_IGNORED_CLASSES = os.environ.get("WEB_CONNECTOR_IGNORED_CLASSES", "sidebar,footer").split(",")
WEB_CONNECTOR_IGNORED_ELEMENTS = os.environ.get("WEB_CONNECTOR_IGNORED_ELEMENTS", "nav,footer,meta,script,style,symbol,aside").split(",")

AIRTABLE_CONNECTOR_SIZE_THRESHOLD = int(os.environ.get("AIRTABLE_CONNECTOR_SIZE_THRESHOLD", 10 * 1024 * 1024))

ASANA_CONNECTOR_SIZE_THRESHOLD = int(os.environ.get("ASANA_CONNECTOR_SIZE_THRESHOLD", 10 * 1024 * 1024))

IMAP_CONNECTOR_SIZE_THRESHOLD = int(os.environ.get("IMAP_CONNECTOR_SIZE_THRESHOLD", 10 * 1024 * 1024))

ZENDESK_CONNECTOR_SKIP_ARTICLE_LABELS = os.environ.get("ZENDESK_CONNECTOR_SKIP_ARTICLE_LABELS", "").split(",")

_USER_NOT_FOUND = "Unknown Confluence User"

_COMMENT_EXPANSION_FIELDS = ["body.storage.value"]

_ATTACHMENT_EXPANSION_FIELDS = [
    "version",
    "space",
    "metadata.labels",
]

_RESTRICTIONS_EXPANSION_FIELDS = [
    "space",
    "restrictions.read.restrictions.user",
    "restrictions.read.restrictions.group",
    "ancestors.restrictions.read.restrictions.user",
    "ancestors.restrictions.read.restrictions.group",
]


_SLIM_DOC_BATCH_SIZE = 5000
