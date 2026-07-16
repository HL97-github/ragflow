"""
================================================================================
统一导出 `common.data_source` 包对外暴露的 Connector、核心数据模型和常用异常。
================================================================================

【这个文件是干什么的？】
  统一导出 `common.data_source` 包对外暴露的 Connector、核心数据模型和常用异常。

【在项目中的角色】
  它是数据源接入层的公共入口，方便上层代码以统一路径导入常见 Connector 与基础类型。

【几个初学者需要知道的概念】
  - Connector 表示一个外部系统的数据拉取实现。
  - `Document`、`TextSection`、`ImageSection` 是连接器产出的标准结构。
  - 连接器异常主要用于凭证缺失、配置校验和权限不足等场景。

【谁调用它？】
  API 配置流程、索引任务装配代码，以及需要通过统一入口引用数据源能力的模块。
================================================================================
"""

# 致谢：该目录中的部分实现参考了 https://github.com/onyx-dot-app/onyx ，原文件声明适用 MIT Expat 许可证。

from .blob_connector import BlobStorageConnector
from .rss_connector import RSSConnector
from .slack_connector import SlackConnector
from .gmail_connector import GmailConnector
from .notion_connector import NotionConnector
from .confluence_connector import ConfluenceConnector
from .discord_connector import DiscordConnector
from .dropbox_connector import DropboxConnector
from .google_drive.connector import GoogleDriveConnector
from .jira.connector import JiraConnector
from .sharepoint_connector import SharePointConnector
from .onedrive_connector import OneDriveConnector
from .outlook_connector import OutlookConnector
from .salesforce_connector import SalesforceConnector
from .azure_blob_connector import AzureBlobConnector
from .teams_connector import TeamsConnector
from .moodle_connector import MoodleConnector
from .airtable_connector import AirtableConnector
from .dingtalk_ai_table_connector import DingTalkAITableConnector
from .asana_connector import AsanaConnector
from .imap_connector import ImapConnector
from .zendesk_connector import ZendeskConnector
from .seafile_connector import SeaFileConnector
from .rdbms_connector import RDBMSConnector
from .bigquery_connector import BigQueryConnector
from .webdav_connector import WebDAVConnector
from .rest_api_connector import RestAPIConnector
from .config import BlobType, DocumentSource
from .models import Document, TextSection, ImageSection, BasicExpertInfo
from .exceptions import ConnectorMissingCredentialError, ConnectorValidationError, CredentialExpiredError, InsufficientPermissionsError, UnexpectedValidationError

__all__ = [
    "BlobStorageConnector",
    "RSSConnector",
    "SlackConnector",
    "GmailConnector",
    "NotionConnector",
    "ConfluenceConnector",
    "DiscordConnector",
    "DropboxConnector",
    "GoogleDriveConnector",
    "JiraConnector",
    "SharePointConnector",
    "OneDriveConnector",
    "OutlookConnector",
    "SalesforceConnector",
    "AzureBlobConnector",
    "TeamsConnector",
    "MoodleConnector",
    "BlobType",
    "DocumentSource",
    "Document",
    "TextSection",
    "ImageSection",
    "BasicExpertInfo",
    "ConnectorMissingCredentialError",
    "ConnectorValidationError",
    "CredentialExpiredError",
    "InsufficientPermissionsError",
    "UnexpectedValidationError",
    "AirtableConnector",
    "AsanaConnector",
    "ImapConnector",
    "ZendeskConnector",
    "SeaFileConnector",
    "RDBMSConnector",
    "BigQueryConnector",
    "WebDAVConnector",
    "DingTalkAITableConnector",
    "RestAPIConnector",
]
