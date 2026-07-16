"""
================================================================================
集中定义 Google 相关 Connector 共享的 scope、凭证字段名和少量前端交互模板常量。
================================================================================

【这个文件是干什么的？】
  集中定义 Google 相关 Connector 共享的 scope、凭证字段名和少量前端交互模板常量。

【在项目中的角色】
  它把 Google 认证/授权链路中反复使用的魔法字符串统一收口。

【几个初学者需要知道的概念】
  - scope 决定 OAuth / Service Account 能访问哪些 API 能力。
  - 数据库里保存的凭证字段名需要稳定，否则上下游无法互通。
  - 弹窗模板主要服务于 Web OAuth 完成后的前端提示。

【谁调用它？】
  `google_util` 下的认证与 OAuth 模块，以及 Google Drive/Gmail Connector。
================================================================================
"""

from enum import Enum

from common.data_source.config import DocumentSource

SLIM_BATCH_SIZE = 500
# NOTE: do not need https://www.googleapis.com/auth/documents.readonly
# this is counted under `/auth/drive.readonly`
GOOGLE_SCOPES = {
    DocumentSource.GOOGLE_DRIVE: [
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/drive.metadata.readonly",
        "https://www.googleapis.com/auth/admin.directory.group.readonly",
        "https://www.googleapis.com/auth/admin.directory.user.readonly",
    ],
    DocumentSource.GMAIL: [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/admin.directory.user.readonly",
        "https://www.googleapis.com/auth/admin.directory.group.readonly",
    ],
}


# 这是 OAuth token 字段。
DB_CREDENTIALS_DICT_TOKEN_KEY = "google_tokens"
# 这是 service account key 字段。
DB_CREDENTIALS_DICT_SERVICE_ACCOUNT_KEY = "google_service_account_key"
# 这是两类认证方式都会保存的邮箱字段。
DB_CREDENTIALS_PRIMARY_ADMIN_KEY = "google_primary_admin"


# https://developers.google.com/workspace/guides/create-credentials
# 内部定义的认证方式类型。
# 取值必须是 `oauth_interactive` 或 `uploaded`。
# 用于区分凭证是通过哪种方式创建出来的，
# 也用于决定后续允许用户执行哪些操作。
DB_CREDENTIALS_AUTHENTICATION_METHOD = "authentication_method"


class GoogleOAuthAuthenticationMethod(str, Enum):
    OAUTH_INTERACTIVE = "oauth_interactive"
    UPLOADED = "uploaded"


USER_FIELDS = "nextPageToken, users(primaryEmail)"


# 错误消息片段常量。
MISSING_SCOPES_ERROR_STR = "client not authorized for any of the scopes requested"
SCOPE_INSTRUCTIONS = ""


WEB_OAUTH_POPUP_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      background: #f8fafc;
      color: #0f172a;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 100vh;
      margin: 0;
    }}
    .card {{
      background: white;
      padding: 32px;
      border-radius: 12px;
      box-shadow: 0 8px 30px rgba(15, 23, 42, 0.1);
      max-width: 420px;
      text-align: center;
    }}
    h1 {{
      font-size: 1.5rem;
      margin-bottom: 12px;
    }}
    p {{
      font-size: 0.95rem;
      line-height: 1.5;
    }}
  </style>
</head>
<body>
  <div class="card">
    <h1>{heading}</h1>
    <p>{message}</p>
    <p>You can close this window.</p>
  </div>
  <script>
    (function(){{
      if (window.opener) {{
        window.opener.postMessage({payload_json}, "*");
      }}
      {auto_close}
    }})();
  </script>
</body>
</html>
"""
