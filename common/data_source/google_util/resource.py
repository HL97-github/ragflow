"""
================================================================================
封装 Google API service 对象的创建过程，并提供可在 token 过期后自动刷新重试的调用包装。
================================================================================

【这个文件是干什么的？】
  封装 Google API service 对象的创建过程，并提供可在 token 过期后自动刷新重试的调用包装。

【在项目中的角色】
  它让上层不必关心 `build()`、用户代理（subject）和 `RefreshError` 的处理细节。

【几个初学者需要知道的概念】
  - Google SDK 的 service 对象是按产品和版本构建的。
  - Service Account 场景下常需要 `with_subject()` 代表某个用户执行。
  - token 过期时，最容易在最终 `execute()` 调用处暴露出来。

【谁调用它？】
  Google Drive / Docs / Admin / Gmail 相关 Connector 与工具函数。
================================================================================
"""

import logging
from collections.abc import Callable
from typing import Any

from google.auth.exceptions import RefreshError  # type: ignore
from google.oauth2.credentials import Credentials as OAuthCredentials  # type: ignore  # type: ignore
from google.oauth2.service_account import Credentials as ServiceAccountCredentials  # type: ignore  # type: ignore
from googleapiclient.discovery import (
    Resource,  # type: ignore
    build,  # type: ignore
)


class GoogleDriveService(Resource):
    pass


class GoogleDocsService(Resource):
    pass


class AdminService(Resource):
    pass


class GmailService(Resource):
    pass


class RefreshableDriveObject:
    """
    调用 Google Drive service 的检索函数时，常会层层访问 service 对象的方法
    （例如 `files().list()`），而 access token 过期时，往往会在这些链式调用的最后阶段
    触发 `RefreshError`。
    这个包装器会把“刷新 token 并重试”的能力沿着调用链传递下去，直到最终真正执行 `execute()`。
    """

    def __init__(
        self,
        call_stack: Callable[[ServiceAccountCredentials | OAuthCredentials], Any],
        creds: ServiceAccountCredentials | OAuthCredentials,
        creds_getter: Callable[..., ServiceAccountCredentials | OAuthCredentials],
    ):
        self.call_stack = call_stack
        self.creds = creds
        self.creds_getter = creds_getter

    def __getattr__(self, name: str) -> Any:
        if name == "execute":
            return self.make_refreshable_execute()
        return RefreshableDriveObject(
            lambda creds: getattr(self.call_stack(creds), name),
            self.creds,
            self.creds_getter,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return RefreshableDriveObject(
            lambda creds: self.call_stack(creds)(*args, **kwargs),
            self.creds,
            self.creds_getter,
        )

    def make_refreshable_execute(self) -> Callable:
        def execute(*args: Any, **kwargs: Any) -> Any:
            try:
                return self.call_stack(self.creds).execute(*args, **kwargs)
            except RefreshError as e:
                logging.warning(f"RefreshError, going to attempt a creds refresh and retry: {e}")
                # Refresh the access token
                self.creds = self.creds_getter()
                return self.call_stack(self.creds).execute(*args, **kwargs)

        return execute


def _get_google_service(
    service_name: str,
    service_version: str,
    creds: ServiceAccountCredentials | OAuthCredentials,
    user_email: str | None = None,
) -> GoogleDriveService | GoogleDocsService | AdminService | GmailService:
    service: Resource
    if isinstance(creds, ServiceAccountCredentials):
        # 参考：Google Service Account 相关错误码说明。
        creds = creds.with_subject(user_email)
        service = build(
            service_name,
            service_version,
            credentials=creds,
            cache_discovery=False,
        )
    elif isinstance(creds, OAuthCredentials):
        service = build(
            service_name,
            service_version,
            credentials=creds,
            cache_discovery=False,
        )

    return service


def get_google_docs_service(
    creds: ServiceAccountCredentials | OAuthCredentials,
    user_email: str | None = None,
) -> GoogleDocsService:
    return _get_google_service("docs", "v1", creds, user_email)


def get_drive_service(
    creds: ServiceAccountCredentials | OAuthCredentials,
    user_email: str | None = None,
) -> GoogleDriveService:
    return _get_google_service("drive", "v3", creds, user_email)


def get_admin_service(
    creds: ServiceAccountCredentials | OAuthCredentials,
    user_email: str | None = None,
) -> AdminService:
    return _get_google_service("admin", "directory_v1", creds, user_email)


def get_gmail_service(
    creds: ServiceAccountCredentials | OAuthCredentials,
    user_email: str | None = None,
) -> GmailService:
    return _get_google_service("gmail", "v1", creds, user_email)
