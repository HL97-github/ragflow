#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#


"""
================================================================================
GitHub OAuth 登录客户端
================================================================================

【这个文件是干什么的？】
  实现 GitHub 专用的 OAuth 登录客户端，负责补齐 GitHub 固定端点，并在换到访问令牌后拉取用户资料与主邮箱。

【在项目中的角色】
  - 继承通用 `OAuthClient`，复用授权码换令牌与通用用户信息归一化流程。
  - 处理 GitHub 的特殊点：`/user` 接口不一定直接返回邮箱，需要额外请求 `/user/emails`。

【几个初学者需要知道的概念】
  - GitHub OAuth 的授权端点、换令牌端点和用户信息端点都是固定地址。
  - GitHub 邮箱可能有多个，通常需要挑出 `primary` 邮箱作为登录邮箱。
  - `scope=user:email` 表示允许应用读取用户邮箱信息。

【谁调用它？】
  - `api/apps/auth/__init__.py` 中的 `get_auth_client()` 工厂函数。
================================================================================
"""

from common.http_client import async_request, sync_request
from .oauth import OAuthClient, UserInfo


class GithubOAuthClient(OAuthClient):
    def __init__(self, config):
        """填入 GitHub 固定端点与 scope=user:email，再调用父类初始化。"""
        config.update(
            {
                "authorization_url": "https://github.com/login/oauth/authorize",
                "token_url": "https://github.com/login/oauth/access_token",
                "userinfo_url": "https://api.github.com/user",
                "scope": "user:email",
            }
        )
        super().__init__(config)

    def fetch_user_info(self, access_token, **kwargs):
        """
        同步获取 GitHub 用户信息。
        """
        user_info = {}
        try:
            headers = {"Authorization": f"Bearer {access_token}"}
            response = sync_request("GET", self.userinfo_url, headers=headers, timeout=self.http_request_timeout)
            response.raise_for_status()
            user_info.update(response.json())
            email_response = sync_request("GET", self.userinfo_url + "/emails", headers=headers, timeout=self.http_request_timeout)
            email_response.raise_for_status()
            email_info = email_response.json()
            user_info["email"] = next((email for email in email_info if email["primary"]), None)["email"]
            return self.normalize_user_info(user_info)
        except Exception as e:
            raise ValueError(f"Failed to fetch github user info: {e}")

    async def async_fetch_user_info(self, access_token, **kwargs):
        """使用 httpx 的 `fetch_user_info` 异步版本。"""
        user_info = {}
        headers = {"Authorization": f"Bearer {access_token}"}
        try:
            response = await async_request(
                "GET",
                self.userinfo_url,
                headers=headers,
                timeout=self.http_request_timeout,
            )
            response.raise_for_status()
            user_info.update(response.json())

            email_response = await async_request(
                "GET",
                self.userinfo_url + "/emails",
                headers=headers,
                timeout=self.http_request_timeout,
            )
            email_response.raise_for_status()
            email_info = email_response.json()
            user_info["email"] = next((email for email in email_info if email["primary"]), None)["email"]
            return self.normalize_user_info(user_info)
        except Exception as e:
            raise ValueError(f"Failed to fetch github user info: {e}")

    def normalize_user_info(self, user_info):
        """规范化用户info。"""
        email = user_info.get("email")
        username = user_info.get("login", str(email).split("@")[0])
        nickname = user_info.get("name", username)
        avatar_url = user_info.get("avatar_url", "")
        return UserInfo(email=email, username=username, nickname=nickname, avatar_url=avatar_url)
