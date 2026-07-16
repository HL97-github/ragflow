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
通用 OAuth 2.0 登录客户端
================================================================================

【这个文件是干什么的？】
  提供授权码模式下的通用 OAuth2 客户端实现，包括拼授权地址、用授权码换访问令牌、拉取用户信息，以及把厂商字段整理成统一的 `UserInfo`。

【在项目中的角色】
  - 作为第三方登录接入的基础实现，被 GitHub 与 OIDC 客户端继承。
  - 为上层登录流程提供同步与异步两套调用方式，避免阻塞 Quart 事件循环。

【几个初学者需要知道的概念】
  - 授权码模式：先跳到第三方授权页，回调拿到 `code`，再向令牌端点换 `access_token`。
  - `UserInfo`：项目内部统一的第三方用户信息结构，屏蔽各平台字段差异。
  - Bearer Token：调用用户信息接口时放在 `Authorization` 头里的访问令牌。

【谁调用它？】
  - `api/apps/auth/__init__.py` 的客户端工厂。
  - `github.py`、`oidc.py` 等具体登录客户端子类。
================================================================================
"""


import urllib.parse
from common.http_client import async_request, sync_request


class UserInfo:
    """规范化后的第三方用户信息，供登录落库使用。"""

    def __init__(self, email, username, nickname, avatar_url):
        """从配置字典读取 client_id、各 URL、redirect_uri、可选 scope。"""
        self.email = email
        self.username = username
        self.nickname = nickname
        self.avatar_url = avatar_url

    def to_dict(self):
        """转成普通 dict，方便 JSON 序列化或合并字段。"""
        return {key: value for key, value in self.__dict__.items()}


class OAuthClient:
    """通用 OAuth2 授权码客户端。"""

    def __init__(self, config):
        """从配置字典读取 client_id、各 URL、redirect_uri、可选 scope。"""
        self.client_id = config["client_id"]
        self.client_secret = config["client_secret"]
        self.authorization_url = config["authorization_url"]
        self.token_url = config["token_url"]
        self.userinfo_url = config["userinfo_url"]
        self.redirect_uri = config["redirect_uri"]
        self.scope = config.get("scope", None)

        self.http_request_timeout = 7

    def get_authorization_url(self, state=None):
        """拼出「让用户去第三方登录」的完整 URL（含 client_id、redirect_uri 等查询参数）。

        ``state`` 建议传随机串，回调时校验，防止 CSRF。
        """
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
        }
        if self.scope:
            params["scope"] = self.scope
        if state:
            params["state"] = state
        authorization_url = f"{self.authorization_url}?{urllib.parse.urlencode(params)}"
        return authorization_url

    def exchange_code_for_token(self, code):
        """用授权码 ``code`` 向 token_url POST，换取 access_token（同步）。"""
        try:
            payload = {"client_id": self.client_id, "client_secret": self.client_secret, "code": code, "redirect_uri": self.redirect_uri, "grant_type": "authorization_code"}
            response = sync_request(
                "POST",
                self.token_url,
                data=payload,
                headers={"Accept": "application/json"},
                timeout=self.http_request_timeout,
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise ValueError(f"Failed to exchange authorization code for token: {e}")

    async def async_exchange_code_for_token(self, code):
        """``exchange_code_for_token`` 的异步版本（避免阻塞 Quart 事件循环）。"""
        payload = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": self.redirect_uri,
            "grant_type": "authorization_code",
        }
        try:
            response = await async_request(
                "POST",
                self.token_url,
                data=payload,
                headers={"Accept": "application/json"},
                timeout=self.http_request_timeout,
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise ValueError(f"Failed to exchange authorization code for token: {e}")

    def fetch_user_info(self, access_token, **kwargs):
        """携带 Bearer token 请求 userinfo_url，再 ``normalize_user_info``（同步）。"""
        try:
            headers = {"Authorization": f"Bearer {access_token}"}
            response = sync_request("GET", self.userinfo_url, headers=headers, timeout=self.http_request_timeout)
            response.raise_for_status()
            user_info = response.json()
            return self.normalize_user_info(user_info)
        except Exception as e:
            raise ValueError(f"Failed to fetch user info: {e}")

    async def async_fetch_user_info(self, access_token, **kwargs):
        """``fetch_user_info`` 的异步版本。"""
        headers = {"Authorization": f"Bearer {access_token}"}
        try:
            response = await async_request(
                "GET",
                self.userinfo_url,
                headers=headers,
                timeout=self.http_request_timeout,
            )
            response.raise_for_status()
            user_info = response.json()
            return self.normalize_user_info(user_info)
        except Exception as e:
            raise ValueError(f"Failed to fetch user info: {e}")

    def normalize_user_info(self, user_info):
        """把各厂商五花八门的字段名，收成统一的 ``UserInfo``。"""
        email = user_info.get("email")
        username = user_info.get("username", str(email).split("@")[0])
        nickname = user_info.get("nickname", username)
        avatar_url = user_info.get("avatar_url", None)
        if avatar_url is None:
            avatar_url = user_info.get("picture", "")
        return UserInfo(email=email, username=username, nickname=nickname, avatar_url=avatar_url)
