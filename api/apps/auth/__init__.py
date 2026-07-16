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
第三方登录客户端工厂（OAuth2 / OIDC / GitHub）
================================================================================

【这个包是干什么的？】
  Web 控制台支持「用 GitHub / 企业 OIDC / 通用 OAuth2 登录」。
  真正发 HTTP 请求换 token、拉用户信息的代码在本目录各文件里；
  本文件提供统一入口 ``get_auth_client(config)``：根据配置里的 type
  选出对应客户端类并实例化。

【和路由的关系】
  登录跳转、回调接口在 ``restful_apis/user_api.py``（前缀 /api/v1/auth/...）。
  那些路由拿到配置后调用这里的工厂，再走 OAuth 授权码流程。

【三种 type】
  - oauth2 ：通用 OAuth 2.0（authorization_url / token_url / userinfo_url 手动配）
  - oidc   ：OpenID Connect（用 issuer 自动发现端点）
  - github ：GitHub 专用（端点写死，并额外拉邮箱列表）
================================================================================
"""

from .oauth import OAuthClient
from .oidc import OIDCClient
from .github import GithubOAuthClient


# type 字符串 → 客户端类。配置里写 "github" 就会用 GithubOAuthClient
CLIENT_TYPES = {
    "oauth2": OAuthClient,
    "oidc": OIDCClient,
    "github": GithubOAuthClient
}


def get_auth_client(config)->OAuthClient:
    """根据配置字典创建对应的登录客户端实例。

    :param config: 至少包含 client_id / client_secret / redirect_uri 等；
                   还可含 type（oauth2|oidc|github）。若未指定 type：
                   有 issuer 字段则判为 oidc，否则 oauth2。
    :return: OAuthClient 或其子类实例
    :raises ValueError: type 不支持时抛出
    """
    channel_type = str(config.get("type", "")).lower()
    if channel_type == "":
        # 没写 type 时根据是否配置了 issuer 自动推断
        if config.get("issuer"):
            channel_type = "oidc"
        else:
            channel_type = "oauth2"
    client_class = CLIENT_TYPES.get(channel_type)
    if not client_class:
        raise ValueError(f"Unsupported type: {channel_type}")

    return client_class(config)
