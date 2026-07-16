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
第三方登录客户端工厂
================================================================================

【这个文件是干什么的？】
  根据登录渠道配置创建对应的认证客户端，统一支持通用 OAuth2、OIDC 和 GitHub 登录。

【在项目中的角色】
  - 作为 `api.apps.auth` 包的统一入口，向上层隐藏不同协议客户端的差异。
  - 把配置里的 `type` / `issuer` 转成具体客户端实例，供登录回调流程直接使用。

【几个初学者需要知道的概念】
  - OAuth2：常见的第三方授权协议，用授权码换取访问令牌。
  - OIDC：建立在 OAuth2 之上的身份协议，通常会额外返回 `id_token`。
  - 工厂函数：调用方只传配置，不必自己判断该实例化哪个客户端类。

【谁调用它？】
  - `api/apps/restful_apis/user_api.py` 中的 OAuth 登录与回调逻辑。
================================================================================
"""

from .oauth import OAuthClient
from .oidc import OIDCClient
from .github import GithubOAuthClient


CLIENT_TYPES = {"oauth2": OAuthClient, "oidc": OIDCClient, "github": GithubOAuthClient}


def get_auth_client(config) -> OAuthClient:
    """根据配置字典创建对应的登录客户端实例。

:param config: 至少包含 client_id / client_secret / redirect_uri 等；
               还可含 type（oauth2|oidc|github）。若未指定 type：
               有 issuer 字段则判为 oidc，否则 oauth2。
:return: OAuthClient 或其子类实例
:raises ValueError: type 不支持时抛出"""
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
