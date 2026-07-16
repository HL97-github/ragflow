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
OIDC（OpenID Connect）登录客户端
================================================================================

【这个文件是干什么的？】
  实现企业单点登录常用的 OIDC 客户端：自动发现授权端点、拉取 JWKS、公钥验签 `id_token`，并合并 `userinfo` 返回的用户资料。

【在项目中的角色】
  - 在通用 OAuth2 客户端之上增加 OIDC 的发现、验签与身份声明解析能力。
  - 为 Keycloak、Okta、Azure AD 等企业身份提供方提供统一接入方式。

【几个初学者需要知道的概念】
  - OIDC 是 OAuth2 的身份层扩展，除了访问令牌，还常返回 `id_token`。
  - `issuer/.well-known/openid-configuration` 是标准发现地址，可自动拿到各类端点。
  - JWKS 是身份提供方公布的公钥集合，验签 `id_token` 时会用到。

【谁调用它？】
  - `api/apps/auth/__init__.py` 的客户端工厂。
  - `api/apps/restful_apis/user_api.py` 中的 OAuth/OIDC 回调流程。
================================================================================
"""

import jwt
from common.http_client import sync_request
from .oauth import OAuthClient


# 这里列出 OIDC `id_token` 允许接受的非对称签名算法。
# 我们故意排除了对称 HMAC 算法（HS*）：因为验签用的是从提供方
# JWKS 拉下来的非对称公钥，如果错误地接受 HS256，攻击者就可能
# 直接拿公钥字节做 HMAC 签名来伪造令牌，形成经典的 RSA/HMAC
# 算法混淆攻击（CWE-347）。同理，`none` 也必须排除，因为它会
# 彻底关闭签名校验。
_ALLOWED_OIDC_SIGNING_ALGS = frozenset(
    {
        "RS256",
        "RS384",
        "RS512",
        "ES256",
        "ES384",
        "ES512",
        "PS256",
        "PS384",
        "PS512",
        "EdDSA",
    }
)

# OIDC Core 1.0 第 2 节把 RS256 规定为默认的 `id_token_signing_alg`，
# 因此当提供方的发现文档没有声明
# `id_token_signing_alg_values_supported`，或者只声明了不在安全白名单
# 里的算法时，这里就安全回退到 RS256。
_DEFAULT_OIDC_SIGNING_ALGS = ("RS256",)


def _resolve_id_token_signing_algs(metadata):
    """返回传给 ``jwt.decode(..., algorithms=...)`` 的算法列表。

    会把提供方声明的 ``id_token_signing_alg_values_supported`` 与
    :data:`_ALLOWED_OIDC_SIGNING_ALGS` 取交集；如果对方没有声明该字段，
    或者只声明了不在安全白名单里的算法，则回退到
    :data:`_DEFAULT_OIDC_SIGNING_ALGS`。关键点是：这里始终回退到 RS256，
    而不是在验签时盲目信任 JWT 头里自报的算法。
    """
    advertised = metadata.get("id_token_signing_alg_values_supported") or []
    if not isinstance(advertised, (list, tuple)):
        advertised = []
    safe = [a for a in advertised if isinstance(a, str) and a in _ALLOWED_OIDC_SIGNING_ALGS]
    return safe or list(_DEFAULT_OIDC_SIGNING_ALGS)


class OIDCClient(OAuthClient):
    def __init__(self, config):
        """用 issuer 拉取 OIDC 元数据，补全 authorization_url / token_url 等后再初始化父类。"""
        self.issuer = config.get("issuer")
        if not self.issuer:
            raise ValueError("Missing issuer in configuration.")

        oidc_metadata = self._load_oidc_metadata(self.issuer)
        config.update(
            {
                "issuer": oidc_metadata["issuer"],
                "jwks_uri": oidc_metadata["jwks_uri"],
                "authorization_url": oidc_metadata["authorization_endpoint"],
                "token_url": oidc_metadata["token_endpoint"],
                "userinfo_url": oidc_metadata["userinfo_endpoint"],
            }
        )

        super().__init__(config)
        self.issuer = config["issuer"]
        self.jwks_uri = config["jwks_uri"]
        # 在构造阶段就把允许接受的 ID Token 签名算法固定下来，
        # 且只信任“提供方元数据 + 本地安全白名单”这两个来源。
        # 这样 :meth:`parse_id_token` 在验签时就不会被攻击者可控的
        # JWT 头部误导（CWE-345 / CWE-347）。
        self.id_token_signing_algs = _resolve_id_token_signing_algs(oidc_metadata)

    @staticmethod
    def _load_oidc_metadata(issuer):
        """
        从 `/.well-known/openid-configuration` 拉取 OIDC 元数据。
        """
        try:
            metadata_url = f"{issuer}/.well-known/openid-configuration"
            response = sync_request("GET", metadata_url, timeout=7)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise ValueError(f"Failed to fetch OIDC metadata: {e}")

    def parse_id_token(self, id_token):
        """解析并验签 OIDC ID Token（JWT）。

步骤简述：读 JWT 头拿到算法 → 从 jwks_uri 取公钥 → decode 并校验
audience(=client_id) 与 issuer。"""
        try:
            # 使用 PyJWT 的 `PyJWKClient` 拉取 JWKS，并找到对应的签名公钥。
            # 它会在内部读取 JWT 头里的 `kid` 来查找密钥；这是可以接受的，
            # 因为 `kid` 只是“选哪把钥匙”，真正的安全性仍由签名校验来保证。
            jwks_cli = jwt.PyJWKClient(self.jwks_uri)
            signing_key = jwks_cli.get_signing_key_from_jwt(id_token).key

            # 按前面固定下来的安全算法白名单进行解码和验签。
            decoded_token = jwt.decode(
                id_token,
                key=signing_key,
                algorithms=list(self.id_token_signing_algs),
                audience=str(self.client_id),
                issuer=self.issuer,
            )
            return decoded_token
        except Exception as e:
            raise ValueError(f"Error parsing ID Token: {e}")

    def fetch_user_info(self, access_token, id_token=None, **kwargs):
        """
        获取用户信息，并把 `id_token` 与 `userinfo` 结果合并。
        """
        user_info = {}
        if id_token:
            user_info = self.parse_id_token(id_token)
        user_info.update(super().fetch_user_info(access_token).to_dict())
        return self.normalize_user_info(user_info)

    async def async_fetch_user_info(self, access_token, id_token=None, **kwargs):
        """处理asyncfetch用户info。"""
        user_info = {}
        if id_token:
            user_info = self.parse_id_token(id_token)
        user_info.update((await super().async_fetch_user_info(access_token)).to_dict())
        return self.normalize_user_info(user_info)

    def normalize_user_info(self, user_info):
        """规范化用户info。"""
        return super().normalize_user_info(user_info)
