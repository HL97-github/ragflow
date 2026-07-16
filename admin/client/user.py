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
管理端 CLI 用户鉴权辅助
================================================================================

【这个文件是干什么的？】
  这个文件封装 CLI 登录与注册时用到的用户鉴权辅助逻辑，
  包括密码加密、用户注册请求，以及登录后令牌提取。

【在项目中的角色】
  - 作为 `admin/client/` 下与用户鉴权直接相关的辅助模块。
  - 为 CLI 提供注册、登录、密码加密和鉴权异常处理等公共能力。
  - 把登录注册接口的细节从交互层和命令执行层中拆分出来。

【几个初学者需要知道的概念】
  - `AuthException` 用来表示注册、登录或加密流程中的鉴权异常。
  - `encrypt_password()` 会先用公钥加密明文密码，再用于后续请求。
  - `register_user()` 与 `login_user()` 分别对应注册和登录接口调用。
  - 登录成功后通常需要从响应头中提取 `Authorization` 令牌。

【谁调用它？】
  - `ragflow_cli.py` 会调用这里的登录辅助逻辑处理用户会话。
  - `ragflow_client.py` 也会复用这里的密码加密和登录能力。
================================================================================
"""

from http_client import HttpClient


class AuthException(Exception):
    """
    做什么：
        表示注册、登录或密码加密阶段发生的鉴权异常。
    
    参数：
        无。
    
    返回：
        无；该文档字符串描述的是类型本身，实例返回值见其方法说明。
    """
    def __init__(self, message, code=401):
        """
        做什么：
            初始化鉴权异常对象。
        
        参数：
            message: 异常消息文本。
            code: 异常对应的状态码。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        super().__init__(message)
        self.code = code
        self.message = message


def encrypt_password(password_plain: str) -> str:
    """
    做什么：
        使用公钥对明文密码进行加密。
    
    参数：
        password_plain: 用户输入的明文密码。
    
    返回：
        加密后的密码字符串。
    """
    try:
        import base64
        from Cryptodome.PublicKey import RSA
        from Cryptodome.Cipher import PKCS1_v1_5 as Cipher_pkcs1_v1_5

        def crypt(line):
            """
            做什么：
                使用内置公钥加密单条密码文本。
            
            参数：
                line: 待加密的单行字符串。
            
            返回：
                加密后的 Base64 字符串。
            """
            pub = "-----BEGIN PUBLIC KEY-----\nMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEArq9XTUSeYr2+N1h3Afl/z8Dse/2yD0ZGrKwx+EEEcdsBLca9Ynmx3nIB5obmLlSfmskLpBo0UACBmB5rEjBp2Q2f3AG3Hjd4B+gNCG6BDaawuDlgANIhGnaTLrIqWrrcm4EMzJOnAOI1fgzJRsOOUEfaS318Eq9OVO3apEyCCt0lOQK6PuksduOjVxtltDav+guVAA068NrPYmRNabVKRNLJpL8w4D44sfth5RvZ3q9t+6RTArpEtc5sh5ChzvqPOzKGMXW83C95TxmXqpbK6olN4RevSfVjEAgCydH6HN6OhtOQEcnrU97r9H0iZOWwbw3pVrZiUkuRD1R56Wzs2wIDAQAB\n-----END PUBLIC KEY-----"
            rsa_key = RSA.importKey(pub)
            cipher = Cipher_pkcs1_v1_5.new(rsa_key)
            password_base64 = base64.b64encode(line.encode("utf-8")).decode("utf-8")
            encrypted_password = cipher.encrypt(password_base64.encode())
            return base64.b64encode(encrypted_password).decode("utf-8")
    except Exception as exc:
        raise AuthException("Password encryption unavailable; install pycryptodomex (uv sync --python 3.13 --group test).") from exc
    return crypt(password_plain)


def register_user(client: HttpClient, email: str, nickname: str, password: str) -> None:
    """
    做什么：
        调用服务端接口注册用户。
    
    参数：
        client: 用于发送 HTTP 请求的客户端实例。
        email: 用户邮箱地址。
        nickname: 用户昵称。
        password: 用户密码或新密码。
    
    返回：
        无显式返回值。
    """
    password_enc = encrypt_password(password)
    payload = {"email": email, "nickname": nickname, "password": password_enc}
    res = client.request_json("POST", "/users", use_api_base=True, auth_kind=None, json_body=payload)
    if res.get("code") == 0:
        return
    msg = res.get("message", "")
    if "has already registered" in msg:
        return
    raise AuthException(f"Register failed: {msg}")


def login_user(client: HttpClient, server_type: str, email: str, password: str) -> str:
    """
    做什么：
        调用服务端接口登录并返回授权令牌。
    
    参数：
        client: 用于发送 HTTP 请求的客户端实例。
        server_type: 服务端模式，通常为 `admin` 或 `user`。
        email: 用户邮箱地址。
        password: 用户密码或新密码。
    
    返回：
        登录成功时返回令牌；在 CLI 包装方法中通常直接打印结果。
    """
    password_enc = encrypt_password(password)
    payload = {"email": email, "password": password_enc}
    if server_type == "admin":
        response = client.request("POST", "/admin/login", use_api_base=True, auth_kind=None, json_body=payload)
    else:
        response = client.request("POST", "/auth/login", use_api_base=True, auth_kind=None, json_body=payload)
    try:
        res = response.json()
    except Exception as exc:
        raise AuthException(f"Login failed: invalid JSON response ({exc})") from exc
    if res.get("code") != 0:
        raise AuthException(f"Login failed: {res.get('message')}")
    token = response.headers.get("Authorization")
    if not token:
        raise AuthException("Login failed: missing Authorization header")
    return token
