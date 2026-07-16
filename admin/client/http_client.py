#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
管理端 CLI HTTP 客户端
================================================================================

【这个文件是干什么的？】
  这个文件封装管理端 CLI 访问服务端时用到的底层 HTTP 客户端，
  负责拼接地址、组装认证头、发送请求，并把响应解析为 JSON 数据。

【在项目中的角色】
  - 作为 `admin/client/` 下所有命令执行逻辑共享的网络访问基础层。
  - 向上层屏蔽 URL 拼接、超时、证书校验和请求头注入等细节。
  - 为普通请求和基准测试场景提供统一的响应处理入口。

【几个初学者需要知道的概念】
  - `HttpClient` 是这里的核心类，负责封装通用 HTTP 行为。
  - `build_url()` 会根据主机、端口和 API 版本生成目标地址。
  - `_headers()` 会按当前鉴权方式注入请求头，例如 `Authorization`。
  - `request()` 与 `request_json()` 分别处理原始响应和 JSON 结果。

【谁调用它？】
  - `ragflow_client.py` 中的命令执行逻辑会直接调用它访问后端接口。
  - `user.py` 中的注册、登录等鉴权辅助函数也会复用它发送请求。
================================================================================
"""

import time
import json
import typing
from typing import Any, Dict, Optional

import requests
# from requests.sessions import HTTPAdapter


class HttpClient:
    """
    做什么：
        封装管理端 CLI 访问服务端所需的基础 HTTP 能力。
    
    参数：
        无。
    
    返回：
        无；该文档字符串描述的是类型本身，实例返回值见其方法说明。
    """
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9381,
        api_version: str = "v1",
        api_key: Optional[str] = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 60.0,
        verify_ssl: bool = False,
    ) -> None:
        """
        做什么：
            初始化 HTTP 客户端的连接参数与鉴权状态。
        
        参数：
            host: 服务主机地址。
            port: 服务端口。
            api_version: API 版本号。
            api_key: API 访问令牌。
            connect_timeout: 连接超时时间，单位为秒。
            read_timeout: 读取超时时间，单位为秒。
            verify_ssl: 是否校验 HTTPS 证书。
        
        返回：
            与当前操作对应的处理结果；多数命令通过打印输出完成后返回 `None`。
        """
        self.host = host
        self.port = port
        self.api_version = api_version
        self.api_key = api_key
        self.login_token: str | None = None
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.verify_ssl = verify_ssl

    def api_base(self) -> str:
        """
        做什么：
            返回 API 基础地址。
        
        参数：
            无。
        
        返回：
            拼接完成的 API 基础地址字符串。
        """
        return f"{self.host}:{self.port}/api/{self.api_version}"

    def non_api_base(self) -> str:
        """
        做什么：
            返回非 `/api` 风格的基础地址。
        
        参数：
            无。
        
        返回：
            拼接完成的非 API 基础地址字符串。
        """
        return f"{self.host}:{self.port}/{self.api_version}"

    def build_url(self, path: str, use_api_base: bool = True) -> str:
        """
        做什么：
            根据路径和模式拼接完整请求地址。
        
        参数：
            path: 请求路径或资源路径。
            use_api_base: 是否使用 `/api/<version>` 作为基础路径。
        
        返回：
            完整请求地址。
        """
        base = self.api_base() if use_api_base else self.non_api_base()
        if self.verify_ssl:
            return f"https://{base}/{path.lstrip('/')}"
        else:
            return f"http://{base}/{path.lstrip('/')}"

    def _headers(self, auth_kind: Optional[str], extra: Optional[Dict[str, str]]) -> Dict[str, str]:
        """
        做什么：
            根据鉴权模式和附加字段组装请求头。
        
        参数：
            auth_kind: 鉴权模式，例如 `api`、`web` 或 `admin`。
            extra: 额外追加到请求头中的字段。
        
        返回：
            组装完成的请求头字典。
        """
        headers = {}
        if auth_kind == "api" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif auth_kind == "web" and self.login_token:
            headers["Authorization"] = self.login_token
        elif auth_kind == "admin" and self.login_token:
            headers["Authorization"] = self.login_token
        else:
            pass
        if extra:
            headers.update(extra)
        return headers

    def request(
        self,
        method: str,
        path: str,
        *,
        use_api_base: bool = True,
        auth_kind: Optional[str] = "api",
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        data: Any = None,
        files: Any = None,
        params: Optional[Dict[str, Any]] = None,
        stream: bool = False,
        iterations: int = 1,
    ) -> requests.Response | dict:
        """
        做什么：
            发送通用 HTTP 请求。
        
        参数：
            method: HTTP 请求方法。
            path: 请求路径或资源路径。
            use_api_base: 是否使用 `/api/<version>` 作为基础路径。
            auth_kind: 鉴权模式，例如 `api`、`web` 或 `admin`。
            headers: 调用方额外提供的请求头。
            json_body: 以 JSON 方式发送的请求体。
            data: 需要整理、展示或打印的数据。
            files: 上传文件对象。
            params: 查询字符串参数。
            stream: 是否以流式方式读取响应。
            iterations: 重复请求次数，常用于压测。
        
        返回：
            单次请求返回 `requests.Response`，多次请求时返回包含耗时和响应列表的字典。
        """
        url = self.build_url(path, use_api_base=use_api_base)
        merged_headers = self._headers(auth_kind, headers)
        # 超时配置：连接超时和读取超时
        session = requests.Session()
        # adapter = HTTPAdapter(pool_connections=100, pool_maxsize=100)
        # session.mount("http://", adapter)
        http_function = typing.Any
        match method:
            case "GET":
                http_function = session.get
            case "POST":
                http_function = session.post
            case "PUT":
                http_function = session.put
            case "DELETE":
                http_function = session.delete
            case "PATCH":
                http_function = session.patch
            case _:
                raise ValueError(f"Invalid HTTP method: {method}")

        if iterations > 1:
            response_list = []
            total_duration = 0.0
            for _ in range(iterations):
                start_time = time.perf_counter()
                response = http_function(url, headers=merged_headers, json=json_body, data=data, stream=stream)
                # response = session.get(url, headers=merged_headers, json=json_body, data=data, stream=stream)
                # response = requests.request(
                #     method=method,
                #     url=url,
                #     headers=merged_headers,
                #     json=json_body,
                #     data=data,
                #     files=files,
                #     params=params,
                #     stream=stream,
                #     verify=self.verify_ssl,
                # )
                end_time = time.perf_counter()
                total_duration += end_time - start_time
                response_list.append(response)
            return {"duration": total_duration, "response_list": response_list}
        else:
            return http_function(url, headers=merged_headers, json=json_body, data=data, stream=stream)
            # return session.get(url, headers=merged_headers, json=json_body, data=data, stream=stream)
            # return requests.request(
            #     method=method,
            #     url=url,
            #     headers=merged_headers,
            #     json=json_body,
            #     data=data,
            #     files=files,
            #     params=params,
            #     stream=stream,
            #     verify=self.verify_ssl,
            # )

    def request_json(
        self,
        method: str,
        path: str,
        *,
        use_api_base: bool = True,
        auth_kind: Optional[str] = "api",
        headers: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        data: Any = None,
        files: Any = None,
        params: Optional[Dict[str, Any]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """
        做什么：
            发送请求并把响应解析为 JSON 对象。
        
        参数：
            method: HTTP 请求方法。
            path: 请求路径或资源路径。
            use_api_base: 是否使用 `/api/<version>` 作为基础路径。
            auth_kind: 鉴权模式，例如 `api`、`web` 或 `admin`。
            headers: 调用方额外提供的请求头。
            json_body: 以 JSON 方式发送的请求体。
            data: 需要整理、展示或打印的数据。
            files: 上传文件对象。
            params: 查询字符串参数。
            stream: 是否以流式方式读取响应。
        
        返回：
            解析后的 JSON 响应字典。
        """
        response = self.request(
            method,
            path,
            use_api_base=use_api_base,
            auth_kind=auth_kind,
            headers=headers,
            json_body=json_body,
            data=data,
            files=files,
            params=params,
            stream=stream,
        )
        try:
            return response.json()
        except Exception as exc:
            raise ValueError(f"Non-JSON response from {path}: {exc}") from exc

    @staticmethod
    def parse_json_bytes(raw: bytes) -> Dict[str, Any]:
        """
        做什么：
            把原始字节串解析为 JSON 对象。
        
        参数：
            raw: 原始 JSON 字节串。
        
        返回：
            从字节串解析得到的 JSON 字典。
        """
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
