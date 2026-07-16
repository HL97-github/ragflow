"""
模块说明：
    提供面向基准测试的轻量 HTTP 客户端封装。

核心对象：
    包含 URL 拼装、认证头生成、请求发送与 JSON 解析方法。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

import json
from typing import Any, Dict, Optional, Tuple

import requests


class HttpClient:
    """封装基准测试访问 RAGFlow HTTP API 所需的最小客户端。"""
    def __init__(
        self,
        base_url: str,
        api_version: str = "v1",
        api_key: Optional[str] = None,
        login_token: Optional[str] = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 60.0,
        verify_ssl: bool = True,
    ) -> None:
        """初始化 HTTP 基准客户端。"""
        self.base_url = base_url.rstrip("/")
        self.api_version = api_version
        self.api_key = api_key
        self.login_token = login_token
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.verify_ssl = verify_ssl

    def api_base(self) -> str:
        """返回带 `/api/{version}` 前缀的基础地址。"""
        return f"{self.base_url}/api/{self.api_version}"

    def non_api_base(self) -> str:
        """返回不带 `/api` 前缀的版本基础地址。"""
        return f"{self.base_url}/{self.api_version}"

    def build_url(self, path: str, use_api_base: bool = True) -> str:
        """根据路径与地址类型拼接完整请求 URL。"""
        base = self.api_base() if use_api_base else self.non_api_base()
        return f"{base}/{path.lstrip('/')}"

    def _headers(self, auth_kind: Optional[str], extra: Optional[Dict[str, str]]) -> Dict[str, str]:
        """根据认证方式和额外请求头构造最终请求头。"""
        headers = {}
        if auth_kind == "api" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif auth_kind == "login" and self.login_token:
            headers["Authorization"] = self.login_token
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
    ) -> requests.Response:
        """发起原始 HTTP 请求并返回 `requests.Response`。"""
        url = self.build_url(path, use_api_base=use_api_base)
        merged_headers = self._headers(auth_kind, headers)
        timeout: Tuple[float, float] = (self.connect_timeout, self.read_timeout)
        return requests.request(
            method=method,
            url=url,
            headers=merged_headers,
            json=json_body,
            data=data,
            files=files,
            params=params,
            timeout=timeout,
            stream=stream,
            verify=self.verify_ssl,
        )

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
        """发起请求并把响应解析为 JSON 字典。"""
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
        """把字节串解析为 JSON 字典。"""
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
