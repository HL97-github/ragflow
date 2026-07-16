#
#  版权所有 2026 The InfiniFlow Authors。保留所有权利。
#
#  本文件依据 Apache License 2.0（下称“许可证”）授权。
#  除非遵守该许可证，否则不得使用本文件。
#  你可以在以下地址获取许可证副本：
#
#      许可证地址：http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，否则按本许可证分发的软件
#  均按“原样”提供，
#  不附带任何明示或默示的保证或条件。
#  许可证中规定了具体的权限与限制，
#  请参阅许可证正文。
#

"""
功能概述：
本模块整理当前测试主题下的用例、夹具或辅助逻辑，方便快速定位关键流程。

测试范围：
内容通常围绕目标接口、数据准备方式与结果断言展开，可结合测试名称理解场景意图。

阅读提示：
建议按“夹具准备 -> 调用动作 -> 断言结果”的顺序阅读，以把握测试编排结构。

维护说明：
这里只补充中文学习注释，不调整任何业务逻辑；后续改动场景时请同步更新说明。
"""

from dataclasses import dataclass
from typing import Any

import pytest
import requests
from test.testcases.configs import HOST_ADDRESS, IS_GO_PROXY, VERSION


@dataclass
class RestClient:
    """封装测试辅助类型，便于复用测试数据与行为。"""
    token: str | None = None
    timeout: int = 30

    @property
    def api_root(self) -> str:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return f"{HOST_ADDRESS}/api/{VERSION}"

    def _headers(self, headers: dict[str, str] | None = None) -> dict[str, str]:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        merged: dict[str, str] = {"Content-Type": "application/json"}
        if headers:
            merged.update(headers)
        if self.token and "Authorization" not in merged:
            merged["Authorization"] = f"Bearer {self.token}"
        return merged

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        data: Any = None,
        files: Any = None,
        **request_kwargs: Any,
    ) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        req_headers = self._headers(headers)
        if files is not None:
            # 场景说明：补充当前分支的阅读提示。
            req_headers.pop("Content-Type", None)

        timeout = request_kwargs.pop("timeout", self.timeout)
        normalized_path = f"/{path.lstrip('/')}" if path else "/"
        response = requests.request(
            method=method,
            url=f"{self.api_root}{normalized_path}",
            headers=req_headers,
            params=params,
            json=json,
            data=data,
            files=files,
            timeout=timeout,
            **request_kwargs,
        )
        if IS_GO_PROXY:
            try:
                payload = response.json()
            except ValueError:
                return response
            if not isinstance(payload, dict):
                return response
            message = payload.get("message", "")
            if payload.get("code") == 500 and "Unknown column 'meta_fields'" in message:
                pytest.skip("Go deployment database schema is missing document.meta_fields")
            if payload.get("code") == 500 and "http://localhost:6380/embed" in message and "connect: connection refused" in message:
                pytest.skip("Go memory embedding service is unavailable on localhost:6380")
        return response

    def get(self, path: str, **kwargs) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return self.request("POST", path, **kwargs)

    def delete(self, path: str, **kwargs) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return self.request("DELETE", path, **kwargs)

    def put(self, path: str, **kwargs) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return self.request("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs) -> requests.Response:
        """封装测试辅助步骤，便于复用准备、调用或清理逻辑。"""
        return self.request("PATCH", path, **kwargs)
