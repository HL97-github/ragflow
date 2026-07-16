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
模块概述：
本模块收集 `test/unit_test/rag/utils/test_minio_conn_ssl.py` 的单元测试，围绕 `minio conn ssl` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import ssl
from unittest.mock import patch


class TestBuildMinioHttpClient:
    """归类 `TestBuildMinioHttpClient` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("rag.utils.minio_conn.settings")
    def test_returns_none_when_verify_true(self, mock_settings):
        """验证 `测试 返回 none when 验证 true` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"verify": True}
        from rag.utils.minio_conn import _build_minio_http_client

        client = _build_minio_http_client()
        assert client is None

    @patch("rag.utils.minio_conn.settings")
    def test_returns_none_when_verify_missing(self, mock_settings):
        """验证 `测试 返回 none when 验证 missing` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {}
        from rag.utils.minio_conn import _build_minio_http_client

        client = _build_minio_http_client()
        assert client is None

    @patch("rag.utils.minio_conn.settings")
    def test_returns_pool_manager_when_verify_false(self, mock_settings):
        """验证 `测试 返回 pool 管理器 when 验证 false` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"verify": False}
        from rag.utils.minio_conn import _build_minio_http_client

        client = _build_minio_http_client()
        assert client is not None
        assert hasattr(client, "connection_pool_kw")
        assert client.connection_pool_kw.get("cert_reqs") == ssl.CERT_NONE

    @patch("rag.utils.minio_conn.settings")
    def test_returns_pool_manager_when_verify_string_false(self, mock_settings):
        """验证 `测试 返回 pool 管理器 when 验证 字符串 false` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"verify": "false"}
        from rag.utils.minio_conn import _build_minio_http_client

        client = _build_minio_http_client()
        assert client is not None
        assert client.connection_pool_kw.get("cert_reqs") == ssl.CERT_NONE

    @patch("rag.utils.minio_conn.settings")
    def test_returns_none_when_verify_string_1(self, mock_settings):
        """验证 `测试 返回 none when 验证 字符串 1` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"verify": "1"}
        from rag.utils.minio_conn import _build_minio_http_client

        client = _build_minio_http_client()
        assert client is None
