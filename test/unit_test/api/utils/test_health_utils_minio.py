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
本模块收集 `test/unit_test/api/utils/test_health_utils_minio.py` 的单元测试，围绕 `health utils minio` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import patch, Mock


class TestMinioSchemeAndVerify:
    """归类 `TestMinioSchemeAndVerify` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("api.utils.health_utils.settings")
    def test_scheme_http_when_secure_false(self, mock_settings):
        """验证 `测试 scheme HTTP when secure false` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": False}
        from api.utils.health_utils import _minio_scheme_and_verify

        scheme, verify = _minio_scheme_and_verify()
        assert scheme == "http"
        assert verify is True

    @patch("api.utils.health_utils.settings")
    def test_scheme_https_when_secure_true(self, mock_settings):
        """验证 `测试 scheme https when secure true` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": True}
        from api.utils.health_utils import _minio_scheme_and_verify

        scheme, verify = _minio_scheme_and_verify()
        assert scheme == "https"
        assert verify is True

    @patch("api.utils.health_utils.settings")
    def test_scheme_https_when_secure_string_true(self, mock_settings):
        """验证 `测试 scheme https when secure 字符串 true` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": "true"}
        from api.utils.health_utils import _minio_scheme_and_verify

        scheme, verify = _minio_scheme_and_verify()
        assert scheme == "https"

    @patch("api.utils.health_utils.settings")
    def test_verify_false_for_self_signed(self, mock_settings):
        """验证 `测试 验证 false 用于 self signed` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": True, "verify": False}
        from api.utils.health_utils import _minio_scheme_and_verify

        scheme, verify = _minio_scheme_and_verify()
        assert scheme == "https"
        assert verify is False

    @patch("api.utils.health_utils.settings")
    def test_verify_string_false(self, mock_settings):
        """验证 `测试 验证 字符串 false` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "verify": "false"}
        from api.utils.health_utils import _minio_scheme_and_verify

        _, verify = _minio_scheme_and_verify()
        assert verify is False

    @patch("api.utils.health_utils.settings")
    def test_default_verify_true_when_key_missing(self, mock_settings):
        """验证 `测试 默认 验证 true when key missing` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000"}
        from api.utils.health_utils import _minio_scheme_and_verify

        _, verify = _minio_scheme_and_verify()
        assert verify is True


class TestCheckMinioAlive:
    """归类 `TestCheckMinioAlive` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_returns_alive_when_http_200(self, mock_settings, mock_get):
        """验证 `测试 返回 alive when HTTP 200` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": False}
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        from api.utils.health_utils import check_minio_alive

        result = check_minio_alive()
        assert result["status"] == "alive"
        assert "elapsed" in result["message"]
        mock_get.assert_called_once()
        call_args = mock_get.call_args
        assert call_args[0][0] == "http://minio:9000/minio/health/live"
        assert call_args[1]["verify"] is True

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_uses_https_when_secure_true(self, mock_settings, mock_get):
        """验证 `测试 使用 https when secure true` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": True}
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        from api.utils.health_utils import check_minio_alive

        check_minio_alive()
        call_args = mock_get.call_args
        assert call_args[0][0] == "https://minio:9000/minio/health/live"

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_passes_verify_false_for_self_signed(self, mock_settings, mock_get):
        """验证 `测试 passes 验证 false 用于 self signed` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000", "secure": True, "verify": False}
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        from api.utils.health_utils import check_minio_alive

        check_minio_alive()
        call_args = mock_get.call_args
        assert call_args[1]["verify"] is False

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_returns_timeout_on_non_200(self, mock_settings, mock_get):
        """验证 `测试 返回 timeout on non 200` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000"}
        mock_response = Mock()
        mock_response.status_code = 503
        mock_get.return_value = mock_response
        from api.utils.health_utils import check_minio_alive

        result = check_minio_alive()
        assert result["status"] == "timeout"

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_returns_timeout_on_request_exception(self, mock_settings, mock_get):
        """验证 `测试 返回 timeout on 请求 exception` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000"}
        mock_get.side_effect = ConnectionError("Connection refused")
        from api.utils.health_utils import check_minio_alive

        result = check_minio_alive()
        assert result["status"] == "timeout"
        assert "error" in result["message"]

    @patch("api.utils.health_utils.requests.get")
    @patch("api.utils.health_utils.settings")
    def test_request_uses_timeout(self, mock_settings, mock_get):
        """验证 `测试 请求 使用 timeout` 场景的行为与断言结果保持一致。"""
        mock_settings.MINIO = {"host": "minio:9000"}
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        from api.utils.health_utils import check_minio_alive

        check_minio_alive()
        call_args = mock_get.call_args
        assert call_args[1]["timeout"] == 10
