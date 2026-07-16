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
本模块收集 `test/unit_test/data_source/test_rest_api_connector.py` 的单元测试，围绕 `rest API connector` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from contextlib import contextmanager, nullcontext
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import pytest
import requests

from common.data_source import utils as _ds_utils
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
)
from common.data_source.rest_api_connector import (
    AuthType,
    PaginationType,
    RestAPIConnector,
    RestAPIConnectorConfig,
)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------

VALID_URL = "https://api.example.com/v1/items"

_MOCK_DNS_ADDRINFO = [(2, 1, 6, "", ("93.184.216.34", 0))]


@contextmanager
def _mocked_rest_api_requests_and_dns():
    """提供 `已模拟 rest API 请求 并且 dns` 的测试替身逻辑，减少外部依赖干扰。"""
    mock_rl = MagicMock()
    with (
        patch(
            "common.data_source.rest_api_connector.socket.getaddrinfo",
            return_value=_MOCK_DNS_ADDRINFO,
        ),
        patch.object(_ds_utils._RateLimitedRequest, "get", mock_rl.get),
        patch.object(
            _ds_utils._RateLimitedRequest,
            "post",
            mock_rl.post,
        ),
    ):
        yield mock_rl


def _make_paged_connector(**overrides) -> RestAPIConnector:
    """构造 `make paged connector` 所需的测试数据或替身对象，便于复用场景搭建。"""
    defaults = dict(
        url=VALID_URL,
        content_fields=["title"],
        pagination_type=PaginationType.PAGE,
        pagination_config={"page_param": "page"},
        max_pages=100,
        request_delay=0,
    )
    defaults.update(overrides)
    return RestAPIConnector(**defaults)


def _make_connector(**overrides) -> RestAPIConnector:
    """构造 `make connector` 所需的测试数据或替身对象，便于复用场景搭建。"""
    defaults = dict(
        url=VALID_URL,
        content_fields=["title", "body"],
    )
    defaults.update(overrides)
    return RestAPIConnector(**defaults)


def _mock_response(json_data, status_code=200):
    """提供 `模拟 响应` 的测试替身逻辑，减少外部依赖干扰。"""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.url = VALID_URL
    resp.json.return_value = json_data

    if status_code >= 400:
        http_error = requests.HTTPError(response=resp)
        resp.raise_for_status.side_effect = http_error
        resp.status_code = status_code
    else:
        resp.raise_for_status.return_value = None

    return resp


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestRestAPIConfig:
    """归类 `TestRestAPIConfig` 相关的测试场景，便于集中阅读断言意图。"""

    def test_missing_url_raises_validation_error(self):
        """验证 `测试 missing url raises validation 错误` 场景的行为与断言结果保持一致。"""
        with pytest.raises(Exception):
            RestAPIConnectorConfig(content_fields=["title"])

    def test_missing_content_fields_detected(self):
        """验证 `测试 missing content fields detected` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields=[])
        with pytest.raises(ConnectorValidationError):
            cfg.ensure_required_fields()

    def test_valid_minimal_config(self):
        """验证 `测试 valid 最小化的 config` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields=["title"])
        # 使用 用于 检查
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 同时 已配置
        assert urlparse(str(cfg.url)).hostname == "api.example.com"
        assert cfg.content_fields == ["title"]

    def test_auth_type_defaults_to_none(self):
        """验证 `测试 auth 类型 defaults 到 none` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields=["t"])
        assert cfg.auth_type == AuthType.NONE

    def test_pagination_type_defaults_to_none(self):
        """验证 `测试 pagination 类型 defaults 到 none` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields=["t"])
        assert cfg.pagination_type == PaginationType.NONE

    def test_string_to_dict_coercion_for_headers(self):
        """验证 `测试 字符串 到 dict coercion 用于 headers` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields=["t"], headers="X-Custom=hello")
        assert cfg.headers == {"X-Custom": "hello"}

    def test_string_to_list_coercion_for_content_fields(self):
        """验证 `测试 字符串 到 列表 coercion 用于 content fields` 场景的行为与断言结果保持一致。"""
        cfg = RestAPIConnectorConfig(url=VALID_URL, content_fields="title,content")
        assert cfg.content_fields == ["title", "content"]


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestSSRFValidation:
    """归类 `TestSSRFValidation` 相关的测试场景，便于集中阅读断言意图。"""

    def test_localhost_blocked(self):
        """验证 `测试 localhost blocked` 场景的行为与断言结果保持一致。"""
        with pytest.raises(ConnectorValidationError, match="localhost"):
            _make_connector(url="http://localhost/api")

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo")
    def test_loopback_ip_blocked(self, mock_dns):
        """验证 `测试 loopback ip blocked` 场景的行为与断言结果保持一致。"""
        mock_dns.return_value = [(2, 1, 6, "", ("127.0.0.1", 0))]
        with pytest.raises(ConnectorValidationError, match="disallowed"):
            _make_connector(url="http://127.0.0.1/api")

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo")
    def test_cloud_metadata_ip_blocked(self, mock_dns):
        """验证 `测试 cloud metadata ip blocked` 场景的行为与断言结果保持一致。"""
        mock_dns.return_value = [(2, 1, 6, "", ("169.254.169.254", 0))]
        with pytest.raises(ConnectorValidationError, match="disallowed"):
            _make_connector(url="http://169.254.169.254/latest/meta-data/")

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo")
    def test_private_ip_192_blocked(self, mock_dns):
        """验证 `测试 private ip 192 blocked` 场景的行为与断言结果保持一致。"""
        mock_dns.return_value = [(2, 1, 6, "", ("192.168.1.1", 0))]
        with pytest.raises(ConnectorValidationError, match="disallowed"):
            _make_connector(url="http://192.168.1.1/api")

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo")
    def test_private_ip_10_blocked(self, mock_dns):
        """验证 `测试 private ip 10 blocked` 场景的行为与断言结果保持一致。"""
        mock_dns.return_value = [(2, 1, 6, "", ("10.0.0.1", 0))]
        with pytest.raises(ConnectorValidationError, match="disallowed"):
            _make_connector(url="http://10.0.0.1/api")

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo")
    def test_public_url_passes(self, mock_dns):
        """验证 `测试 public url passes` 场景的行为与断言结果保持一致。"""
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 0))]
        c = _make_connector(url="https://example.com/api")
        assert c.url.startswith("https://")

    def test_ftp_scheme_blocked(self):
        """验证 `测试 ftp scheme blocked` 场景的行为与断言结果保持一致。"""
        with pytest.raises(ConnectorValidationError, match="scheme"):
            _make_connector(url="ftp://example.com/file")

    def test_file_scheme_blocked(self):
        """验证 `测试 文件 scheme blocked` 场景的行为与断言结果保持一致。"""
        with pytest.raises(ConnectorValidationError, match="scheme"):
            _make_connector(url="file:///etc/passwd")

    def test_redirect_to_loopback_rejected(self):
        """验证 `测试 redirect 到 loopback rejected` 场景的行为与断言结果保持一致。"""
        connector = _make_connector()
        first = _mock_response([], status_code=302)
        first.headers = {"Location": "http://127.0.0.1/secret"}

        def _dns_for_host(host, *args, **kwargs):
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            """执行 `dns 用于 host` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            if host == "127.0.0.1":
                return [(2, 1, 6, "", ("127.0.0.1", 0))]
            return list(_MOCK_DNS_ADDRINFO)

        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = first
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 它 一个 该
            # 从 从而 SSRF
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            import common.data_source.rest_api_connector as rc_module
            from unittest.mock import patch as _patch

            with _patch.object(rc_module.socket, "getaddrinfo", side_effect=_dns_for_host):
                # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                with pytest.raises(ConnectorValidationError, match=r"non-public address|loopback"):
                    connector._safe_request(
                        "GET",
                        connector.url,
                        headers={},
                        params={},
                    )

    @patch("common.data_source.rest_api_connector.assert_url_is_safe")
    @patch("common.data_source.rest_api_connector.pin_dns")
    def test_post_307_preserves_body(self, mock_pin_dns, mock_safe):
        """验证 `测试 post 307 preserves 主体` 场景的行为与断言结果保持一致。"""
        connector = _make_connector(method="POST", request_body={"hello": "world"})
        first = _mock_response([], status_code=307)
        first.headers = {"Location": "https://api.example.com/redirected"}
        second = _mock_response({"items": []}, status_code=200)
        mock_safe.side_effect = [
            ("api.example.com", "93.184.216.34"),
            ("api.example.com", "93.184.216.34"),
        ]
        mock_pin_dns.return_value = nullcontext()

        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.post.side_effect = [first, second]
            connector._fetch_page({})

        assert mock_rl.post.call_count == 2
        assert mock_rl.post.call_args_list[0].kwargs["json"] == {"hello": "world"}
        assert mock_rl.post.call_args_list[1].kwargs["json"] == {"hello": "world"}
        assert mock_rl.post.call_args_list[1].kwargs["allow_redirects"] is False

    @patch("common.data_source.rest_api_connector.assert_url_is_safe")
    @patch("common.data_source.rest_api_connector.pin_dns")
    def test_exceeds_max_redirects_raises(self, mock_pin_dns, mock_safe):
        """验证 `测试 exceeds max redirects raises` 场景的行为与断言结果保持一致。"""
        connector = _make_connector()
        redirect = _mock_response([], status_code=302)
        redirect.headers = {"Location": "https://api.example.com/next"}
        mock_safe.side_effect = [("api.example.com", "93.184.216.34")] * 6
        mock_pin_dns.return_value = nullcontext()

        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.side_effect = [redirect] * 6
            with pytest.raises(ConnectorValidationError, match="Exceeded 5 redirects"):
                connector._fetch_page({})


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestAuthSetup:
    """归类 `TestAuthSetup` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def test_auth_none(self, _dns):
        """验证 `测试 auth none` 场景的行为与断言结果保持一致。"""
        c = _make_connector(auth_type=AuthType.NONE)
        c.load_credentials({})
        assert c._auth_headers == {}
        assert c._basic_auth is None

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def test_api_key_header(self, _dns):
        """验证 `测试 API key header` 场景的行为与断言结果保持一致。"""
        c = _make_connector(
            auth_type=AuthType.API_KEY_HEADER,
            auth_config={"header_name": "X-API-Key"},
        )
        c.load_credentials({"api_key": "secret123"})
        assert c._auth_headers == {"X-API-Key": "secret123"}

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def test_bearer_token(self, _dns):
        """验证 `测试 bearer token` 场景的行为与断言结果保持一致。"""
        c = _make_connector(auth_type=AuthType.BEARER)
        c.load_credentials({"token": "tok_abc"})
        assert c._auth_headers == {"Authorization": "Bearer tok_abc"}

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def test_basic_auth(self, _dns):
        """验证 `测试 basic auth` 场景的行为与断言结果保持一致。"""
        c = _make_connector(auth_type=AuthType.BASIC)
        c.load_credentials({"username": "user", "password": "pass"})
        assert c._basic_auth is not None
        assert c._basic_auth.username == "user"
        assert c._basic_auth.password == "pass"


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestFieldExtraction:
    """归类 `TestFieldExtraction` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def setup_method(self, method, _dns=None):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        with patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            self.connector = _make_connector()

    def test_simple_field(self):
        """验证 `测试 simple field` 场景的行为与断言结果保持一致。"""
        assert self.connector._extract_field({"title": "Hello"}, "title") == "Hello"

    def test_dot_notation_nested(self):
        """验证 `测试 dot notation nested` 场景的行为与断言结果保持一致。"""
        item = {"country": {"name": "Kuwait"}}
        assert self.connector._extract_field(item, "country.name") == "Kuwait"

    def test_array_wildcard(self):
        """验证 `测试 array wildcard` 场景的行为与断言结果保持一致。"""
        item = {"tags": [{"name": "A"}, {"name": "B"}]}
        result = self.connector._extract_field(item, "tags[*].name")
        assert result == ["A", "B"]

    def test_missing_field_returns_none(self):
        """验证 `测试 missing field 返回 none` 场景的行为与断言结果保持一致。"""
        assert self.connector._extract_field({"a": 1}, "nonexistent") is None

    def test_missing_field_with_default(self):
        """验证 `测试 missing field with 默认` 场景的行为与断言结果保持一致。"""
        with patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            c = _make_connector(field_default_values={"missing": "fallback"})
        result = c._get_typed_field_value("missing", {"other": 1})
        assert result == "fallback"

    def test_deeply_nested_path(self):
        """验证 `测试 deeply nested 路径` 场景的行为与断言结果保持一致。"""
        item = {"a": {"b": {"c": {"d": 42}}}}
        assert self.connector._extract_field(item, "a.b.c.d") == 42


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestItemsArrayDetection:
    """归类 `TestItemsArrayDetection` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def setup_method(self, method, _dns=None):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        with patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            self.connector = _make_connector()

    def test_items_key(self):
        """验证 `测试 items key` 场景的行为与断言结果保持一致。"""
        resp = {"items": [{"id": 1}]}
        assert self.connector._extract_items(resp) == [{"id": 1}]

    def test_results_key(self):
        """验证 `测试 results key` 场景的行为与断言结果保持一致。"""
        resp = {"results": [{"id": 2}]}
        assert self.connector._extract_items(resp) == [{"id": 2}]

    def test_data_key(self):
        """验证 `测试 数据 key` 场景的行为与断言结果保持一致。"""
        resp = {"data": [{"id": 3}]}
        assert self.connector._extract_items(resp) == [{"id": 3}]

    def test_records_key(self):
        """验证 `测试 records key` 场景的行为与断言结果保持一致。"""
        resp = {"records": [{"id": 4}]}
        assert self.connector._extract_items(resp) == [{"id": 4}]

    def test_custom_key_fallback(self):
        """验证 `测试 custom key 回退` 场景的行为与断言结果保持一致。"""
        resp = {"totalCount": 5, "stories": [{"id": 5}]}
        assert self.connector._extract_items(resp) == [{"id": 5}]

    def test_response_is_list(self):
        """验证 `测试 响应 是 列表` 场景的行为与断言结果保持一致。"""
        resp = [{"id": 6}, {"id": 7}]
        assert self.connector._extract_items(resp) == [{"id": 6}, {"id": 7}]

    def test_empty_response(self):
        """验证 `测试 empty 响应` 场景的行为与断言结果保持一致。"""
        assert self.connector._extract_items({}) == []

    def test_no_list_in_response(self):
        """验证 `测试 没有 列表 在 响应` 场景的行为与断言结果保持一致。"""
        assert self.connector._extract_items({"count": 0}) == []


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestHTMLStripping:
    """归类 `TestHTMLStripping` 相关的测试场景，便于集中阅读断言意图。"""

    def test_basic_tag_removal(self):
        """验证 `测试 basic tag removal` 场景的行为与断言结果保持一致。"""
        assert RestAPIConnector._strip_html("<p>Hello</p>") == "Hello"

    def test_whitespace_collapsing(self):
        """验证 `测试 whitespace collapsing` 场景的行为与断言结果保持一致。"""
        assert RestAPIConnector._strip_html("<p>Hello</p>  <p>World</p>") == "Hello World"

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert RestAPIConnector._strip_html("") == ""

    def test_plain_text_passthrough(self):
        """验证 `测试 plain 文本 passthrough` 场景的行为与断言结果保持一致。"""
        assert RestAPIConnector._strip_html("Hello World") == "Hello World"

    def test_nested_tags(self):
        """验证 `测试 nested tags` 场景的行为与断言结果保持一致。"""
        result = RestAPIConnector._strip_html("<div><p><b>Bold</b> text</p></div>")
        assert result == "Bold text"

    def test_html_with_attributes(self):
        """验证 `测试 html with attributes` 场景的行为与断言结果保持一致。"""
        result = RestAPIConnector._strip_html('<a href="http://x.com">Link</a>')
        assert result == "Link"


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestDocumentCreation:
    """归类 `TestDocumentCreation` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
    def setup_method(self, method, _dns=None):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        with patch("common.data_source.rest_api_connector.socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
            self.connector = _make_connector(
                id_field="id",
                content_fields=["title", "body"],
                metadata_fields=["author"],
            )

    def test_document_id_from_configured_field(self):
        """验证 `测试 document id 从 已配置 field` 场景的行为与断言结果保持一致。"""
        item = {"id": "abc", "title": "T", "body": "B", "author": "A"}
        doc = self.connector._item_to_document(item)
        assert doc.id is not None and len(doc.id) > 0

    def test_semantic_identifier_from_first_content_field(self):
        """验证 `测试 semantic identifier 从 first content field` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "title": "My Title", "body": "Body", "author": "A"}
        doc = self.connector._item_to_document(item)
        assert "My Title" in doc.semantic_identifier

    def test_content_blob_contains_all_fields(self):
        """验证 `测试 content blob contains 全部 fields` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "title": "Title", "body": "Body text", "author": "A"}
        doc = self.connector._item_to_document(item)
        content = doc.blob.decode("utf-8")
        assert "Title" in content
        assert "Body text" in content

    def test_metadata_populated(self):
        """验证 `测试 metadata populated` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "title": "T", "body": "B", "author": "Jane"}
        doc = self.connector._item_to_document(item)
        assert doc.metadata is not None
        assert doc.metadata["author"] == "Jane"

    def test_html_stripped_from_content(self):
        """验证 `测试 html stripped 从 content` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "title": "T", "body": "<p>Clean</p>", "author": "A"}
        doc = self.connector._item_to_document(item)
        content = doc.blob.decode("utf-8")
        assert "<p>" not in content
        assert "Clean" in content

    def test_extension_is_txt(self):
        """验证 `测试 extension 是 txt` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "title": "T", "body": "B", "author": "A"}
        doc = self.connector._item_to_document(item)
        assert doc.extension == ".txt"

    def test_missing_content_fields_graceful(self):
        """验证 `测试 missing content fields graceful` 场景的行为与断言结果保持一致。"""
        item = {"id": "1", "author": "A"}
        doc = self.connector._item_to_document(item)
        assert doc.blob == b""


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestPaginationBehavior:
    """归类 `TestPaginationBehavior` 相关的测试场景，便于集中阅读断言意图。"""

    def test_page_pagination_increments(self):
        """验证 `测试 页 pagination increments` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            page1 = _mock_response({"items": [{"title": "A"}, {"title": "B"}]})
            page2 = _mock_response({"items": []})
            mock_rl.get.side_effect = [page1, page2]

            c = _make_paged_connector()
            items = list(c._iter_items())
            assert len(items) == 2
            assert mock_rl.get.call_count == 2

    def test_offset_pagination_increments(self):
        """验证 `测试 offset pagination increments` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            page1 = _mock_response({"items": [{"title": "A"}]})
            page2 = _mock_response({"items": []})
            mock_rl.get.side_effect = [page1, page2]

            c = _make_connector(
                pagination_type=PaginationType.OFFSET,
                pagination_config={
                    "offset_param": "offset",
                    "limit_param": "limit",
                    "limit": 10,
                },
                request_delay=0,
            )
            items = list(c._iter_items())
            assert len(items) == 1

    def test_stops_on_empty_results(self):
        """验证 `测试 stops on empty results` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({"items": []})

            c = _make_paged_connector()
            items = list(c._iter_items())
            assert items == []
            assert mock_rl.get.call_count == 1

    def test_stops_when_fewer_items_than_page_size(self):
        """验证 `测试 stops when fewer items than 页 size` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            page1 = _mock_response({"items": [{"title": "A"}]})
            mock_rl.get.return_value = page1

            c = _make_paged_connector(
                pagination_config={"page_param": "page", "page_size": 10},
            )
            items = list(c._iter_items())
            assert len(items) == 1
            assert mock_rl.get.call_count == 1

    def test_max_pages_cap(self):
        """验证 `测试 max 分页 cap` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({"items": [{"title": "A"}, {"title": "B"}]})

            c = _make_paged_connector(
                max_pages=3,
                pagination_config={"page_param": "page", "page_size": 2},
            )
            list(c._iter_items())
            assert mock_rl.get.call_count == 3

    def test_request_delay_applied(self):
        """验证 `测试 请求 delay applied` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            with patch("common.data_source.rest_api_connector.time.sleep") as mock_sleep:
                page1 = _mock_response({"items": [{"title": "A"}, {"title": "B"}]})
                page2 = _mock_response({"items": []})
                mock_rl.get.side_effect = [page1, page2]

                c = _make_paged_connector(
                    pagination_config={"page_param": "page", "page_size": 2},
                )
                c.request_delay = 1.5
                list(c._iter_items())
                mock_sleep.assert_called_once_with(1.5)


# ===================================================================== #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===================================================================== #


class TestNonRetriableErrors:
    """归类 `TestNonRetriableErrors` 相关的测试场景，便于集中阅读断言意图。"""

    def test_401_raises_credential_error(self):
        """验证 `测试 401 raises credential 错误` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=401)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(ConnectorMissingCredentialError):
                c._fetch_page({})

    def test_403_raises_credential_error(self):
        """验证 `测试 403 raises credential 错误` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=403)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(ConnectorMissingCredentialError):
                c._fetch_page({})

    def test_404_raises_validation_error(self):
        """验证 `测试 404 raises validation 错误` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=404)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(ConnectorValidationError, match="non-retriable"):
                c._fetch_page({})

    def test_400_raises_validation_error(self):
        """验证 `测试 400 raises validation 错误` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=400)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(ConnectorValidationError, match="non-retriable"):
                c._fetch_page({})

    def test_500_triggers_retry(self):
        """验证 `测试 500 triggers retry` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=500)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(requests.HTTPError):
                c._fetch_page({})

    def test_429_triggers_retry(self):
        """验证 `测试 429 triggers retry` 场景的行为与断言结果保持一致。"""
        with _mocked_rest_api_requests_and_dns() as mock_rl:
            mock_rl.get.return_value = _mock_response({}, status_code=429)
            c = _make_connector(request_delay=0)
            c.load_credentials({})
            with pytest.raises(requests.HTTPError):
                c._fetch_page({})
