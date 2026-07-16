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
本模块收集 `test/unit_test/data_source/test_imap_connector_addr_parsing.py` 的单元测试，围绕 `imap connector addr 解析` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import logging

import pytest

from common.data_source.imap_connector import _parse_addrs, _parse_singular_addr

pytestmark = pytest.mark.p2


class TestParseAddrs:
    """归类 `TestParseAddrs` 相关的测试场景，便于集中阅读断言意图。"""
    def test_empty_header_returns_empty_list(self):
        """验证 `测试 empty header 返回 empty 列表` 场景的行为与断言结果保持一致。"""
        assert _parse_addrs("") == []

    def test_simple_address(self):
        """验证 `测试 simple address` 场景的行为与断言结果保持一致。"""
        assert _parse_addrs("user@example.com") == [("", "user@example.com")]

    def test_address_with_display_name(self):
        """验证 `测试 address with display name` 场景的行为与断言结果保持一致。"""
        assert _parse_addrs("Alice <alice@example.com>") == [("Alice", "alice@example.com")]

    def test_quoted_display_name_with_comma_returns_single_address(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 quoted display name with comma 返回 单个 address` 场景的行为与断言结果保持一致。"""
        result = _parse_addrs('"Schlüter, Sabine" <sabine.schlueter@ihklw.de>')
        assert result == [("Schlüter, Sabine", "sabine.schlueter@ihklw.de")]

    def test_multiple_addresses_comma_separated(self):
        """验证 `测试 multiple addresses comma separated` 场景的行为与断言结果保持一致。"""
        result = _parse_addrs("a@example.com, b@example.com")
        assert result == [("", "a@example.com"), ("", "b@example.com")]

    def test_multiple_addresses_with_quoted_comma_in_name(self):
        """验证 `测试 multiple addresses with quoted comma 在 name` 场景的行为与断言结果保持一致。"""
        result = _parse_addrs('"Wilkens, Michael" <m@example.com>, "Müller, Hans" <h@example.com>')
        assert result == [
            ("Wilkens, Michael", "m@example.com"),
            ("Müller, Hans", "h@example.com"),
        ]


class TestParseSingularAddr:
    """归类 `TestParseSingularAddr` 相关的测试场景，便于集中阅读断言意图。"""
    def test_empty_header_returns_unknown(self):
        """验证 `测试 empty header 返回 unknown` 场景的行为与断言结果保持一致。"""
        assert _parse_singular_addr("") == ("Unknown", "unknown@example.com")

    def test_single_address(self):
        """验证 `测试 单个 address` 场景的行为与断言结果保持一致。"""
        assert _parse_singular_addr("Alice <alice@example.com>") == (
            "Alice",
            "alice@example.com",
        )

    def test_quoted_comma_display_name_does_not_raise(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 quoted comma display name 会 不 raise` 场景的行为与断言结果保持一致。"""
        assert _parse_singular_addr('"Schlüter, Sabine" <sabine.schlueter@ihklw.de>') == ("Schlüter, Sabine", "sabine.schlueter@ihklw.de")

    def test_multi_address_header_warns_and_returns_first(self, caplog):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 multi address header warns 并且 返回 first` 场景的行为与断言结果保持一致。"""
        header = '"User A" <a@example.com>, "User B" <b@example.com>'
        with caplog.at_level(logging.WARNING):
            result = _parse_singular_addr(header)
        assert result == ("User A", "a@example.com")
        assert any("Multiple addresses" in rec.message for rec in caplog.records), f"expected warning about multiple addresses, got: {caplog.records}"

    def test_multi_address_header_does_not_raise(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 multi address header 会 不 raise` 场景的行为与断言结果保持一致。"""
        try:
            _parse_singular_addr("a@example.com, b@example.com")
        except RuntimeError as e:  # pragma: no cover - guard only
            pytest.fail(f"_parse_singular_addr unexpectedly raised: {e}")
