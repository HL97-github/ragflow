#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use it except in compliance with the License.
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
本模块收集 `test/unit_test/memory/utils/test_ob_conn_aggregation.py` 的单元测试，围绕 `ob conn aggregation` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from memory.utils.aggregation_utils import aggregate_by_field


class TestAggregateByField:
    """归类 `TestAggregateByField` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_messages_returns_empty_list(self):
        """验证 `测试 empty messages 返回 empty 列表` 场景的行为与断言结果保持一致。"""
        assert aggregate_by_field([], "message_type_kwd") == []
        assert aggregate_by_field(None, "message_type_kwd") == []

    def test_aggregates_field_values(self):
        """验证 `测试 aggregates field values` 场景的行为与断言结果保持一致。"""
        messages = [
            {"id": "m1", "message_type_kwd": "user", "content_ltks": "a", "message_id": "msg1", "memory_id": "mem1", "status_int": 1},
            {"id": "m2", "message_type_kwd": "assistant", "content_ltks": "b", "message_id": "msg2", "memory_id": "mem1", "status_int": 1},
            {"id": "m3", "message_type_kwd": "user", "content_ltks": "c", "message_id": "msg3", "memory_id": "mem1", "status_int": 1},
        ]
        out = aggregate_by_field(messages, "message_type_kwd")
        assert set(out) == {("user", 2), ("assistant", 1)}

    def test_single_doc_result(self):
        """验证 `测试 单个 doc result` 场景的行为与断言结果保持一致。"""
        messages = [{"id": "m1", "message_type_kwd": "user", "content_ltks": "x", "message_id": "msg1", "memory_id": "mem1", "status_int": 1}]
        out = aggregate_by_field(messages, "message_type_kwd")
        assert out == [("user", 1)]

    def test_pre_aggregated_value_count_rows(self):
        """验证 `测试 pre aggregated 值 计数 rows` 场景的行为与断言结果保持一致。"""
        messages = [
            {"value": "user", "count": 2},
            {"value": "assistant", "count": 1},
        ]
        out = aggregate_by_field(messages, "message_type_kwd")
        assert set(out) == {("user", 2), ("assistant", 1)}

    @pytest.mark.p2
    def test_aggregates_list_values_and_trims_whitespace(self):
        """验证 `测试 aggregates 列表 values 并且 trims whitespace` 场景的行为与断言结果保持一致。"""
        messages = [
            {"id": "m1", "tags_kwd": [" alpha ", "beta", ""]},
            {"id": "m2", "tags_kwd": ["alpha", " beta "]},
            {"id": "m3", "tags_kwd": ["gamma", None, 1]},
        ]
        out = aggregate_by_field(messages, "tags_kwd")
        assert set(out) == {("alpha", 2), ("beta", 2), ("gamma", 1)}

    @pytest.mark.p2
    def test_ignores_non_string_and_blank_scalar_values(self):
        """验证 `测试 ignores non 字符串 并且 blank scalar values` 场景的行为与断言结果保持一致。"""
        messages = [
            {"id": "m1", "message_type_kwd": "  "},
            {"id": "m2", "message_type_kwd": None},
            {"id": "m3", "message_type_kwd": 1},
            {"id": "m4", "message_type_kwd": "assistant"},
        ]
        out = aggregate_by_field(messages, "message_type_kwd")
        assert out == [("assistant", 1)]
