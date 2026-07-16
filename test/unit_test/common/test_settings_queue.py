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
本模块收集 `test/unit_test/common/test_settings_queue.py` 的单元测试，围绕 `settings queue` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from common.settings import get_svr_queue_name, get_svr_queue_names


class TestGetSvrQueueName:
    """归类 `TestGetSvrQueueName` 相关的测试场景，便于集中阅读断言意图。"""

    def test_default_suffix(self):
        """验证 `测试 默认 suffix` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_name(0)
        assert result == "te.0.common"

    def test_priority_zero(self):
        """验证 `测试 priority zero` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_name(0)
        assert result == "te.0.common"

    def test_priority_one(self):
        """验证 `测试 priority 一次` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_name(1)
        assert result == "te.1.common"

    def test_explicit_suffix_common(self):
        """验证 `测试 explicit suffix 通用` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_name(0, "common")
        assert result == "te.0.common"

    def test_suffix_parameter_ignored(self):
        """验证 `测试 suffix parameter ignored` 场景的行为与断言结果保持一致。"""

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        result_default = get_svr_queue_name(0, "common")
        result_resume = get_svr_queue_name(0, "resume")
        result_graphrag = get_svr_queue_name(0, "graphrag")

        # 全部 返回 相同 值 是
        assert result_default == result_resume == result_graphrag == "te.0.common"

    def test_format_structure(self):
        """验证 `测试 format structure` 场景的行为与断言结果保持一致。"""

        for priority in [0, 1]:
            result = get_svr_queue_name(priority)
            parts = result.split(".")
            assert len(parts) == 3
            assert parts[0] == "te"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            assert parts[1] == str(priority)
            assert parts[2] == "common"

    def test_different_priorities_produce_different_results(self):
        """验证 `测试 different priorities produce different results` 场景的行为与断言结果保持一致。"""

        result_0 = get_svr_queue_name(0)
        result_1 = get_svr_queue_name(1)

        assert result_0 != result_1
        assert result_0 == "te.0.common"
        assert result_1 == "te.1.common"

    def test_with_various_priority_values(self):
        """验证 `测试 with various priority values` 场景的行为与断言结果保持一致。"""

        # 测试 其他 到 是
        for priority in [2, 5, 10, 100]:
            result = get_svr_queue_name(priority)
            expected = f"te.{priority}.common"
            assert result == expected

    def test_returns_string_type(self):
        """验证 `测试 返回 字符串 类型` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_name(0)
        assert isinstance(result, str)

    def test_no_whitespace_issues(self):
        """验证 `测试 没有 whitespace 问题` 场景的行为与断言结果保持一致。"""

        for priority in [0, 1]:
            result = get_svr_queue_name(priority)
            assert " " not in result
            assert "\t" not in result
            assert "\n" not in result


class TestGetSvrQueueNames:
    """归类 `TestGetSvrQueueNames` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_list(self):
        """验证 `测试 返回 列表` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("common")
        assert isinstance(result, list)

    def test_returns_two_queues(self):
        """验证 `测试 返回 两个 queues` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("common")
        assert len(result) == 2

    def test_sorted_high_to_low(self):
        """验证 `测试 sorted high 到 low` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("common")
        assert result[0] == "te.1.common"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert result[1] == "te.0.common"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_expected_values(self):
        """验证 `测试 expected values` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("common")
        expected = ["te.1.common", "te.0.common"]
        assert result == expected

    def test_suffix_parameter_passed_through(self):
        """验证 `测试 suffix parameter passed 通过` 场景的行为与断言结果保持一致。"""

        # 全部 相同 到 在
        result_common = get_svr_queue_names("common")
        result_resume = get_svr_queue_names("resume")
        result_graphrag = get_svr_queue_names("graphrag")

        expected = ["te.1.common", "te.0.common"]
        assert result_common == expected
        assert result_resume == expected  # 是
        assert result_graphrag == expected  # 是

    def test_all_elements_are_strings(self):
        """验证 `测试 全部 elements 会 strings` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("common")
        for item in result:
            assert isinstance(item, str)

    def test_consistent_results(self):
        """验证 `测试 consistent results` 场景的行为与断言结果保持一致。"""

        result1 = get_svr_queue_names("common")
        result2 = get_svr_queue_names("common")
        result3 = get_svr_queue_names("common")

        assert result1 == result2 == result3

    def test_with_empty_suffix(self):
        """验证 `测试 with empty suffix` 场景的行为与断言结果保持一致。"""

        result = get_svr_queue_names("")
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert result == ["te.1.common", "te.0.common"]


class TestGetSvrQueueNameWithMockedConstant:
    """归类 `TestGetSvrQueueNameWithMockedConstant` 相关的测试场景，便于集中阅读断言意图。"""

    def test_with_custom_queue_name(self):
        """验证 `测试 with custom queue name` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        import common.settings as settings_mod

        original_value = settings_mod.SVR_QUEUE_NAME
        try:
            settings_mod.SVR_QUEUE_NAME = "custom_queue"
            result = settings_mod.get_svr_queue_name(0)
            assert result == "custom_queue.0.common"

            result = settings_mod.get_svr_queue_name(1)
            assert result == "custom_queue.1.common"
        finally:
            settings_mod.SVR_QUEUE_NAME = original_value

    def test_with_custom_queue_names(self):
        """验证 `测试 with custom queue names` 场景的行为与断言结果保持一致。"""
        import common.settings as settings_mod

        original_value = settings_mod.SVR_QUEUE_NAME
        try:
            settings_mod.SVR_QUEUE_NAME = "custom_queue"
            result = settings_mod.get_svr_queue_names("common")
            assert result == ["custom_queue.1.common", "custom_queue.0.common"]
        finally:
            settings_mod.SVR_QUEUE_NAME = original_value
