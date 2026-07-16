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
本模块收集 `test/unit_test/common/test_float_utils.py` 的单元测试，围绕 `float utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import math
from common.float_utils import get_float


class TestGetFloat:
    """归类 `TestGetFloat` 相关的测试场景，便于集中阅读断言意图。"""
    def test_valid_float_string(self):
        """验证 `测试 valid float 字符串` 场景的行为与断言结果保持一致。"""
        assert get_float("3.14") == 3.14
        assert get_float("-2.5") == -2.5
        assert get_float("0.0") == 0.0
        assert get_float("123.456") == 123.456

    def test_valid_integer_string(self):
        """验证 `测试 valid integer 字符串` 场景的行为与断言结果保持一致。"""
        assert get_float("42") == 42.0
        assert get_float("-100") == -100.0
        assert get_float("0") == 0.0

    def test_valid_numbers(self):
        """验证 `测试 valid numbers` 场景的行为与断言结果保持一致。"""
        assert get_float(3.14) == 3.14
        assert get_float(-2.5) == -2.5
        assert get_float(42) == 42.0
        assert get_float(0) == 0.0

    def test_none_input(self):
        """验证 `测试 none 输入` 场景的行为与断言结果保持一致。"""
        result = get_float(None)
        assert math.isinf(result)
        assert result < 0  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_invalid_strings(self):
        """验证 `测试 invalid strings` 场景的行为与断言结果保持一致。"""
        result = get_float("invalid")
        assert math.isinf(result)
        assert result < 0

        result = get_float("12.34.56")
        assert math.isinf(result)
        assert result < 0

        result = get_float("")
        assert math.isinf(result)
        assert result < 0

    def test_boolean_input(self):
        """验证 `测试 boolean 输入` 场景的行为与断言结果保持一致。"""
        assert get_float(True) == 1.0
        assert get_float(False) == 0.0

    def test_special_float_strings(self):
        """验证 `测试 special float strings` 场景的行为与断言结果保持一致。"""
        assert get_float("inf") == float("inf")
        assert get_float("-inf") == float("-inf")

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        result = get_float("nan")
        assert math.isnan(result)

    def test_very_large_numbers(self):
        """验证 `测试 very large numbers` 场景的行为与断言结果保持一致。"""
        assert get_float("1e308") == 1e308
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        large_result = get_float("1e500")
        assert math.isinf(large_result)

    def test_whitespace_strings(self):
        """验证 `测试 whitespace strings` 场景的行为与断言结果保持一致。"""
        assert get_float("  3.14  ") == 3.14
        result = get_float("  invalid  ")
        assert math.isinf(result)
        assert result < 0
