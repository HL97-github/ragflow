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
模块概述：
本模块收集 `test/unit_test/api/utils/test_nickname_validation.py` 的单元测试，围绕 `nickname validation` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from api.constants import NICKNAME_MAX_LENGTH
from api.utils.nickname_validation import validate_nickname
from common.constants import RetCode


@pytest.mark.parametrize(
    "nickname",
    [
        "John Doe",
        "张三",
        "O'Brien",
        "valid-name_123",
        "a" * NICKNAME_MAX_LENGTH,
    ],
)
def test_validate_nickname_accepts_valid_values(nickname):
    """验证 `测试 validate nickname accepts valid values` 场景的行为与断言结果保持一致。"""
    message, code = validate_nickname(nickname)
    assert message is None
    assert code is None


@pytest.mark.parametrize(
    "nickname, expected_message",
    [
        (None, "Nickname is required."),
        ("", "Nickname cannot be empty."),
        ("   ", "Nickname cannot be empty."),
        ("carh!@#$%^&*()_+WFAGD", "Nickname contains invalid characters."),
        ("John\tDoe", "Nickname contains invalid characters."),
        ("John\nDoe", "Nickname contains invalid characters."),
        ("a" * (NICKNAME_MAX_LENGTH + 1), f"Nickname must be at most {NICKNAME_MAX_LENGTH} characters."),
    ],
)
def test_validate_nickname_rejects_invalid_values(nickname, expected_message):
    """验证 `测试 validate nickname rejects invalid values` 场景的行为与断言结果保持一致。"""
    message, code = validate_nickname(nickname)
    assert message == expected_message
    assert code == RetCode.ARGUMENT_ERROR


def test_validate_nickname_rejects_non_string_input():
    """验证 `测试 validate nickname rejects non 字符串 输入` 场景的行为与断言结果保持一致。"""
    message, code = validate_nickname(123)
    assert message == "Nickname must be a string."
    assert code == RetCode.ARGUMENT_ERROR
