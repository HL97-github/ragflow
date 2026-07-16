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
本模块收集 `test/unit_test/api/db/test_template_utils.py` 的单元测试，围绕 `template utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from api.db.template_utils import normalize_canvas_template_categories


@pytest.mark.p2
def test_normalize_canvas_template_categories_legacy_canvas_type():
    """验证 `测试 normalize canvas template categories legacy canvas 类型` 场景的行为与断言结果保持一致。"""
    payload = {"id": 1, "canvas_type": "Recommended"}

    normalized = normalize_canvas_template_categories(payload)

    assert normalized["canvas_type"] == "Recommended"
    assert normalized["canvas_types"] == ["Recommended"]


@pytest.mark.p2
def test_normalize_canvas_template_categories_with_canvas_types_only():
    """验证 `测试 normalize canvas template categories with canvas types 仅` 场景的行为与断言结果保持一致。"""
    payload = {
        "id": 1,
        "canvas_types": ["Recommended", "Agent", "Agent", "  ", 1, None],
    }

    normalized = normalize_canvas_template_categories(payload)

    assert normalized["canvas_type"] == "Recommended"
    assert normalized["canvas_types"] == ["Recommended", "Agent"]


@pytest.mark.p2
def test_normalize_canvas_template_categories_merges_legacy_and_new_field():
    """验证 `测试 normalize canvas template categories merges legacy 并且 新的 field` 场景的行为与断言结果保持一致。"""
    payload = {
        "id": 1,
        "canvas_type": "Marketing",
        "canvas_types": ["Recommended", "Marketing", "Agent"],
    }

    normalized = normalize_canvas_template_categories(payload)

    assert normalized["canvas_type"] == "Marketing"
    assert normalized["canvas_types"] == ["Marketing", "Recommended", "Agent"]


@pytest.mark.p2
def test_normalize_canvas_template_categories_no_valid_categories():
    """验证 `测试 normalize canvas template categories 没有 valid categories` 场景的行为与断言结果保持一致。"""
    payload = {"id": 1, "canvas_type": "   ", "canvas_types": [None, 3, "  "]}

    normalized = normalize_canvas_template_categories(payload)

    assert normalized["canvas_type"] is None
    assert normalized["canvas_types"] == []
