#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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

"""
模块概述：
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_constants.py` 的单元测试，围绕 `constants` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from rag.svr.task_executor_refactor.constants import CANVAS_DEBUG_DOC_ID


class TestConstants:
    """归类 `TestConstants` 相关的测试场景，便于集中阅读断言意图。"""

    def test_canvas_debug_doc_id_exists(self):
        """验证 `测试 canvas debug doc id 存在` 场景的行为与断言结果保持一致。"""
        assert CANVAS_DEBUG_DOC_ID is not None

    @pytest.mark.parametrize("expected_type", [str])
    def test_canvas_debug_doc_id_type(self, expected_type):
        """验证 `测试 canvas debug doc id 类型` 场景的行为与断言结果保持一致。"""
        assert isinstance(CANVAS_DEBUG_DOC_ID, expected_type)

    @pytest.mark.parametrize("expected_value", ["dataflow_x"])
    def test_canvas_debug_doc_id_value(self, expected_value):
        """验证 `测试 canvas debug doc id 值` 场景的行为与断言结果保持一致。"""
        assert CANVAS_DEBUG_DOC_ID == expected_value

    def test_canvas_debug_doc_id_not_empty(self):
        """验证 `测试 canvas debug doc id 不 empty` 场景的行为与断言结果保持一致。"""
        assert len(CANVAS_DEBUG_DOC_ID) > 0
