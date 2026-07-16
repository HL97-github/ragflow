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
本模块收集 `test/unit_test/api/apps/restful_apis/test_chat_completions_sanitize_floats.py` 的单元测试，围绕 `聊天 completions sanitize floats` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest


def _load_sanitize_function():
    """执行 `加载 sanitize function` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[5]
    source = (repo_root / "api" / "apps" / "restful_apis" / "chat_api.py").read_text()
    tree = ast.parse(source)
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_sanitize_json_floats":
            fn_node = node
            break
    assert fn_node is not None, "_sanitize_json_floats not found in chat_api.py"
    extracted = ast.Module(body=[fn_node], type_ignores=[])
    ns = {"math": math}
    exec(compile(extracted, str(repo_root / "api/apps/restful_apis/chat_api.py"), "exec"), ns)
    return ns["_sanitize_json_floats"]


_sanitize = _load_sanitize_function()


@pytest.mark.p1
class TestSanitizeJsonFloats:
    """归类 `TestSanitizeJsonFloats` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p1
    def test_passthrough_for_healthy_values(self):
        """验证 `测试 passthrough 用于 healthy values` 场景的行为与断言结果保持一致。"""
        assert _sanitize(0) == 0
        assert _sanitize(1.5) == 1.5
        assert _sanitize(-3.25) == -3.25
        assert _sanitize("hello") == "hello"
        assert _sanitize(None) is None
        assert _sanitize(True) is True
        assert _sanitize(False) is False
        assert _sanitize([1, 2, 3]) == [1, 2, 3]
        assert _sanitize({"a": 1, "b": "x"}) == {"a": 1, "b": "x"}

    @pytest.mark.p1
    def test_nan_becomes_none(self):
        """验证 `测试 nan becomes none` 场景的行为与断言结果保持一致。"""
        assert _sanitize(float("nan")) is None

    @pytest.mark.p1
    @pytest.mark.parametrize("value", [float("inf"), float("-inf")])
    def test_positive_and_negative_infinity_become_none(self, value):
        """验证 `测试 positive 并且 negative infinity become none` 场景的行为与断言结果保持一致。"""
        assert _sanitize(value) is None

    @pytest.mark.p1
    def test_nan_inside_dict_replaced(self):
        """验证 `测试 nan inside dict replaced` 场景的行为与断言结果保持一致。"""
        out = _sanitize({"similarity": float("nan"), "doc_id": "abc", "score": 0.42})
        assert out == {"similarity": None, "doc_id": "abc", "score": 0.42}

    @pytest.mark.p1
    def test_inf_inside_list_replaced(self):
        """验证 `测试 inf inside 列表 replaced` 场景的行为与断言结果保持一致。"""
        out = _sanitize([1, float("inf"), 2, float("-inf"), 3])
        assert out == [1, None, 2, None, 3]

    @pytest.mark.p1
    def test_deeply_nested_chunks_format(self):
        """验证 `测试 deeply nested 分块 format` 场景的行为与断言结果保持一致。"""
        payload = {
            "answer": "...",
            "reference": {
                "chunks": [
                    {
                        "id": "c1",
                        "similarity": float("nan"),
                        "vector_similarity": 0.81,
                        "term_similarity": 0.62,
                    },
                    {
                        "id": "c2",
                        "similarity": 0.74,
                        "vector_similarity": float("inf"),
                        "term_similarity": 0.55,
                    },
                ]
            },
        }
        out = _sanitize(payload)
        assert out["answer"] == "..."
        chunks = out["reference"]["chunks"]
        assert chunks[0] == {
            "id": "c1",
            "similarity": None,
            "vector_similarity": 0.81,
            "term_similarity": 0.62,
        }
        assert chunks[1] == {
            "id": "c2",
            "similarity": 0.74,
            "vector_similarity": None,
            "term_similarity": 0.55,
        }

    @pytest.mark.p1
    def test_tuples_are_walked_and_returned_as_tuples(self):
        """验证 `测试 tuples 会 walked 并且 returned 作为 tuples` 场景的行为与断言结果保持一致。"""
        out = _sanitize((1, float("nan"), 3))
        assert out == (1, None, 3)
        assert isinstance(out, tuple)

    @pytest.mark.p1
    def test_numpy_float32_nan_caught_via_math_isnan(self):
        """验证 `测试 numpy float32 nan caught 通过 math isnan` 场景的行为与断言结果保持一致。"""
        np = pytest.importorskip("numpy")

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert _sanitize(np.float64("nan")) is None

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 是
        assert _sanitize(np.float32("nan")) is None
        assert _sanitize(np.float16("nan")) is None

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert _sanitize(np.float32(1.5)) == pytest.approx(1.5)

    @pytest.mark.p1
    def test_strings_are_not_treated_as_numeric(self):
        """验证 `测试 strings 会 不 treated 作为 numeric` 场景的行为与断言结果保持一致。"""
        assert _sanitize("NaN") == "NaN"
        assert _sanitize("Infinity") == "Infinity"
        assert _sanitize({"label": "NaN"}) == {"label": "NaN"}
