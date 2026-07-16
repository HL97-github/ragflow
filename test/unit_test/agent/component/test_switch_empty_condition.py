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
本模块收集 `test/unit_test/agent/component/test_switch_empty_condition.py` 的单元测试，围绕 `switch empty condition` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from types import SimpleNamespace

import pytest

from agent.component.switch import Switch


pytestmark = [pytest.mark.p1]


class _FakeCanvas:
    """提供 `FakeCanvas` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, refs=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._refs = refs or {}

    def get_variable_value(self, token):
        """执行 `get variable 值` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._refs.get(token)

    def get_component_name(self, cpn_id):
        """执行 `get component name` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return cpn_id


def _make_switch(conditions, end_cpn_ids, refs=None):
    """构造 `make switch` 所需的测试数据或替身对象，便于复用场景搭建。"""
    sw = Switch.__new__(Switch)
    sw._param = SimpleNamespace(conditions=conditions, end_cpn_ids=end_cpn_ids)
    sw._canvas = _FakeCanvas(refs)
    sw.check_if_canceled = lambda _msg: False
    sw.set_input_value = lambda *_args, **_kwargs: None
    outputs = {}
    sw.set_output = lambda key, value: outputs.__setitem__(key, value)
    sw._invoke()
    return outputs


def test_empty_condition_falls_through_to_end():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 empty condition falls 通过 到 end` 场景的行为与断言结果保持一致。"""
    conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "", "operator": "contains", "value": "x"}],
            "to": ["TARGET"],
        }
    ]
    outputs = _make_switch(conditions, end_cpn_ids=["END"])
    assert outputs["_next"] == ["END"]


def test_empty_and_items_fall_through_to_end():
    """验证 `测试 empty 并且 items fall 通过 到 end` 场景的行为与断言结果保持一致。"""
    conditions = [
        {
            "logical_operator": "and",
            "items": [],
            "to": ["TARGET"],
        }
    ]
    outputs = _make_switch(conditions, end_cpn_ids=["END"])
    assert outputs["_next"] == ["END"]


def test_satisfied_and_condition_still_routes():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 satisfied 并且 condition 仍然 routes` 场景的行为与断言结果保持一致。"""
    conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "c@out", "operator": "contains", "value": "hello"}],
            "to": ["TARGET"],
        }
    ]
    outputs = _make_switch(conditions, end_cpn_ids=["END"], refs={"c@out": "hello world"})
    assert outputs["_next"] == ["TARGET"]
