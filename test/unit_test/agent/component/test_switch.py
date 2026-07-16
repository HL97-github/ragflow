"""
模块概述：
本模块收集 `test/unit_test/agent/component/test_switch.py` 的单元测试，围绕 `switch` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from agent.component.switch import Switch, SwitchParam


class _Canvas:
    """定义 `Canvas` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, variables=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.variables = variables or {}

    def is_canceled(self):
        """执行 `是 已取消` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return False

    def get_variable_value(self, cpn_id):
        """执行 `get variable 值` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self.variables[cpn_id]

    def get_component_name(self, cpn_id):
        """执行 `get component name` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return cpn_id


def _switch(param, variables=None):
    """执行 `switch` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cpn = Switch.__new__(Switch)
    cpn._canvas = _Canvas(variables)
    cpn._id = "switch"
    cpn._param = param
    return cpn


def test_switch_empty_condition_falls_through_to_else():
    """验证 `测试 switch empty condition falls 通过 到 else` 场景的行为与断言结果保持一致。"""
    param = SwitchParam()
    param.conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "", "operator": "=", "value": "yes"}],
            "to": ["case_target"],
        }
    ]
    param.end_cpn_ids = ["else_target"]

    cpn = _switch(param)
    cpn._invoke()

    assert cpn.output("_next") == ["else_target"]
    assert cpn.output("next") == ["else_target"]


def test_switch_non_empty_and_condition_still_matches():
    """验证 `测试 switch non empty 并且 condition 仍然 matches` 场景的行为与断言结果保持一致。"""
    param = SwitchParam()
    param.conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "answer", "operator": "=", "value": "yes"}],
            "to": ["case_target"],
        }
    ]
    param.end_cpn_ids = ["else_target"]

    cpn = _switch(param, {"answer": "yes"})
    cpn._invoke()

    assert cpn.output("_next") == ["case_target"]
    assert cpn.output("next") == ["case_target"]


@pytest.mark.p1
def test_switch_none_input_contains_falls_through_to_else():
    """验证 `测试 switch none 输入 contains falls 通过 到 else` 场景的行为与断言结果保持一致。"""
    param = SwitchParam()
    param.conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "answer", "operator": "contains", "value": "foo"}],
            "to": ["case_target"],
        }
    ]
    param.end_cpn_ids = ["else_target"]

    cpn = _switch(param, {"answer": None})
    cpn._invoke()

    assert cpn.output("_next") == ["else_target"]
    assert cpn.output("next") == ["else_target"]


@pytest.mark.p1
def test_switch_none_value_contains_does_not_raise():
    """验证 `测试 switch none 值 contains 会 不 raise` 场景的行为与断言结果保持一致。"""
    param = SwitchParam()
    param.conditions = [
        {
            "logical_operator": "and",
            "items": [{"cpn_id": "answer", "operator": "contains", "value": None}],
            "to": ["case_target"],
        }
    ]
    param.end_cpn_ids = ["else_target"]

    cpn = _switch(param, {"answer": "foobar"})
    cpn._invoke()

    assert cpn.output("_next") == ["case_target"]
    assert cpn.output("next") == ["case_target"]
