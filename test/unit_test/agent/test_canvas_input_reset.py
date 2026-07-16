"""
模块概述：
本模块收集 `test/unit_test/agent/test_canvas_input_reset.py` 的单元测试，围绕 `canvas 输入 重置` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

# 桩对象 仅 — 真实 Canvas 在
# 导入 一个
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _StubComponent:
    """定义 `StubComponent` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, name):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.component_name = name
        self.reset_calls = []

    def reset(self, only_output=False):
        """执行 `重置` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.reset_calls.append(only_output)


class _StubCanvas:
    """定义 `StubCanvas` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.components = {
            "begin": {"obj": _StubComponent("begin")},
            "fillup1": {"obj": _StubComponent("UserFillUp")},
            "agent1": {"obj": _StubComponent("Agent")},
            "message1": {"obj": _StubComponent("Message")},
        }
        self.path = ["begin", "fillup1", "agent1", "message1"]

    def reset_path_components_inputs(self):
        """执行 `重置 路径 components inputs` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        path_set = set(self.path)
        for k, cpn in self.components.items():
            if k in path_set:
                is_begin = self.components[k]["obj"].component_name.lower() == "begin"
                self.components[k]["obj"].reset(only_output=is_begin)


def test_begin_is_reset_with_only_output_true():
    """验证 `测试 begin 是 重置 with 仅 output true` 场景的行为与断言结果保持一致。"""
    canvas = _StubCanvas()
    canvas.reset_path_components_inputs()
    assert canvas.components["begin"]["obj"].reset_calls == [True]


def test_non_begin_path_components_are_reset_with_only_output_false():
    """验证 `测试 non begin 路径 components 会 重置 with 仅 output false` 场景的行为与断言结果保持一致。"""
    canvas = _StubCanvas()
    canvas.reset_path_components_inputs()
    assert canvas.components["fillup1"]["obj"].reset_calls == [False]
    assert canvas.components["agent1"]["obj"].reset_calls == [False]
    assert canvas.components["message1"]["obj"].reset_calls == [False]


def test_only_path_components_are_reset():
    """验证 `测试 仅 路径 components 会 重置` 场景的行为与断言结果保持一致。"""

    class _StrictCanvas(_StubCanvas):
        """定义 `StrictCanvas` 相关的测试辅助类型，服务当前单元测试。"""
        def __init__(self):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            super().__init__()
            self.components["unrelated"] = {"obj": _StubComponent("Categorize")}

    canvas = _StrictCanvas()
    canvas.reset_path_components_inputs()
    assert canvas.components["unrelated"]["obj"].reset_calls == []


def test_inputs_reset_flag_is_passed_to_non_begin_components():
    """验证 `测试 inputs 重置 flag 是 passed 到 non begin components` 场景的行为与断言结果保持一致。"""
    canvas = _StubCanvas()
    canvas.reset_path_components_inputs()
    for cpn_id in ("fillup1", "agent1", "message1"):
        reset_calls = canvas.components[cpn_id]["obj"].reset_calls
        assert reset_calls == [False], (
            f"component {cpn_id} should be reset with only_output=False "
            f"so _param.inputs is cleared between canvas runs; got {reset_calls}"
        )
