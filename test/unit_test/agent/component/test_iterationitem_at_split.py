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
本模块收集 `test/unit_test/agent/component/test_iterationitem_at_split.py` 的单元测试，围绕 `iterationitem at 切分` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def _load_iterationitem_module(monkeypatch):
    """执行 `加载 iterationitem 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[4]

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    quart_stub = ModuleType("quart")
    quart_stub.make_response = MagicMock()
    quart_stub.jsonify = MagicMock()
    monkeypatch.setitem(sys.modules, "quart", quart_stub)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    common_pkg = ModuleType("common")
    common_pkg.__path__ = [str(repo_root / "common")]
    monkeypatch.setitem(sys.modules, "common", common_pkg)

    conn_spec = importlib.util.spec_from_file_location("common.connection_utils", repo_root / "common" / "connection_utils.py")
    conn_mod = importlib.util.module_from_spec(conn_spec)
    monkeypatch.setitem(sys.modules, "common.connection_utils", conn_mod)
    conn_spec.loader.exec_module(conn_mod)

    misc_spec = importlib.util.spec_from_file_location("common.misc_utils", repo_root / "common" / "misc_utils.py")
    misc_mod = importlib.util.module_from_spec(misc_spec)
    monkeypatch.setitem(sys.modules, "common.misc_utils", misc_mod)
    misc_spec.loader.exec_module(misc_mod)

    constants_mod = ModuleType("common.constants")

    class _RetCode:
        """定义 `RetCode` 相关的测试辅助类型，服务当前单元测试。"""

        SUCCESS = 0
        EXCEPTION_ERROR = 100

    constants_mod.RetCode = _RetCode
    monkeypatch.setitem(sys.modules, "common.constants", constants_mod)

    agent_pkg = ModuleType("agent")
    agent_pkg.__path__ = [str(repo_root / "agent")]
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)

    agent_settings = ModuleType("agent.settings")
    agent_settings.FLOAT_ZERO = 1e-8
    agent_settings.PARAM_MAXDEPTH = 5
    monkeypatch.setitem(sys.modules, "agent.settings", agent_settings)

    component_pkg = ModuleType("agent.component")
    component_pkg.__path__ = [str(repo_root / "agent" / "component")]
    monkeypatch.setitem(sys.modules, "agent.component", component_pkg)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    class _ComponentBaseStub:
        """定义 `ComponentBaseStub` 相关的测试辅助类型，服务当前单元测试。"""

        def __init__(self, *a, **kw):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

        def output(self, var_nm=None):
            """执行 `output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return ""

        def set_output(self, key, value):
            """执行 `set output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            pass

    class _ComponentParamBaseStub:
        """定义 `ComponentParamBaseStub` 相关的测试辅助类型，服务当前单元测试。"""

        def __init__(self):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            self.outputs = {}
            self.inputs = {}

        def check(self):
            """执行 `检查` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return True

    base_mod = ModuleType("agent.component.base")
    base_mod.ComponentBase = _ComponentBaseStub
    base_mod.ComponentParamBase = _ComponentParamBaseStub
    monkeypatch.setitem(sys.modules, "agent.component.base", base_mod)

    iterationitem_spec = importlib.util.spec_from_file_location(
        "agent.component.iterationitem",
        repo_root / "agent" / "component" / "iterationitem.py",
    )
    iterationitem_mod = importlib.util.module_from_spec(iterationitem_spec)
    monkeypatch.setitem(sys.modules, "agent.component.iterationitem", iterationitem_mod)
    iterationitem_spec.loader.exec_module(iterationitem_mod)
    return iterationitem_mod


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _ParentStub:
    """定义 `ParentStub` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, _id, outputs, component_name="Iteration"):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._id = _id
        self.component_name = component_name
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        normalized = {}
        for name, payload in outputs.items():
            entry = dict(payload)
            entry.setdefault("value", [])
            normalized[name] = entry
        self._param = SimpleNamespace(outputs=normalized)

    def output(self, var_nm):
        """执行 `output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._param.outputs.get(var_nm, {}).get("value", "")

    def set_output(self, key, value):
        """执行 `set output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if key not in self._param.outputs:
            self._param.outputs[key] = {"value": None, "type": str(type(value))}
        self._param.outputs[key]["value"] = value


class _ChildStub:
    """定义 `ChildStub` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, _id, parent, output_values):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._id = _id
        self._parent = parent
        self.component_name = "Generate"
        self._param = SimpleNamespace(outputs={k: {"value": v, "type": str(type(v))} for k, v in output_values.items()})

    def get_parent(self):
        """执行 `get parent` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._parent

    def output(self, var_nm):
        """执行 `output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._param.outputs.get(var_nm, {}).get("value", "")

    def set_output(self, key, value):
        """执行 `set output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if key not in self._param.outputs:
            self._param.outputs[key] = {"value": None, "type": str(type(value))}
        self._param.outputs[key]["value"] = value


class _CanvasStub:
    """定义 `CanvasStub` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, components):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.components = components

    def get_component_obj(self, cid):
        """执行 `get component obj` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self.components[cid]


def _make_iteration_item(module, canvas, parent):
    """构造 `make iteration item` 所需的测试数据或替身对象，便于复用场景搭建。"""
    inst = module.IterationItem.__new__(module.IterationItem)
    inst._canvas = canvas
    inst._id = "IterationItem:test"
    inst._param = SimpleNamespace(outputs={}, inputs={})
    inst._idx = 0
    inst.get_parent = MagicMock(return_value=parent)
    return inst


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.p2
def test_output_collation_accepts_at_in_var_name(monkeypatch):
    """验证 `测试 output collation accepts at 在 var name` 场景的行为与断言结果保持一致。"""
    module = _load_iterationitem_module(monkeypatch)

    parent_outputs = {
        "result": {"ref": "child-1@foo@bar"},
    }
    parent = _ParentStub("iter-pid", parent_outputs)

    child = _ChildStub(
        _id="child-1",
        parent=parent,
        output_values={"foo@bar": "value-A"},
    )

    canvas = _CanvasStub({"child-1": child})

    item = _make_iteration_item(module, canvas, parent)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    item.output_collation()

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert parent._param.outputs["result"]["value"] == ["value-A"]


@pytest.mark.p2
def test_output_collation_single_at_still_works(monkeypatch):
    """验证 `测试 output collation 单个 at 仍然 works` 场景的行为与断言结果保持一致。"""
    module = _load_iterationitem_module(monkeypatch)

    parent_outputs = {
        "result": {"ref": "child-1@normal_var"},
    }
    parent = _ParentStub("iter-pid", parent_outputs)

    child = _ChildStub(
        _id="child-1",
        parent=parent,
        output_values={"normal_var": "value-B"},
    )

    canvas = _CanvasStub({"child-1": child})

    item = _make_iteration_item(module, canvas, parent)

    item.output_collation()

    assert parent._param.outputs["result"]["value"] == ["value-B"]


@pytest.mark.p2
def test_output_collation_skips_non_matching_cid(monkeypatch):
    """验证 `测试 output collation skips non matching cid` 场景的行为与断言结果保持一致。"""
    module = _load_iterationitem_module(monkeypatch)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    parent_outputs = {
        "result": {"ref": "other-cid@foo@bar"},
    }
    parent = _ParentStub("iter-pid", parent_outputs)

    child = _ChildStub(
        _id="child-1",
        parent=parent,
        output_values={"foo@bar": "ignored"},
    )

    canvas = _CanvasStub({"child-1": child})

    item = _make_iteration_item(module, canvas, parent)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    item.output_collation()

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert parent._param.outputs["result"]["value"] == []
