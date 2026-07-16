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
本模块收集 `test/unit_test/agent/test_canvas_at_split.py` 的单元测试，围绕 `canvas at 切分` 相关行为组织断言。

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


def _load_canvas_module(monkeypatch):
    """执行 `加载 canvas 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    def _stub_module(name, **attrs):
        """执行 `桩对象 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 导入 正确地
    for pkg_name, pkg_path in [
        ("common", repo_root / "common"),
        ("agent", repo_root / "agent"),
        ("agent.component", repo_root / "agent" / "component"),
    ]:
        pkg = ModuleType(pkg_name)
        pkg.__path__ = [str(pkg_path)]
        monkeypatch.setitem(sys.modules, pkg_name, pkg)

    _stub_module("agent.settings", FLOAT_ZERO=1e-8, PARAM_MAXDEPTH=5)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 不依赖 真实 一次 在
    class _ComponentBaseStub:
        """定义 `ComponentBaseStub` 相关的测试辅助类型，服务当前单元测试。"""

        def __init__(self, *a, **kw):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

    base_stub_mod = _stub_module("agent.component.base")
    base_stub_mod.ComponentBase = _ComponentBaseStub
    base_stub_mod.ComponentParamBase = type("ComponentParamBase", (), {"outputs": {}, "inputs": {}})

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 任意
    _stub_module("agent.component", component_class=lambda *_a, **_kw: MagicMock())

    _stub_module("agent.dsl_migration", normalize_chunker_dsl=lambda dsl: dsl)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    _stub_module("api.db.services.file_service", FileService=MagicMock())
    _stub_module("api.db.services.llm_service", LLMBundle=MagicMock())
    _stub_module("api.db.services.task_service", has_canceled=MagicMock(return_value=False))
    _stub_module(
        "api.db.joint_services.tenant_model_service",
        get_tenant_default_model_by_type=MagicMock(return_value=None),
    )
    _stub_module("common.constants", LLMType=MagicMock())
    _stub_module("common.misc_utils", get_uuid=lambda: "test-uuid", hash_str2int=lambda _s: 0, thread_pool_exec=lambda fn, *a, **kw: fn(*a, **kw))
    _stub_module(
        "common.token_utils",
        token_usage_sink=lambda *_a, **_kw: None,
        langfuse_run_attrs=lambda *_a, **_kw: {},
    )
    _stub_module("common.connection_utils", timeout=lambda *_a, **_kw: lambda fn: fn)
    _stub_module("common.exceptions", TaskCanceledException=type("TaskCanceledException", (Exception,), {}))
    _stub_module("rag.prompts.generator", chunks_format=MagicMock())
    _stub_module("rag.utils.redis_conn", REDIS_CONN=MagicMock())
    _stub_module("rag.utils.tts_cache", synthesize_with_cache=MagicMock())

    spec = importlib.util.spec_from_file_location("agent.canvas", repo_root / "agent" / "canvas.py")
    canvas_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "agent.canvas", canvas_mod)
    spec.loader.exec_module(canvas_mod)
    return canvas_mod


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _ComponentObjStub:
    """定义 `ComponentObjStub` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._store: dict = {}

    def output(self, var_nm):
        """执行 `output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._store.get(var_nm)

    def set_output(self, var_nm, value):
        """执行 `set output` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self._store[var_nm] = value


def _make_canvas(canvas_mod, components=None, globals_=None):
    """构造 `make canvas` 所需的测试数据或替身对象，便于复用场景搭建。"""

    inst = canvas_mod.Graph.__new__(canvas_mod.Graph)
    inst.globals = dict(globals_ or {})
    inst.components = dict(components or {})
    return inst


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.p2
def test_get_variable_value_preserves_at_in_var_name(monkeypatch):
    """验证 `测试 get variable 值 preserves at 在 var name` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    cpn_obj = _ComponentObjStub()
    cpn_obj.set_output("foo@bar", "value-1")

    canvas = _make_canvas(canvas_mod, components={"cpn-1": {"obj": cpn_obj}})

    result = canvas.get_variable_value("{cpn-1@foo@bar}")

    assert result == "value-1"


@pytest.mark.p2
def test_set_variable_value_preserves_at_in_var_name(monkeypatch):
    """验证 `测试 set variable 值 preserves at 在 var name` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    cpn_obj = _ComponentObjStub()
    canvas = _make_canvas(canvas_mod, components={"cpn-1": {"obj": cpn_obj}})

    canvas.set_variable_value("{cpn-1@foo@bar}", "value-2")

    assert cpn_obj.output("foo@bar") == "value-2"


@pytest.mark.p2
def test_get_variable_value_legacy_split_would_raise(monkeypatch):
    """验证 `测试 get variable 值 legacy 切分 would raise` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    cpn_obj = _ComponentObjStub()
    cpn_obj.set_output("nested@with@ats", {"nested": True})

    canvas = _make_canvas(canvas_mod, components={"cpn-1": {"obj": cpn_obj}})

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    result = canvas.get_variable_value("{cpn-1@nested@with@ats}")

    assert result == {"nested": True}


@pytest.mark.p2
def test_set_variable_value_then_get_round_trip(monkeypatch):
    """验证 `测试 set variable 值 then get round trip` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    cpn_obj = _ComponentObjStub()
    canvas = _make_canvas(canvas_mod, components={"cpn-1": {"obj": cpn_obj}})

    canvas.set_variable_value("{cpn-1@user@email}", "alice@example.com")

    assert canvas.get_variable_value("{cpn-1@user@email}") == "alice@example.com"


@pytest.mark.p2
def test_get_variable_value_missing_component_still_raises(monkeypatch):
    """验证 `测试 get variable 值 missing component 仍然 raises` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    canvas = _make_canvas(canvas_mod, components={})

    with pytest.raises(Exception, match="Can't find variable"):
        canvas.get_variable_value("{missing-cpn@foo@bar}")


@pytest.mark.p2
def test_get_variable_value_single_at_still_works(monkeypatch):
    """验证 `测试 get variable 值 单个 at 仍然 works` 场景的行为与断言结果保持一致。"""
    canvas_mod = _load_canvas_module(monkeypatch)

    cpn_obj = _ComponentObjStub()
    cpn_obj.set_output("normal_var", "normal-value")

    canvas = _make_canvas(canvas_mod, components={"cpn-1": {"obj": cpn_obj}})

    assert canvas.get_variable_value("{cpn-1@normal_var}") == "normal-value"
