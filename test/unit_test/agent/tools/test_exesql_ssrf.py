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
本模块收集 `test/unit_test/agent/tools/test_exesql_ssrf.py` 的单元测试，围绕 `exesql ssrf` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]


class _RecordingPyMySQL:
    """定义 `RecordingPyMySQL` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.dialed_host = None

    def connect(self, *args, **kwargs):
        """执行 `connect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.dialed_host = kwargs.get("host")
        raise RuntimeError("connection attempted")  # 之前 真实 DB I O


_fake_pymysql = _RecordingPyMySQL()


def _load_exesql_module():
    # 桩对象 重量级 并且 从而 模块 导入
    """执行 `加载 exesql 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    for name in ("pandas", "psycopg2", "pyodbc"):
        mod = types.ModuleType(name)
        mod.connect = lambda *a, **k: None
        sys.modules.setdefault(name, mod)

    pymysql_stub = types.ModuleType("pymysql")
    pymysql_stub.connect = _fake_pymysql.connect
    sys.modules["pymysql"] = pymysql_stub

    base = types.ModuleType("agent.tools.base")

    class _ToolParamBase:
        """定义 `ToolParamBase` 相关的测试辅助类型，服务当前单元测试。"""
        def __init__(self):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

    class _ToolBase:
        """定义 `ToolBase` 相关的测试辅助类型，服务当前单元测试。"""
        def __init__(self, *a, **k):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

    base.ToolParamBase = _ToolParamBase
    base.ToolBase = _ToolBase
    base.ToolMeta = dict
    for pkg in ("agent", "agent.tools"):
        sys.modules.setdefault(pkg, types.ModuleType(pkg))
    sys.modules["agent.tools.base"] = base

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    conn_utils = types.ModuleType("common.connection_utils")
    conn_utils.timeout = lambda *a, **k: lambda f: f
    sys.modules["common.connection_utils"] = conn_utils

    spec = importlib.util.spec_from_file_location("exesql_uut", _REPO_ROOT / "agent" / "tools" / "exesql.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_exesql_mod = _load_exesql_module()
ExeSQL = _exesql_mod.ExeSQL


def _build_exesql(host, db_type="mysql"):
    """执行 `构造 exesql` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cpn = ExeSQL.__new__(ExeSQL)
    cpn._canvas = SimpleNamespace()
    cpn._param = SimpleNamespace(
        host=host,
        port=3306,
        db_type=db_type,
        database="db",
        username="u",
        password="p",
    )
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    cpn.check_if_canceled = lambda *_a, **_k: False
    cpn.get_input_elements_from_text = lambda _sql: {}
    cpn.set_input_value = lambda *_a, **_k: None
    cpn.string_format = lambda sql, _args: sql
    return cpn


@pytest.mark.p2
@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "10.0.0.5"])
def test_internal_host_rejected_before_connect(host):
    """验证 `测试 internal host rejected 之前 connect` 场景的行为与断言结果保持一致。"""
    _fake_pymysql.dialed_host = None
    cpn = _build_exesql(host)
    with pytest.raises(Exception) as ei:
        cpn._invoke(sql="SELECT 1")
    assert "not allowed" in str(ei.value)
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert _fake_pymysql.dialed_host is None


@pytest.mark.p2
def test_empty_host_rejected():
    """验证 `测试 empty host rejected` 场景的行为与断言结果保持一致。"""
    cpn = _build_exesql("")
    with pytest.raises(Exception) as ei:
        cpn._invoke(sql="SELECT 1")
    assert "not allowed" in str(ei.value)


@pytest.mark.p2
def test_public_host_dials_validated_ip(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 public host dials validated ip` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(_exesql_mod, "assert_host_is_safe", lambda _h: "93.184.216.34")
    _fake_pymysql.dialed_host = None

    cpn = _build_exesql("db.example.com")
    with pytest.raises(Exception):
        cpn._invoke(sql="SELECT 1")  # RuntimeError 从 记录
    assert _fake_pymysql.dialed_host == "93.184.216.34"
