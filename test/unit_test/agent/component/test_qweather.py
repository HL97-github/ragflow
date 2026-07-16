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
本模块收集 `test/unit_test/agent/component/test_qweather.py` 的单元测试，围绕 `qweather` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from agent.tools import qweather as qweather_mod
from agent.tools.qweather import QWeather, QWeatherParam


def _make_tool(**overrides):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """构造 `make tool` 所需的测试数据或替身对象，便于复用场景搭建。"""
    tool = QWeather.__new__(QWeather)
    param = QWeatherParam()
    param.web_apikey = "test-key"
    for k, v in overrides.items():
        setattr(param, k, v)
    tool._param = param
    tool.check_if_canceled = lambda *a, **k: False
    out = {}
    tool.set_output = lambda k, v: out.__setitem__(k, v)
    tool.output = lambda k=None: out.get(k) if k else out
    return tool, out


class _FakeResp:
    """提供 `FakeResp` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, payload):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._payload = payload

    def json(self):
        """执行 `json` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._payload


def _patch_requests(monkeypatch, payloads):
    """封装 `补丁 请求` 相关补丁过程，方便测试时按需启用。"""
    calls = iter(payloads)

    def fake_get(*args, **kwargs):
        """提供 `伪造 get` 的测试替身逻辑，减少外部依赖干扰。"""
        return _FakeResp(next(calls))

    monkeypatch.setattr(qweather_mod.requests, "get", fake_get)


def test_param_instantiates():
    """验证 `测试 param instantiates` 场景的行为与断言结果保持一致。"""
    QWeatherParam()


def test_check_passes_with_defaults():
    """验证 `测试 检查 passes with defaults` 场景的行为与断言结果保持一致。"""
    param = QWeatherParam()
    param.web_apikey = "test-key"
    param.check()


def test_meta_exposes_query_parameter():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 meta 暴露 查询 parameter` 场景的行为与断言结果保持一致。"""
    meta = QWeatherParam().get_meta()
    params = meta["function"]["parameters"]
    assert "query" in params["properties"]
    assert "query" in params["required"]


def test_check_rejects_empty_apikey():
    """验证 `测试 检查 rejects empty apikey` 场景的行为与断言结果保持一致。"""
    param = QWeatherParam()
    param.web_apikey = ""
    with pytest.raises(ValueError):
        param.check()


def test_invoke_weather_now_returns_content(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke weather 现在 返回 content` 场景的行为与断言结果保持一致。"""
    _patch_requests(
        monkeypatch,
        [
            {"code": "200", "location": [{"id": "101010100"}]},
            {"code": "200", "now": {"temp": "25", "text": "Sunny"}},
        ],
    )
    tool, out = _make_tool(type="weather", time_period="now")
    res = tool._invoke(query="Beijing")
    assert "Sunny" in res
    assert out["formalized_content"] == res


def test_invoke_empty_query_returns_empty():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke empty 查询 返回 empty` 场景的行为与断言结果保持一致。"""
    tool, out = _make_tool()
    assert tool._invoke(query="") == ""
    assert out.get("formalized_content") == ""


def test_invoke_location_lookup_error_returns_message(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke location lookup 错误 返回 message` 场景的行为与断言结果保持一致。"""
    _patch_requests(monkeypatch, [{"code": "404"}])
    tool, out = _make_tool()
    res = tool._invoke(query="Nowhere")
    assert res.startswith("**Error**")
    assert "does not exist" in res
    assert out["formalized_content"] == res
