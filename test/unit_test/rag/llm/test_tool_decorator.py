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
本模块收集 `test/unit_test/rag/llm/test_tool_decorator.py` 的单元测试，围绕 `tool decorator` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio

import pytest

from rag.llm.tool_decorator import FunctionToolSession, is_tool, tool


@tool
def get_weather(city: str) -> str:
    """执行 `get weather` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return f"{city}: 21 C, partly cloudy"


@tool
def add(a: int, b: int = 1) -> int:
    """执行 `add` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return a + b


@tool
async def echo_async(text: str) -> str:
    """异步执行 `回显 异步` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return text


def test_tool_marks_callable_and_attaches_schema():
    """验证 `测试 tool marks callable 并且 attaches schema` 场景的行为与断言结果保持一致。"""
    assert is_tool(get_weather)
    schema = get_weather.openai_schema
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "get_weather"
    assert "current weather" in fn["description"].lower()
    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["city"]["type"] == "string"
    assert params["properties"]["city"]["description"] == "City name to look up."
    assert params["required"] == ["city"]


def test_required_vs_optional_from_defaults():
    """验证 `测试 required vs 可选 从 defaults` 场景的行为与断言结果保持一致。"""
    params = add.openai_schema["function"]["parameters"]
    assert params["properties"]["a"]["type"] == "integer"
    assert params["properties"]["b"]["type"] == "integer"
    assert params["required"] == ["a"]


def test_session_dispatches_sync_tool():
    """验证 `测试 session dispatches sync tool` 场景的行为与断言结果保持一致。"""
    session = FunctionToolSession([get_weather, add])
    result = session.tool_call("get_weather", {"city": "Beijing"})
    assert "Beijing" in result
    assert session.tool_call("add", {"a": 2, "b": 3}) == 5


def test_session_dispatches_async_tool():
    """验证 `测试 session dispatches 异步 tool` 场景的行为与断言结果保持一致。"""
    session = FunctionToolSession([echo_async])
    result = asyncio.run(session.tool_call_async("echo_async", {"text": "hi"}))
    assert result == "hi"


def test_session_rejects_unknown_name():
    """验证 `测试 session rejects unknown name` 场景的行为与断言结果保持一致。"""
    session = FunctionToolSession([get_weather])
    with pytest.raises(KeyError):
        asyncio.run(session.tool_call_async("nope", {}))


def test_session_rejects_non_mapping_arguments():
    """验证 `测试 session rejects non mapping arguments` 场景的行为与断言结果保持一致。"""
    session = FunctionToolSession([get_weather])
    with pytest.raises(TypeError):
        asyncio.run(session.tool_call_async("get_weather", ["Beijing"]))


def test_session_rejects_non_tool_callable():
    """验证 `测试 session rejects non tool callable` 场景的行为与断言结果保持一致。"""
    def plain(x):
        """执行 `plain` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return x

    with pytest.raises(TypeError):
        FunctionToolSession([plain])


def test_schemas_passthrough_for_bind_tools():
    """验证 `测试 schemas passthrough 用于 bind tools` 场景的行为与断言结果保持一致。"""
    session = FunctionToolSession([get_weather, add])
    schemas = session.schemas
    assert [s["function"]["name"] for s in schemas] == ["get_weather", "add"]


def test_async_tool_timeout_raises():
    """验证 `测试 异步 tool timeout raises` 场景的行为与断言结果保持一致。"""
    @tool
    async def slow() -> str:
        """异步执行 `slow` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        await asyncio.sleep(0.5)
        return "done"

    session = FunctionToolSession([slow])
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(session.tool_call_async("slow", {}, request_timeout=0.05))
