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
本模块收集 `test/unit_test/rag/llm/test_localai_model_list.py` 的单元测试，围绕 `localai model 列表` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag.llm.model_meta import LocalAI

pytestmark = pytest.mark.p2


def _build_tags_response(models):
    """执行 `构造 tags 响应` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {"models": models}


def _build_show_response(capabilities=None, context_length=8192):
    """执行 `构造 show 响应` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {
        "model_info": {"general.context_length": context_length},
        "capabilities": capabilities or ["completion"],
    }


def _make_async_cm(response_mock):
    """构造 `make 异步 cm` 所需的测试数据或替身对象，便于复用场景搭建。"""
    wrapper = MagicMock()
    wrapper.__aenter__ = AsyncMock(return_value=response_mock)
    wrapper.__aexit__ = AsyncMock(return_value=None)
    return wrapper


def _make_mock_resp(json_payload, status=200):
    """构造 `make 模拟 resp` 所需的测试数据或替身对象，便于复用场景搭建。"""
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_payload)
    return resp


async def _run_test(models_in, expected_names_out):
    """异步执行 `运行 测试` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    tags_payload = _build_tags_response(models_in)
    show_payload = _build_show_response()

    tags_resp = _make_mock_resp(tags_payload)
    show_resps = [_make_mock_resp(show_payload) for _ in models_in]

    # 返回 一个 上下文 管理器
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    session = MagicMock()
    session.get.return_value = _make_async_cm(tags_resp)
    session.post.side_effect = [_make_async_cm(r) for r in show_resps]

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    session_cls = MagicMock()
    session_cls.__aenter__ = AsyncMock(return_value=session)
    session_cls.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", return_value=session_cls):
        result = await LocalAI(api_key="", base_url="http://127.0.0.1:8080").get_model_list()

    assert [m["name"] for m in result] == expected_names_out


@pytest.mark.asyncio
async def test_get_model_list_strips_latest_tag():
    """验证 `测试 get model 列表 strips latest tag` 场景的行为与断言结果保持一致。"""
    await _run_test(
        [
            {"name": "lfm2.5-8b-a1b:latest", "model": "lfm2.5-8b-a1b:latest"},
            {"name": "qwen_qwen3.5-2b:latest", "model": "qwen_qwen3.5-2b:latest"},
        ],
        ["lfm2.5-8b-a1b", "qwen_qwen3.5-2b"],
    )


@pytest.mark.asyncio
async def test_get_model_list_strips_custom_tag():
    """验证 `测试 get model 列表 strips custom tag` 场景的行为与断言结果保持一致。"""
    await _run_test(
        [
            {"name": "llama3:7b", "model": "llama3:7b"},
            {"name": "mistral:q4_K_M", "model": "mistral:q4_K_M"},
        ],
        ["llama3", "mistral"],
    )


@pytest.mark.asyncio
async def test_get_model_list_no_tag_unchanged():
    """验证 `测试 get model 列表 没有 tag unchanged` 场景的行为与断言结果保持一致。"""
    await _run_test(
        [
            {"name": "gemma2-9b", "model": "gemma2-9b"},
            {"name": "phi3-mini", "model": "phi3-mini"},
        ],
        ["gemma2-9b", "phi3-mini"],
    )


@pytest.mark.asyncio
async def test_get_model_list_name_with_multiple_colons():
    """验证 `测试 get model 列表 name with multiple colons` 场景的行为与断言结果保持一致。"""
    await _run_test(
        [{"name": "registry.example.com/team/model:v1.0", "model": "registry.example.com/team/model:v1.0"}],
        ["registry.example.com/team/model"],
    )


@pytest.mark.asyncio
async def test_get_model_list_no_base_url_returns_empty():
    """验证 `测试 get model 列表 没有 base url 返回 empty` 场景的行为与断言结果保持一致。"""
    result = await LocalAI(api_key="", base_url=None).get_model_list()
    assert result == []


@pytest.mark.asyncio
async def test_get_model_list_tags_endpoint_non_200_returns_empty():
    """验证 `测试 get model 列表 tags endpoint non 200 返回 empty` 场景的行为与断言结果保持一致。"""
    tags_resp = _make_mock_resp({}, status=500)
    session = MagicMock()
    session.get.return_value = _make_async_cm(tags_resp)

    session_cls = MagicMock()
    session_cls.__aenter__ = AsyncMock(return_value=session)
    session_cls.__aexit__ = AsyncMock(return_value=None)

    with patch("aiohttp.ClientSession", return_value=session_cls):
        result = await LocalAI(api_key="", base_url="http://127.0.0.1:8080").get_model_list()

    assert result == []
