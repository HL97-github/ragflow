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
本模块收集 `test/unit_test/api/apps/restful_apis/test_openai_stream_no_duplicate.py` 的单元测试，围绕 `OpenAI stream 没有 duplicate` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


class _PassthroughManager:
    """定义 `PassthroughManager` 相关的测试辅助类型，服务当前单元测试。"""
    def route(self, *_args, **_kwargs):
        """执行 `route` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return lambda func: func


def _stub(monkeypatch, name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _load_openai_api(monkeypatch):
    """执行 `加载 OpenAI API` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[5]
    apps_mod = ModuleType("api.apps")
    apps_mod.__path__ = [str(repo_root / "api" / "apps")]
    apps_mod.current_user = SimpleNamespace(id="tenant-1")
    apps_mod.login_required = lambda func: func
    monkeypatch.setitem(sys.modules, "api.apps", apps_mod)

    _stub(monkeypatch, "quart", Response=object, jsonify=lambda *a, **k: None)
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 不依赖 到 已打桩
    _stub(
        monkeypatch,
        "api.apps.restful_apis._generation_params",
        extract_generation_config=lambda req: {},
        merge_generation_config=lambda *_a, **_k: None,
    )
    _stub(monkeypatch, "api.db.services.dialog_service", DialogService=SimpleNamespace(), async_chat=lambda *_a, **_k: None)
    _stub(monkeypatch, "api.db.services.doc_metadata_service", DocMetadataService=SimpleNamespace())
    _stub(
        monkeypatch,
        "api.db.joint_services.tenant_model_service",
        get_model_config_from_provider_instance=lambda *_a, **_k: {},
        resolve_model_config=lambda *_a, **_k: {},
        get_api_key=lambda *_a, **_k: "key",
    )
    _stub(
        monkeypatch,
        "api.utils.api_utils",
        get_error_data_result=lambda *a, **k: {"code": 102},
        get_request_json=lambda: {},
        validate_request=lambda *_a, **_k: lambda func: func,
    )
    _stub(monkeypatch, "common.constants", RetCode=SimpleNamespace(ARGUMENT_ERROR=102), StatusEnum=SimpleNamespace(VALID=SimpleNamespace(value="1")))
    _stub(monkeypatch, "common.metadata_utils", convert_conditions=lambda *_a, **_k: None, meta_filter=lambda *_a, **_k: [])
    # 稳定可复现 token 从而 是
    _stub(monkeypatch, "common.token_utils", num_tokens_from_string=lambda s: len(s or ""))
    # 分块 载荷 用于 测试
    _stub(monkeypatch, "rag.prompts.generator", chunks_format=lambda reference: list(reference) if isinstance(reference, list) else [])
    _stub(monkeypatch, "api.utils.reference_metadata_utils", enrich_chunks_with_document_metadata=lambda *_a, **_k: None)

    module_path = repo_root / "api" / "apps" / "restful_apis" / "openai_api.py"
    spec = importlib.util.spec_from_file_location("test_openai_stream_openai_api", module_path)
    module = importlib.util.module_from_spec(spec)
    module.manager = _PassthroughManager()
    monkeypatch.setitem(sys.modules, "test_openai_stream_openai_api", module)
    spec.loader.exec_module(module)
    return module


async def _aiter(events):
    """异步执行 `aiter` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    for event in events:
        yield event


def _collect_sse(module, events, **kwargs):
    """执行 `collect sse` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    async def run():
        """异步执行 `运行` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        out = []
        async for raw in module._stream_chat_completion_sse(_aiter(events), **kwargs):
            assert raw.startswith("data:")
            payload = raw[len("data:") :].strip()
            if payload == "[DONE]":
                out.append("[DONE]")
            else:
                out.append(json.loads(payload))
        return out

    return asyncio.run(run())


def _content_pieces(chunks):
    """执行 `content pieces` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return [c["choices"][0]["delta"].get("content") for c in chunks if c != "[DONE]"]


_BASE_KWARGS = dict(completion_id="chatcmpl-x", requested_model="model", prompt="hi")


# --------------------------------------------------------------------------- #
# 真实
# --------------------------------------------------------------------------- #
def test_body_is_streamed_exactly_once(monkeypatch):
    """验证 `测试 主体 是 streamed 完整地 once` 场景的行为与断言结果保持一致。"""
    module = _load_openai_api(monkeypatch)
    events = [
        {"answer": "Hello "},
        {"answer": "world"},
        {"final": True, "answer": "Hello world", "reference": {}},
    ]
    chunks = _collect_sse(module, events, need_reference=False, **_BASE_KWARGS)

    streamed = "".join(p for p in _content_pieces(chunks) if isinstance(p, str))
    assert streamed == "Hello world"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。


def test_final_answer_not_reemitted_as_content_chunk(monkeypatch):
    """验证 `测试 final answer 不 reemitted 作为 content 分块` 场景的行为与断言结果保持一致。"""
    module = _load_openai_api(monkeypatch)
    events = [
        {"answer": "Hello "},
        {"answer": "world"},
        {"final": True, "answer": "Hello world", "reference": {}},
    ]
    chunks = _collect_sse(module, events, need_reference=False, **_BASE_KWARGS)

    # 没有 单个 分块
    assert all(p != "Hello world" for p in _content_pieces(chunks) if isinstance(p, str))
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert [p for p in _content_pieces(chunks) if isinstance(p, str)] == ["Hello ", "world"]


def test_terminating_chunk_has_stop_and_null_content(monkeypatch):
    """验证 `测试 terminating 分块 has stop 并且 null content` 场景的行为与断言结果保持一致。"""
    module = _load_openai_api(monkeypatch)
    events = [{"answer": "Hi"}, {"final": True, "answer": "Hi", "reference": {}}]
    chunks = _collect_sse(module, events, need_reference=False, **_BASE_KWARGS)

    assert chunks[-1] == "[DONE]"
    final_chunk = chunks[-2]
    assert final_chunk["choices"][0]["finish_reason"] == "stop"
    assert final_chunk["choices"][0]["delta"]["content"] is None
    assert final_chunk["usage"]["completion_tokens"] == len("Hi")


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
def test_final_content_and_reference_on_trailing_chunk(monkeypatch):
    """验证 `测试 final content 并且 reference on trailing 分块` 场景的行为与断言结果保持一致。"""
    module = _load_openai_api(monkeypatch)
    events = [
        {"answer": "Hello "},
        {"answer": "world"},
        {"final": True, "answer": "Hello world", "reference": [{"id": "c1"}]},
    ]
    chunks = _collect_sse(module, events, need_reference=True, **_BASE_KWARGS)

    streamed = "".join(p for p in _content_pieces(chunks) if isinstance(p, str))
    assert streamed == "Hello world"

    final_delta = chunks[-2]["choices"][0]["delta"]
    assert final_delta["final_content"] == "Hello world"
    assert final_delta["reference"] == [{"id": "c1"}]


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
def test_reasoning_content_streamed_separately(monkeypatch):
    """验证 `测试 reasoning content streamed separately` 场景的行为与断言结果保持一致。"""
    module = _load_openai_api(monkeypatch)
    events = [
        {"start_to_think": True, "answer": ""},
        {"answer": "thinking"},
        {"end_to_think": True, "answer": ""},
        {"answer": "answer"},
        {"final": True, "answer": "answer", "reference": {}},
    ]
    chunks = _collect_sse(module, events, need_reference=False, **_BASE_KWARGS)

    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content") for c in chunks if c != "[DONE]" and isinstance(c["choices"][0]["delta"].get("reasoning_content"), str))
    content = "".join(p for p in _content_pieces(chunks) if isinstance(p, str))
    assert reasoning == "thinking"
    assert content == "answer"
