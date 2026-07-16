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
本模块收集 `test/unit_test/api/db/services/test_dialog_service_final_answer.py` 的单元测试，围绕 `dialog 服务 final answer` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
import sys
import types
import warnings
from copy import deepcopy
from types import SimpleNamespace

import pytest

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)


def _install_cv2_stub_if_unavailable():
    """执行 `install cv2 桩对象 如果 unavailable` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    try:
        import cv2  # noqa: F401

        return
    except Exception:
        pass
    stub = types.ModuleType("cv2")
    stub.INTER_LINEAR = 1
    stub.INTER_CUBIC = 2
    stub.BORDER_CONSTANT = 0
    stub.BORDER_REPLICATE = 1
    stub.COLOR_BGR2RGB = 0
    stub.COLOR_BGR2GRAY = 1
    stub.COLOR_GRAY2BGR = 2
    stub.IMREAD_IGNORE_ORIENTATION = 128
    stub.IMREAD_COLOR = 1
    stub.RETR_LIST = 1
    stub.CHAIN_APPROX_SIMPLE = 2

    def _module_getattr(name):
        """执行 `模块 getattr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if name.isupper():
            return 0
        raise RuntimeError(f"cv2.{name} is unavailable in this test environment")

    stub.__getattr__ = _module_getattr
    sys.modules["cv2"] = stub


_install_cv2_stub_if_unavailable()

from api.db.services import dialog_service  # noqa: E402


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------

_KBINFOS = {
    "chunks": [
        {
            "doc_id": "doc-1",
            "content_ltks": "ragflow is a rag engine",
            "content_with_weight": "RAGFlow is a RAG engine.",
            "vector": [0.1, 0.2, 0.3],
            "docnm_kwd": "intro.pdf",
        },
    ],
    "doc_aggs": [{"doc_id": "doc-1", "doc_name": "intro.pdf", "count": 1}],
    "total": 1,
}

_KB = SimpleNamespace(
    id="kb-1",
    embd_id="text-embedding-ada-002@OpenAI",
    tenant_embd_id="text-embedding-ada-002@OpenAI",
    tenant_id="tenant-1",
    chunk_num=1,
    name="Test KB",
    parser_id="general",
)

_LLM_CONFIG = {
    "llm_name": "gpt-4o",
    "llm_factory": "OpenAI",
    "model_type": "chat",
    "max_tokens": 8192,
}


class _StreamingChatModel:
    """定义 `StreamingChatModel` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, answer: str):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.answer = answer
        self.max_length = 8192

    async def async_chat_streamly_delta(self, system_prompt, messages, gen_conf, **_kwargs):
        """异步执行 `异步 聊天 streamly delta` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        yield self.answer

    async def async_chat(self, system_prompt, messages, gen_conf, **_kwargs):
        """异步执行 `异步 聊天` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self.answer


class _StubRetriever:
    """定义 `StubRetriever` 相关的测试辅助类型，服务当前单元测试。"""
    async def retrieval(self, *_args, **_kwargs):
        """异步执行 `retrieval` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return deepcopy(_KBINFOS)

    def retrieval_by_children(self, chunks, tenant_ids):
        """执行 `retrieval by children` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return chunks

    def insert_citations(self, answer, content_ltks, vectors, embd_mdl, **_kwargs):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """执行 `insert citations` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return answer, set()


class _FakePropagateAttributesContext:
    """提供 `FakePropagateAttributesContext` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __enter__(self):
        """实现 `__enter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    def __exit__(self, *args):
        """实现 `__exit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        pass


def _fake_propagate_attributes(**kwargs):
    """提供 `伪造 propagate attributes` 的测试替身逻辑，减少外部依赖干扰。"""
    _propagate_attributes_calls.append(kwargs)
    return _FakePropagateAttributesContext()


class _FakeLangfuseObservation:
    """提供 `FakeLangfuseObservation` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.updates = []
        self.ended = False

    def update(self, **kwargs):
        """执行 `update` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.updates.append(kwargs)

    def end(self):
        """执行 `end` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.ended = True


_propagate_attributes_calls = []


class _FakeLangfuseClient:
    """提供 `FakeLangfuseClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    instances = []
    fail_start_observation = False

    def __init__(self, **kwargs):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.init_kwargs = kwargs
        self.observation_kwargs = None
        self.observation = _FakeLangfuseObservation()
        self.instances.append(self)

    def auth_check(self):
        """执行 `auth 检查` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return True

    def create_trace_id(self):
        """构造 `创建 trace id` 所需的测试数据或替身对象，便于复用场景搭建。"""
        return "trace-id"

    def start_observation(self, **kwargs):
        """执行 `start observation` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if self.fail_start_observation:
            raise RuntimeError("langfuse unavailable")
        self.observation_kwargs = kwargs
        return self.observation


def _collect(async_gen):
    """执行 `collect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    async def _run():
        """异步执行 `运行` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return [ev async for ev in async_gen]

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.mark.p2
def test_async_ask_final_event_carries_decorated_answer(monkeypatch):
    """验证 `测试 异步 ask final 事件 carries decorated answer` 场景的行为与断言结果保持一致。"""
    llm_answer = "RAGFlow is a RAG engine built for document understanding."
    chat_mdl = _StreamingChatModel(llm_answer)
    retriever = _StubRetriever()

    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _name: _LLM_CONFIG,
    )
    monkeypatch.setattr(dialog_service, "LLMBundle", lambda _tid, _cfg: chat_mdl)
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service.settings, "kg_retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service.DocMetadataService, "get_flatted_meta_by_kbs", lambda _ids: {})
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    events = _collect(
        dialog_service.async_ask(
            question="What is RAGFlow?",
            kb_ids=["kb-1"],
            tenant_id="tenant-1",
        )
    )

    assert events, "async_ask must yield at least one event"

    final_events = [e for e in events if e.get("final") is True]
    assert len(final_events) == 1, f"Expected exactly one final event, got {len(final_events)}: {final_events}"
    final = final_events[0]

    assert "answer" in final
    assert "reference" in final


@pytest.mark.p2
def test_async_ask_delta_events_carry_incremental_text_only(monkeypatch):
    """验证 `测试 异步 ask delta events carry incremental 文本 仅` 场景的行为与断言结果保持一致。"""
    chat_mdl = _StreamingChatModel("Incremental text for delta test.")
    retriever = _StubRetriever()

    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _name: _LLM_CONFIG,
    )
    monkeypatch.setattr(dialog_service, "LLMBundle", lambda _tid, _cfg: chat_mdl)
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service.settings, "kg_retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service.DocMetadataService, "get_flatted_meta_by_kbs", lambda _ids: {})
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    events = _collect(
        dialog_service.async_ask(
            question="Describe RAGFlow briefly.",
            kb_ids=["kb-1"],
            tenant_id="tenant-1",
        )
    )

    delta_events = [e for e in events if not e.get("final")]
    final_events = [e for e in events if e.get("final") is True]

    assert len(final_events) == 1, f"Expected exactly one final event, got {len(final_events)}"
    for ev in delta_events:
        assert ev["reference"] == {}, f"Delta event must have empty reference, got: {ev['reference']}"

    assert "chunks" in final_events[0]["reference"], "Final event reference must contain chunk data from decorate_answer()"


@pytest.mark.p2
def test_async_ask_empty_kb_ids_yields_error_final_event(monkeypatch):
    """验证 `测试 异步 ask empty kb ids yields 错误 final 事件` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [])

    events = _collect(
        dialog_service.async_ask(
            question="What is RAGFlow?",
            kb_ids=[],
            tenant_id="tenant-1",
        )
    )

    assert len(events) == 1
    final = events[0]
    assert final.get("final") is True
    assert "No KB selected" in final["answer"]
    assert final["reference"] == {}


@pytest.mark.p2
def test_async_ask_stale_kb_ids_yields_error_final_event(monkeypatch):
    """验证 `测试 异步 ask stale kb ids yields 错误 final 事件` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(
        dialog_service.KnowledgebaseService,
        "get_by_ids",
        lambda ids: [] if ids == ["deleted-kb"] else [_KB],
    )

    events = _collect(
        dialog_service.async_ask(
            question="What is RAGFlow?",
            kb_ids=["deleted-kb"],
            tenant_id="tenant-1",
        )
    )

    assert len(events) == 1
    assert events[0].get("final") is True
    assert "not valid" in events[0]["answer"]
    assert events[0]["reference"] == {}


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def _make_dialog(chat_mdl_stub):
    """构造 `make dialog` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return SimpleNamespace(
        id="dialog-1",
        kb_ids=["kb-1"],
        tenant_id="tenant-1",
        tenant_llm_id=None,
        llm_id="gpt-4o",
        llm_setting={"temperature": 0.1},
        prompt_type="simple",
        prompt_config={
            "system": "You are helpful. {knowledge}",
            "parameters": [{"key": "knowledge", "optional": False}],
            "quote": True,
            "empty_response": "",
            "reasoning": False,
            "refine_multiturn": False,
            "cross_languages": False,
            "keyword": False,
            "toc_enhance": False,
            "tavily_api_key": "",
            "use_kg": False,
            "tts": False,
        },
        meta_data_filter={},
        similarity_threshold=0.2,
        vector_similarity_weight=0.3,
        top_n=6,
        top_k=1024,
        rerank_id="",
        tenant_rerank_id=None,
    )


@pytest.mark.p2
def test_async_chat_final_event_carries_decorated_answer(monkeypatch):
    """验证 `测试 异步 聊天 final 事件 carries decorated answer` 场景的行为与断言结果保持一致。"""
    llm_answer = "RAGFlow handles document parsing with deep understanding."
    chat_mdl = _StreamingChatModel(llm_answer)
    retriever = _StubRetriever()

    # 桩对象 超出 重量级 服务 调用次数
    monkeypatch.setattr(dialog_service, "resolve_model_type", lambda _tid, _llm_id: ["chat"])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _llm_id: _LLM_CONFIG,
    )
    monkeypatch.setattr(
        dialog_service.TenantLangfuseService,
        "filter_by_tenant",
        lambda tenant_id: None,
    )
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    monkeypatch.setattr(
        dialog_service,
        "get_models",
        lambda _dialog, **_kwargs: ([_KB], chat_mdl, None, chat_mdl, None),
    )
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_field_map", lambda _kb_ids: {})
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    dialog = _make_dialog(chat_mdl)
    messages = [{"role": "user", "content": "What is RAGFlow?"}]

    events = _collect(dialog_service.async_chat(dialog, messages, stream=True, quote=True))

    final_events = [e for e in events if e.get("final") is True]
    assert len(final_events) == 1, f"Expected exactly one final event, got {len(final_events)}: {final_events}"
    final = final_events[0]

    assert "answer" in final
    assert "reference" in final


@pytest.mark.p2
def test_async_chat_langfuse_uses_start_observation(monkeypatch):
    """验证 `测试 异步 聊天 langfuse 使用 start observation` 场景的行为与断言结果保持一致。"""
    _FakeLangfuseClient.instances = []
    monkeypatch.setattr(_FakeLangfuseClient, "fail_start_observation", False)
    llm_answer = "RAGFlow traces chat answers through Langfuse."
    chat_mdl = _StreamingChatModel(llm_answer)
    retriever = _StubRetriever()

    monkeypatch.setattr(dialog_service, "resolve_model_type", lambda _tid, _llm_id: ["chat"])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _llm_id: _LLM_CONFIG,
    )
    monkeypatch.setattr(
        dialog_service.TenantLangfuseService,
        "filter_by_tenant",
        lambda tenant_id: SimpleNamespace(
            public_key="public",
            secret_key="secret",
            host="http://langfuse.local",
        ),
    )
    monkeypatch.setattr(dialog_service, "Langfuse", _FakeLangfuseClient)
    _propagate_attributes_calls.clear()
    monkeypatch.setattr(dialog_service, "propagate_attributes", _fake_propagate_attributes)
    monkeypatch.setattr(
        dialog_service,
        "get_models",
        lambda _dialog, **_kwargs: ([_KB], chat_mdl, None, chat_mdl, None),
    )
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_field_map", lambda _kb_ids: {})
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    dialog = _make_dialog(chat_mdl)
    messages = [{"role": "user", "content": "What is RAGFlow?"}]

    events = _collect(dialog_service.async_chat(dialog, messages, stream=True, quote=True))

    assert any(e.get("final") is True for e in events)
    assert len(_FakeLangfuseClient.instances) == 1
    langfuse = _FakeLangfuseClient.instances[0]
    assert langfuse.observation_kwargs["as_type"] == "generation"
    assert langfuse.observation_kwargs["trace_context"] == {"trace_id": "trace-id"}
    assert langfuse.observation_kwargs["name"] == "chat"
    assert langfuse.observation_kwargs["model"] == _LLM_CONFIG["llm_name"]
    input_payload = langfuse.observation_kwargs["input"]
    assert set(input_payload.keys()) == {"prompt", "prompt4citation", "messages"}
    assert input_payload["prompt"] == "You are helpful. \n------\nRAGFlow is a RAG engine."
    assert input_payload["prompt4citation"] == dialog_service.citation_prompt()
    assert input_payload["messages"][0]["role"] == "system"
    assert input_payload["messages"][0]["content"] == input_payload["prompt"]
    assert input_payload["messages"][1] == {"role": "user", "content": "What is RAGFlow?"}
    assert langfuse.observation.ended is True


@pytest.mark.p2
def test_async_chat_langfuse_observation_includes_session_id(monkeypatch):
    """验证 `测试 异步 聊天 langfuse observation includes session id` 场景的行为与断言结果保持一致。"""
    _FakeLangfuseClient.instances = []
    _propagate_attributes_calls.clear()
    monkeypatch.setattr(_FakeLangfuseClient, "fail_start_observation", False)
    chat_mdl = _StreamingChatModel("Session traces should be grouped.")
    retriever = _StubRetriever()

    monkeypatch.setattr(dialog_service, "resolve_model_type", lambda _tid, _llm_id: ["chat"])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _llm_id: _LLM_CONFIG,
    )
    monkeypatch.setattr(
        dialog_service.TenantLangfuseService,
        "filter_by_tenant",
        lambda tenant_id: SimpleNamespace(
            public_key="public",
            secret_key="secret",
            host="http://langfuse.local",
        ),
    )
    monkeypatch.setattr(dialog_service, "Langfuse", _FakeLangfuseClient)
    monkeypatch.setattr(dialog_service, "propagate_attributes", _fake_propagate_attributes)
    monkeypatch.setattr(
        dialog_service,
        "get_models",
        lambda _dialog, **_kwargs: ([_KB], chat_mdl, None, chat_mdl, None),
    )
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_field_map", lambda _kb_ids: {})
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    dialog = _make_dialog(chat_mdl)
    messages = [{"role": "user", "content": "What is RAGFlow?"}]

    events = _collect(dialog_service.async_chat(dialog, messages, stream=True, quote=True, session_id="session-1"))

    assert any(e.get("final") is True for e in events)
    langfuse = _FakeLangfuseClient.instances[0]
    assert langfuse.observation_kwargs["trace_context"] == {"trace_id": "trace-id"}
    assert _propagate_attributes_calls[0]["session_id"] == "session-1"


@pytest.mark.p2
def test_get_models_passes_langfuse_trace_context_to_llm_bundles(monkeypatch):
    """验证 `测试 get models passes langfuse trace 上下文 到 llm bundles` 场景的行为与断言结果保持一致。"""
    captured = []

    class _FakeBundle:
        """提供 `FakeBundle` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
        def __init__(self, tenant_id, model_config, **kwargs):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            self.tenant_id = tenant_id
            self.model_config = model_config
            self.trace_context = kwargs.get("trace_context")
            self.langfuse_session_id = kwargs.get("langfuse_session_id")
            captured.append((tenant_id, model_config["model_type"], kwargs))

    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tenant_id, model_type, _model_id: {**_LLM_CONFIG, "model_type": model_type},
    )
    monkeypatch.setattr(
        dialog_service,
        "get_tenant_default_model_by_type",
        lambda _tenant_id, model_type: {**_LLM_CONFIG, "model_type": model_type},
    )
    monkeypatch.setattr(dialog_service, "LLMBundle", _FakeBundle)

    dialog = _make_dialog(None)
    dialog.rerank_id = "rerank-1"
    dialog.prompt_config["tts"] = True
    trace_context = {"trace_id": "trace-id"}

    dialog_service.get_models(dialog, trace_context=trace_context, langfuse_session_id="session-1")

    assert len(captured) == 4
    assert {model_type for _, model_type, _ in captured} == {
        dialog_service.LLMType.EMBEDDING,
        dialog_service.LLMType.CHAT,
        dialog_service.LLMType.RERANK,
        dialog_service.LLMType.TTS,
    }
    for _, _, kwargs in captured:
        assert kwargs["trace_context"] is trace_context
        assert kwargs["langfuse_session_id"] == "session-1"


@pytest.mark.p2
def test_async_chat_continues_when_langfuse_observation_start_fails(monkeypatch):
    """验证 `测试 异步 聊天 continues when langfuse observation start fails` 场景的行为与断言结果保持一致。"""
    _FakeLangfuseClient.instances = []
    monkeypatch.setattr(_FakeLangfuseClient, "fail_start_observation", True)
    llm_answer = "RAGFlow still answers when tracing is unavailable."
    chat_mdl = _StreamingChatModel(llm_answer)
    retriever = _StubRetriever()

    monkeypatch.setattr(dialog_service, "resolve_model_type", lambda _tid, _llm_id: ["chat"])
    monkeypatch.setattr(
        dialog_service,
        "resolve_model_config",
        lambda _tid, _type, _llm_id: _LLM_CONFIG,
    )
    monkeypatch.setattr(
        dialog_service.TenantLangfuseService,
        "filter_by_tenant",
        lambda tenant_id: SimpleNamespace(
            public_key="public",
            secret_key="secret",
            host="http://langfuse.local",
        ),
    )
    monkeypatch.setattr(dialog_service, "Langfuse", _FakeLangfuseClient)
    _propagate_attributes_calls.clear()
    monkeypatch.setattr(dialog_service, "propagate_attributes", _fake_propagate_attributes)
    monkeypatch.setattr(
        dialog_service,
        "get_models",
        lambda _dialog, **_kwargs: ([_KB], chat_mdl, None, chat_mdl, None),
    )
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_field_map", lambda _kb_ids: {})
    monkeypatch.setattr(dialog_service.KnowledgebaseService, "get_by_ids", lambda _ids: [_KB])
    monkeypatch.setattr(dialog_service.settings, "retriever", retriever, raising=False)
    monkeypatch.setattr(dialog_service, "label_question", lambda _q, _kbs: "")
    monkeypatch.setattr(
        dialog_service,
        "kb_prompt",
        lambda _kbinfos, _max_tokens, **_kw: ["RAGFlow is a RAG engine."],
    )

    dialog = _make_dialog(chat_mdl)
    messages = [{"role": "user", "content": "What is RAGFlow?"}]

    events = _collect(dialog_service.async_chat(dialog, messages, stream=True, quote=True))

    final_events = [e for e in events if e.get("final") is True]
    assert len(final_events) == 1
    assert "answer" in final_events[0]
    assert len(_FakeLangfuseClient.instances) == 1
    assert _FakeLangfuseClient.instances[0].observation_kwargs is None
    assert _FakeLangfuseClient.instances[0].observation.ended is False
