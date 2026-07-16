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
本模块收集 `test/unit_test/api/apps/restful_apis/test_get_agent_session.py` 的单元测试，围绕 `get agent session` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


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


def _load_agent_api(monkeypatch, get_by_id_result, delete_calls=None):
    """执行 `加载 agent API` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    delete_calls = delete_calls if delete_calls is not None else []

    def _delete_by_id(session_id):
        """执行 `delete by id` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        delete_calls.append(session_id)
        return True

    _stub(
        monkeypatch,
        "api.apps",
        AUTH_JWT="jwt",
        AUTH_API="api",
        AUTH_BETA="beta",
        QuartAuthUnauthorized=Exception,
        current_user=SimpleNamespace(id="tenant-1", is_superuser=True),
        login_required=lambda func=None, **_kwargs: (lambda f: f) if func is None else func,
    )
    _stub(monkeypatch, "api.apps.services.canvas_replica_service", CanvasReplicaService=SimpleNamespace())
    _stub(monkeypatch, "api.db", CanvasCategory=SimpleNamespace())
    _stub(monkeypatch, "api.db.db_models", Task=SimpleNamespace())
    _stub(
        monkeypatch,
        "api.db.services.api_service",
        API4ConversationService=SimpleNamespace(
            get_by_id=lambda _session_id: get_by_id_result,
            save=lambda **_kwargs: True,
            delete_by_id=_delete_by_id,
            query=lambda **_kwargs: [],
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.canvas_service",
        CanvasTemplateService=SimpleNamespace(),
        UserCanvasService=SimpleNamespace(accessible=lambda *_a, **_k: True, query=lambda **_kwargs: []),
        completion=lambda *_a, **_k: None,
        completion_openai=lambda *_a, **_k: None,
    )
    _stub(monkeypatch, "api.db.services.document_service", DocumentService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.file_service", FileService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.knowledgebase_service", KnowledgebaseService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.pipeline_operation_log_service", PipelineOperationLogService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.task_service", CANVAS_DEBUG_DOC_ID="", TaskService=SimpleNamespace(), queue_dataflow=lambda *_a, **_k: None)
    _stub(monkeypatch, "api.db.services.user_service", TenantService=SimpleNamespace(), UserService=SimpleNamespace(get_by_id=lambda *_a, **_k: (False, None)))
    _stub(monkeypatch, "api.db.services.user_canvas_version", UserCanvasVersionService=SimpleNamespace())
    _stub(
        monkeypatch,
        "api.utils.api_utils",
        add_tenant_id_to_kwargs=lambda func: func,
        check_duplicate_ids=lambda ids, _kind="item": (ids, []),
        get_data_error_result=lambda message="Sorry": {"code": 102, "message": message, "data": None},
        get_error_data_result=lambda message="Sorry": {"code": 102, "message": message, "data": None},
        get_json_result=lambda code=0, message="", data=None: {"code": code, "message": message, "data": data},
        get_result=lambda **kwargs: kwargs,
        get_request_json=lambda: {},
        server_error_response=lambda exc: {"code": 500, "message": str(exc)},
        validate_request=lambda *_a, **_k: lambda func: func,
    )
    _stub(monkeypatch, "common.settings", retriever=SimpleNamespace(), kg_retriever=SimpleNamespace())
    _stub(monkeypatch, "common.ssrf_guard", assert_host_is_safe=lambda *_a, **_k: None)

    repo_root = Path(__file__).resolve().parents[5]
    module_path = repo_root / "api" / "apps" / "restful_apis" / "agent_api.py"
    spec = importlib.util.spec_from_file_location("test_get_agent_session_agent_api", module_path)
    module = importlib.util.module_from_spec(spec)
    module.manager = _PassthroughManager()
    monkeypatch.setitem(sys.modules, "test_get_agent_session_agent_api", module)
    spec.loader.exec_module(module)
    return module, delete_calls


@pytest.mark.p1
class TestGetAgentSession:
    """归类 `TestGetAgentSession` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p1
    def test_returns_error_when_session_missing(self, monkeypatch):
        """验证 `测试 返回 错误 when session missing` 场景的行为与断言结果保持一致。"""
        module, _ = _load_agent_api(monkeypatch, get_by_id_result=(False, None))

        result = module.get_agent_session(agent_id="agent-1", session_id="does-not-exist", tenant_id="tenant-1")

        assert result == {
            "code": 102,
            "message": "Session not found!",
            "data": None,
        }

    @pytest.mark.p1
    def test_returns_session_dict_when_found(self, monkeypatch):
        """验证 `测试 返回 session dict when found` 场景的行为与断言结果保持一致。"""
        conv = SimpleNamespace(dialog_id="agent-1", to_dict=lambda: {"id": "sess-1", "messages": []})
        module, _ = _load_agent_api(monkeypatch, get_by_id_result=(True, conv))

        result = module.get_agent_session(agent_id="agent-1", session_id="sess-1", tenant_id="tenant-1")

        assert result == {
            "code": 0,
            "message": "",
            "data": {"id": "sess-1", "messages": []},
        }

    @pytest.mark.p1
    def test_get_rejects_session_for_different_agent(self, monkeypatch):
        """验证 `测试 get rejects session 用于 different agent` 场景的行为与断言结果保持一致。"""
        conv = SimpleNamespace(dialog_id="agent-victim", to_dict=lambda: {"id": "sess-1"})
        module, _ = _load_agent_api(monkeypatch, get_by_id_result=(True, conv))

        result = module.get_agent_session(agent_id="agent-attacker", session_id="sess-1", tenant_id="tenant-1")

        assert result["message"] == "Session not found!"
        assert result["data"] is None


@pytest.mark.p1
class TestDeleteAgentSession:
    """归类 `TestDeleteAgentSession` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p1
    def test_delete_rejects_session_for_different_agent(self, monkeypatch):
        """验证 `测试 delete rejects session 用于 different agent` 场景的行为与断言结果保持一致。"""
        conv = SimpleNamespace(dialog_id="agent-victim")
        module, delete_calls = _load_agent_api(monkeypatch, get_by_id_result=(True, conv))

        result = module.delete_agent_session_item(agent_id="agent-attacker", session_id="sess-1", tenant_id="tenant-1")

        assert result["message"] == "Session not found!"
        assert delete_calls == []

    @pytest.mark.p1
    def test_delete_succeeds_when_session_belongs_to_agent(self, monkeypatch):
        """验证 `测试 delete 成功 when session belongs 到 agent` 场景的行为与断言结果保持一致。"""
        conv = SimpleNamespace(dialog_id="agent-1")
        module, delete_calls = _load_agent_api(monkeypatch, get_by_id_result=(True, conv))

        result = module.delete_agent_session_item(agent_id="agent-1", session_id="sess-1", tenant_id="tenant-1")

        assert result == {"code": 0, "message": "", "data": True}
        assert delete_calls == ["sess-1"]
