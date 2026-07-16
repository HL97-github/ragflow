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
本模块收集 `test/unit_test/api/apps/restful_apis/test_attachment_download_missing_blob.py` 的单元测试，围绕 `attachment download missing blob` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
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


class _LenientModule(ModuleType):
    """定义 `LenientModule` 相关的测试辅助类型，服务当前单元测试。"""

    def __getattr__(self, _name):
        """执行 `getattr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return lambda *_a, **_k: None


class _Headers(dict):
    """定义 `Headers` 相关的测试辅助类型，服务当前单元测试。"""
    def set(self, key, value):
        """执行 `set` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self[key] = value


def _stub(monkeypatch, name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = _LenientModule(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _load_agent_api(monkeypatch, *, storage_get):
    """执行 `加载 agent API` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    async def _make_response(payload):
        """构造 `make 响应` 所需的测试数据或替身对象，便于复用场景搭建。"""
        if payload is None:
            raise TypeError("response value cannot be None")
        return SimpleNamespace(payload=payload, headers=_Headers())

    _stub(
        monkeypatch,
        "api.apps",
        AUTH_JWT="jwt",
        AUTH_API="api",
        AUTH_BETA="beta",
        current_user=SimpleNamespace(id="tenant-1"),
        login_required=lambda func=None, **_kwargs: (lambda f: f) if func is None else func,
    )
    _stub(monkeypatch, "api.apps.services.canvas_replica_service", CanvasReplicaService=SimpleNamespace())
    _stub(monkeypatch, "api.db", CanvasCategory=SimpleNamespace())
    _stub(monkeypatch, "api.db.db_models", Task=SimpleNamespace())
    _stub(
        monkeypatch,
        "api.db.services.api_service",
        API4ConversationService=SimpleNamespace(
            get_by_id=lambda _id: (False, None),
            save=lambda **_k: True,
            delete_by_id=lambda *_a, **_k: True,
            query=lambda **_k: [],
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.canvas_service",
        CanvasTemplateService=SimpleNamespace(),
        UserCanvasService=SimpleNamespace(accessible=lambda *_a, **_k: True, query=lambda **_k: []),
        completion=lambda *_a, **_k: None,
        completion_openai=lambda *_a, **_k: None,
    )
    _stub(monkeypatch, "api.db.services.document_service", DocumentService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.file_service", FileService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.knowledgebase_service", KnowledgebaseService=SimpleNamespace())
    _stub(monkeypatch, "api.db.services.pipeline_operation_log_service", PipelineOperationLogService=SimpleNamespace())
    _stub(
        monkeypatch,
        "api.db.services.task_service",
        CANVAS_DEBUG_DOC_ID="",
        TaskService=SimpleNamespace(),
        queue_dataflow=lambda *_a, **_k: None,
    )
    _stub(
        monkeypatch,
        "api.db.services.user_service",
        TenantService=SimpleNamespace(),
        UserService=SimpleNamespace(get_by_id=lambda *_a, **_k: (False, None)),
    )
    _stub(monkeypatch, "api.db.services.user_canvas_version", UserCanvasVersionService=SimpleNamespace())

    _stub(
        monkeypatch,
        "api.utils.api_utils",
        construct_json_result=lambda **kw: {"kind": "json", **kw},
        get_data_error_result=lambda message="", code=0, data=False: {"kind": "data_error", "message": message},
        get_error_data_result=lambda *_a, **_k: {"kind": "error"},
        get_result=lambda *_a, **_k: {"kind": "result"},
        get_json_result=lambda *_a, **_k: {"kind": "json_result"},
        server_error_response=lambda e: {"kind": "server_error", "error": str(e)},
        add_tenant_id_to_kwargs=lambda func: func,
        get_request_json=lambda: {},
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        validate_request=lambda *_a, **_k: lambda func: func,
    )
    _stub(
        monkeypatch,
        "common.settings",
        retriever=SimpleNamespace(),
        kg_retriever=SimpleNamespace(),
        # 存储 IMPL 之后
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        STORAGE_IMPL=SimpleNamespace(get=storage_get),
    )
    _stub(monkeypatch, "common.ssrf_guard", assert_host_is_safe=lambda *_a, **_k: None)
    _stub(monkeypatch, "common.constants", RetCode=SimpleNamespace())
    _stub(monkeypatch, "api.utils.pagination_utils", validate_rest_api_page_size=lambda *_a, **_k: None)
    _stub(monkeypatch, "peewee")

    async def _thread_pool_exec(fn, *args, **kwargs):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """异步执行 `thread pool exec` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return fn(*args, **kwargs)

    _stub(monkeypatch, "common.misc_utils", get_uuid=lambda: "uuid", thread_pool_exec=_thread_pool_exec)
    _stub(
        monkeypatch,
        "api.utils.web_utils",
        CONTENT_TYPE_MAP={"markdown": "text/markdown"},
        apply_safe_file_response_headers=lambda *_a, **_k: None,
    )

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    quart_stub = _LenientModule("quart")
    quart_stub.request = SimpleNamespace(method="GET", args={"ext": "markdown"})
    quart_stub.make_response = _make_response
    monkeypatch.setitem(sys.modules, "quart", quart_stub)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    repo_root = Path(__file__).resolve().parents[5]
    module_path = repo_root / "api" / "apps" / "restful_apis" / "agent_api.py"
    spec = importlib.util.spec_from_file_location("test_agent_api_module", module_path)
    module = importlib.util.module_from_spec(spec)
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    module.manager = _PassthroughManager()
    monkeypatch.setitem(sys.modules, "test_agent_api_module", module)
    spec.loader.exec_module(module)

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 存储 IMPL 真实 None 并且
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 模块 在
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    module.settings = SimpleNamespace(STORAGE_IMPL=SimpleNamespace(get=storage_get))
    module.request = SimpleNamespace(method="GET", args={"ext": "markdown"})
    module.make_response = _make_response
    module.thread_pool_exec = _thread_pool_exec
    module.get_data_error_result = lambda message="", **_k: {"kind": "data_error", "message": message}
    module.server_error_response = lambda e: {"kind": "server_error", "error": str(e)}
    module.CONTENT_TYPE_MAP = {"markdown": "text/markdown"}
    module.apply_safe_file_response_headers = lambda *_a, **_k: None
    return module


@pytest.mark.p1
class TestAttachmentDownloadMissingBlob:
    """归类 `TestAttachmentDownloadMissingBlob` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_blob_returns_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """验证 `测试 empty blob 返回 不 found` 场景的行为与断言结果保持一致。"""
        module = _load_agent_api(monkeypatch, storage_get=lambda *_a, **_k: None)
        result = asyncio.run(module.download_attachment(tenant_id="t1", attachment_id="orphan"))
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert isinstance(result, dict) and result.get("kind") == "data_error", result
        assert "not found" in result["message"].lower()

    def test_empty_bytes_returns_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """验证 `测试 empty bytes 返回 不 found` 场景的行为与断言结果保持一致。"""
        module = _load_agent_api(monkeypatch, storage_get=lambda *_a, **_k: b"")
        result = asyncio.run(module.download_attachment(tenant_id="t1", attachment_id="empty"))
        assert isinstance(result, dict) and result.get("kind") == "data_error"
        assert "not found" in result["message"].lower()

    def test_nonempty_blob_proceeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """验证 `测试 nonempty blob proceeds` 场景的行为与断言结果保持一致。"""
        module = _load_agent_api(monkeypatch, storage_get=lambda *_a, **_k: b"PDFDATA")
        result = asyncio.run(module.download_attachment(tenant_id="t1", attachment_id="good"))
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert hasattr(result, "payload") and result.payload == b"PDFDATA"
