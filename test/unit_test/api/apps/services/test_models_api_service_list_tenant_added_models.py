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
本模块收集 `test/unit_test/api/apps/services/test_models_api_service_list_tenant_added_models.py` 的单元测试，围绕 `models API 服务 列表 tenant added models` 相关行为组织断言。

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
from enum import IntEnum
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.p2


class _StubModelTypeBinary(IntEnum):
    """定义 `StubModelTypeBinary` 相关的测试辅助类型，服务当前单元测试。"""

    CHAT = 1
    EMBEDDING = 2
    ASR = 4
    VISION = 8
    RERANK = 16
    TTS = 32
    OCR = 64


_MODEL_TYPE_TO_BIN = {mt.name.lower(): mt.value for mt in _StubModelTypeBinary}


def _stub(monkeypatch, name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    if "." in name:
        parent_name, _, child_name = name.rpartition(".")
        parent_mod = sys.modules.get(parent_name)
        if parent_mod is not None:
            monkeypatch.setattr(parent_mod, child_name, mod, raising=False)
    return mod


def _load_module(monkeypatch, *, tenant_model_records, factory_llm_infos=None):
    """执行 `加载 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    tenant = SimpleNamespace(id="tenant-1", name="tenant-1")
    provider = SimpleNamespace(
        id="provider-1",
        provider_name="LM-Studio",
        tenant_id="tenant-1",
    )
    instance = SimpleNamespace(
        id="instance-1",
        provider_id="provider-1",
        instance_name="default",
    )

    _stub(
        monkeypatch,
        "api.db.services.user_service",
        TenantService=SimpleNamespace(get_by_id=lambda tenant_id: (True, tenant)),
    )
    _stub(
        monkeypatch,
        "api.db.services.tenant_model_provider_service",
        TenantModelProviderService=SimpleNamespace(
            get_by_tenant_id=lambda tenant_id: [provider],
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 桩对象
            get_by_tenant_id_and_provider_name=lambda tenant_id, provider_name: SimpleNamespace(id="provider-1", provider_name=provider_name),
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.tenant_model_instance_service",
        TenantModelInstanceService=SimpleNamespace(
            get_by_provider_ids=lambda provider_ids: [instance],
            get_by_provider_id_and_instance_name=lambda provider_id, instance_name: SimpleNamespace(id="instance-1", provider_id=provider_id, instance_name=instance_name),
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.tenant_model_service",
        TenantModelService=SimpleNamespace(
            get_models_by_provider_ids_and_instance_ids=lambda p_ids, i_ids: list(tenant_model_records),
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            # 作为 裸
            get_by_provider_id_and_instance_id_and_model_type_and_model_name=lambda *args: SimpleNamespace(status=1),
            get_by_provider_id_and_instance_id_and_model_name=lambda *args: SimpleNamespace(status=1),
        ),
    )

    # 服务 是 API 服务
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    _stub(
        monkeypatch,
        "api.db.joint_services.tenant_model_service",
        ensure_mineru_from_env=lambda *a, **kw: None,
        ensure_paddleocr_from_env=lambda *a, **kw: None,
        ensure_opendataloader_from_env=lambda *a, **kw: None,
        resolve_model_id=MagicMock(),
    )
    _stub(
        monkeypatch,
        "api.db.joint_services",
        tenant_model_service=sys.modules["api.db.joint_services.tenant_model_service"],
    )

    _stub(
        monkeypatch,
        "common.constants",
        ActiveStatusEnum=SimpleNamespace(ACTIVE=SimpleNamespace(value=1), INACTIVE=SimpleNamespace(value=0), UNSUPPORTED=SimpleNamespace(value=2)),
        LLMType=SimpleNamespace(EMBEDDING="embedding"),
        ModelTypeBinary=_StubModelTypeBinary,
    )
    _stub(
        monkeypatch,
        "common.settings",
        FACTORY_LLM_INFOS=factory_llm_infos if factory_llm_infos is not None else [],
    )

    module_path = Path(__file__).resolve().parents[5] / "api" / "apps" / "services" / "models_api_service.py"
    spec = importlib.util.spec_from_file_location(
        "test_models_api_service_list_tenant_added_models",
        module_path,
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "test_models_api_service_list_tenant_added_models", module)
    spec.loader.exec_module(module)
    stubs = {
        "user_service": sys.modules["api.db.services.user_service"],
        "tenant_model_provider_service": sys.modules["api.db.services.tenant_model_provider_service"],
        "tenant_model_instance_service": sys.modules["api.db.services.tenant_model_instance_service"],
        "tenant_model_service": sys.modules["api.db.services.tenant_model_service"],
    }
    return module, stubs


def _make_model_record(model_name, model_type="embedding", status=1):
    """构造 `make model record` 所需的测试数据或替身对象，便于复用场景搭建。"""
    model_type_bin = _MODEL_TYPE_TO_BIN.get(model_type, model_type) if isinstance(model_type, str) else model_type
    return SimpleNamespace(
        id=f"{model_name}-id",
        provider_id="provider-1",
        instance_id="instance-1",
        model_name=model_name,
        model_type=model_type_bin,
        status=status,
    )


@pytest.mark.p2
def test_list_tenant_added_models_handles_at_symbol_in_model_name(monkeypatch):
    """验证 `测试 列表 tenant added models handles at symbol 在 model name` 场景的行为与断言结果保持一致。"""
    record = _make_model_record("text-embedding-nomic-embed-text-v1.5@q8_0")
    module, _ = _load_module(monkeypatch, tenant_model_records=[record])

    success, result = module.list_tenant_added_models("tenant-1", "embedding")

    assert success is True
    assert isinstance(result, list)
    assert len(result) == 1
    added = result[0]
    assert added["name"] == "text-embedding-nomic-embed-text-v1.5@q8_0"
    assert added["provider_id"] == "provider-1"
    assert added["instance_id"] == "instance-1"
    assert added["provider_name"] == "LM-Studio"
    assert added["instance_name"] == "default"


@pytest.mark.p2
def test_list_tenant_added_models_handles_multiple_at_symbols_in_model_name(monkeypatch):
    """验证 `测试 列表 tenant added models handles multiple at symbols 在 model name` 场景的行为与断言结果保持一致。"""
    record = _make_model_record("foo@bar@baz@q4_k_m")
    module, _ = _load_module(monkeypatch, tenant_model_records=[record])

    success, result = module.list_tenant_added_models("tenant-1", "embedding")

    assert success is True
    assert len(result) == 1
    assert result[0]["name"] == "foo@bar@baz@q4_k_m"
    assert result[0]["provider_id"] == "provider-1"
    assert result[0]["instance_id"] == "instance-1"


@pytest.mark.p2
def test_list_tenant_added_models_preserves_full_model_name_with_at(monkeypatch):
    """验证 `测试 列表 tenant added models preserves full model name with at` 场景的行为与断言结果保持一致。"""
    record = _make_model_record("a/b@q8_0")
    module, _ = _load_module(monkeypatch, tenant_model_records=[record])

    success, result = module.list_tenant_added_models("tenant-1", "embedding")

    assert success is True
    assert len(result) == 1
    assert result[0]["name"] == "a/b@q8_0"
    assert result[0]["provider_id"] == "provider-1"
    assert result[0]["instance_id"] == "instance-1"


@pytest.mark.p2
def test_list_tenant_added_models_still_works_for_plain_model_names(monkeypatch):
    """验证 `测试 列表 tenant added models 仍然 works 用于 plain model names` 场景的行为与断言结果保持一致。"""
    record = _make_model_record("gemma-4-12b-it-qat", model_type="chat")
    module, _ = _load_module(monkeypatch, tenant_model_records=[record])

    success, result = module.list_tenant_added_models("tenant-1", "chat")

    assert success is True
    assert len(result) == 1
    assert result[0]["name"] == "gemma-4-12b-it-qat"


# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 在 当前 流程 构造得到的
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 用于 代码 路径 该
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 它 该


@pytest.mark.p2
def test_get_model_info_two_part_embedded_at(monkeypatch):
    """验证 `测试 get model info 两个 part embedded at` 场景的行为与断言结果保持一致。"""
    module, _ = _load_module(
        monkeypatch,
        tenant_model_records=[],
    )

    result = module._get_model_info(
        "tenant-1",
        "text-embedding-nomic-embed-text-v1.5@q8_0",
        "embedding",
    )
    assert result is not None
    assert result["model_provider"] == "q8_0"
    assert result["model_name"] == "text-embedding-nomic-embed-text-v1.5"
    assert result["model_instance"] == "default"
