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
本模块收集 `test/unit_test/api/db/services/test_tenant_model_service_instance_fallback.py` 的单元测试，围绕 `tenant model 服务 instance 回退` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from types import SimpleNamespace

from common.constants import ActiveStatusEnum
from api.db.joint_services import tenant_model_service as module


def test_resolve_instance_for_model_falls_back_from_default_to_single_active_instance(monkeypatch):
    """验证 `测试 resolve instance 用于 model falls back 从 默认 到 单个 active instance` 场景的行为与断言结果保持一致。"""
    provider = SimpleNamespace(id="provider-1", provider_name="SILICONFLOW")
    resolved = SimpleNamespace(
        id="instance-1",
        instance_name="yy2",
        status=ActiveStatusEnum.ACTIVE.value,
    )

    monkeypatch.setattr(
        module.TenantModelInstanceService,
        "get_by_provider_id_and_instance_name",
        lambda provider_id, instance_name: None,
    )
    monkeypatch.setattr(
        module.TenantModelInstanceService,
        "get_all_by_provider_id",
        lambda provider_id: [resolved],
    )

    got = module._resolve_instance_for_model(
        provider,
        "default",
        "Qwen/Qwen3-8B@default@SILICONFLOW",
    )

    assert got is resolved
