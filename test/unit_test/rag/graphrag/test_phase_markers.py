#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
本模块收集 `test/unit_test/rag/graphrag/test_phase_markers.py` 的单元测试，围绕 `phase markers` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fake_redis(monkeypatch):
    """提供 `伪造 redis` 的测试替身逻辑，减少外部依赖干扰。"""
    store: dict[str, tuple[str, int]] = {}

    fake = MagicMock()
    fake.exist = lambda k: k in store
    fake.get = lambda k: store[k][0] if k in store else None

    def _set(k, v, exp=3600):
        """执行 `set` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        store[k] = (v, exp)
        return True

    def _delete(k):
        """执行 `delete` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        store.pop(k, None)
        return True

    fake.set = _set
    fake.delete = _delete

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    sys.modules.pop("rag.graphrag.phase_markers", None)
    sys.modules["rag.utils.redis_conn"] = MagicMock(REDIS_CONN=fake)
    module = importlib.import_module("rag.graphrag.phase_markers")
    return module, store, fake


@pytest.mark.p1
def test_set_and_has_phase_marker_round_trip(fake_redis):
    """验证 `测试 set 并且 has phase marker round trip` 场景的行为与断言结果保持一致。"""
    module, store, _ = fake_redis
    assert module.has_phase_marker("kb-1", module.PHASE_RESOLUTION) is False
    assert module.set_phase_marker("kb-1", module.PHASE_RESOLUTION) is True
    assert module.has_phase_marker("kb-1", module.PHASE_RESOLUTION) is True
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert "graphrag:phase:kb-1:resolution_done" in store
    assert module.has_phase_marker("kb-2", module.PHASE_RESOLUTION) is False
    assert module.has_phase_marker("kb-1", module.PHASE_COMMUNITY) is False


@pytest.mark.p1
def test_clear_phase_markers_drops_all_named(fake_redis):
    """验证 `测试 clear phase markers drops 全部 named` 场景的行为与断言结果保持一致。"""
    module, store, _ = fake_redis
    module.set_phase_marker("kb-1", module.PHASE_RESOLUTION)
    module.set_phase_marker("kb-1", module.PHASE_COMMUNITY)
    module.set_phase_marker("kb-2", module.PHASE_RESOLUTION)

    module.clear_phase_markers("kb-1")

    assert module.has_phase_marker("kb-1", module.PHASE_RESOLUTION) is False
    assert module.has_phase_marker("kb-1", module.PHASE_COMMUNITY) is False
    # 其他 KBs
    assert module.has_phase_marker("kb-2", module.PHASE_RESOLUTION) is True


@pytest.mark.p1
def test_phase_marker_helpers_are_silent_on_invalid_input(fake_redis):
    """验证 `测试 phase marker 辅助函数 会 silent on invalid 输入` 场景的行为与断言结果保持一致。"""
    module, _store, _ = fake_redis
    assert module.has_phase_marker("", module.PHASE_RESOLUTION) is False
    assert module.set_phase_marker("", module.PHASE_RESOLUTION) is False
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    module.clear_phase_markers("")


@pytest.mark.p2
def test_redis_failure_does_not_break_pipeline(fake_redis):
    """验证 `测试 redis failure 会 不 break pipeline` 场景的行为与断言结果保持一致。"""
    module, _store, fake = fake_redis

    def _boom(*_args, **_kwargs):
        """执行 `boom` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise RuntimeError("redis down")

    fake.exist = _boom
    fake.set = _boom
    fake.delete = _boom

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 到 运行 一个
    assert module.has_phase_marker("kb-1", module.PHASE_RESOLUTION) is False
    assert module.set_phase_marker("kb-1", module.PHASE_RESOLUTION) is False
    module.clear_phase_markers("kb-1")  # 必须 不
