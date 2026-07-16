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
本模块收集 `test/unit_test/api/db/services/test_get_queue_length.py` 的单元测试，围绕 `get queue length` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import logging
import sys
import types
import warnings

import pytest

# 导入 并且 一个 该 是
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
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
    except (ImportError, OSError) as exc:
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        logging.debug("cv2 unavailable; installing test stub: %s", exc)

    stub = types.ModuleType("cv2")

    def _missing(*_args, **_kwargs):
        """执行 `missing` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise RuntimeError("cv2 runtime call is unavailable in this test environment")

    def _module_getattr(name):
        """执行 `模块 getattr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if name.isupper():
            return 0
        return _missing

    stub.__getattr__ = _module_getattr
    sys.modules["cv2"] = stub


_install_cv2_stub_if_unavailable()

from api.db.services import document_service as ds  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_pending_cache(monkeypatch):
    """执行 `重置 pending cache` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    monkeypatch.setattr(ds, "_PENDING_TASK_COUNT_CACHE", {})
    monkeypatch.setattr(ds, "_PENDING_TASK_COUNT_TTL_SECONDS", 0.0)
    yield


def _patch_lag(monkeypatch, lag):
    """封装 `补丁 lag` 相关补丁过程，方便测试时按需启用。"""
    group_info = None if lag is None else {"lag": lag}
    monkeypatch.setattr(ds.REDIS_CONN, "queue_info", lambda *_a, **_k: group_info)


def _patch_pending(monkeypatch, pending):
    """封装 `补丁 pending` 相关补丁过程，方便测试时按需启用。"""
    monkeypatch.setattr(ds, "get_pending_task_count", lambda *_a, **_k: pending)


@pytest.mark.p2
class TestGetQueueLength:
    """归类 `TestGetQueueLength` 相关的测试场景，便于集中阅读断言意图。"""
    def test_lag_capped_by_genuine_pending(self, monkeypatch):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 lag capped by genuine pending` 场景的行为与断言结果保持一致。"""
        _patch_lag(monkeypatch, 34)
        _patch_pending(monkeypatch, 5)
        assert ds.get_queue_length(0) == 5

    def test_self_heals_to_zero_after_stop(self, monkeypatch):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 会 仍然 在 Redis
        """验证 `测试 self heals 到 zero 之后 stop` 场景的行为与断言结果保持一致。"""
        _patch_lag(monkeypatch, 34)
        _patch_pending(monkeypatch, 0)
        assert ds.get_queue_length(0) == 0

    def test_reports_lag_when_smaller_than_pending(self, monkeypatch):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 reports lag when smaller than pending` 场景的行为与断言结果保持一致。"""
        _patch_lag(monkeypatch, 2)
        _patch_pending(monkeypatch, 9)
        assert ds.get_queue_length(0) == 2

    def test_falls_back_to_lag_when_db_unavailable(self, monkeypatch):
        # 如果 保持
        """验证 `测试 falls back 到 lag when db unavailable` 场景的行为与断言结果保持一致。"""
        _patch_lag(monkeypatch, 7)
        _patch_pending(monkeypatch, None)
        assert ds.get_queue_length(0) == 7

    def test_missing_group_info_is_zero(self, monkeypatch):
        """验证 `测试 missing group info 是 zero` 场景的行为与断言结果保持一致。"""
        _patch_lag(monkeypatch, None)
        _patch_pending(monkeypatch, 5)
        assert ds.get_queue_length(0) == 0

    def test_null_lag_value_is_treated_as_zero(self, monkeypatch):
        """验证 `测试 null lag 值 是 treated 作为 zero` 场景的行为与断言结果保持一致。"""
        monkeypatch.setattr(ds.REDIS_CONN, "queue_info", lambda *_a, **_k: {"lag": None})
        _patch_pending(monkeypatch, 5)
        assert ds.get_queue_length(0) == 0


@pytest.mark.p2
class TestGetPendingTaskCount:
    """归类 `TestGetPendingTaskCount` 相关的测试场景，便于集中阅读断言意图。"""
    def test_returns_none_on_db_error(self, monkeypatch):
        """验证 `测试 返回 none on db 错误` 场景的行为与断言结果保持一致。"""
        def _boom(*_a, **_k):
            """执行 `boom` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            raise RuntimeError("db down")

        monkeypatch.setattr(ds.Task, "select", _boom)
        assert ds.get_pending_task_count() is None

    def test_uses_cache_within_ttl(self, monkeypatch):
        """验证 `测试 使用 cache within ttl` 场景的行为与断言结果保持一致。"""
        monkeypatch.setattr(ds, "_PENDING_TASK_COUNT_TTL_SECONDS", 60.0)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        monkeypatch.setattr(
            ds,
            "_PENDING_TASK_COUNT_CACHE",
            {None: {"value": 11, "expire_at": ds.monotonic() + 60.0}},
        )

        def _boom(*_a, **_k):
            """执行 `boom` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            raise AssertionError("DB must not be queried while cache is valid")

        monkeypatch.setattr(ds.Task, "select", _boom)
        assert ds.get_pending_task_count() == 11

    def test_cache_is_per_priority(self, monkeypatch):
        """验证 `测试 cache 是 按 priority` 场景的行为与断言结果保持一致。"""
        monkeypatch.setattr(ds, "_PENDING_TASK_COUNT_TTL_SECONDS", 60.0)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        monkeypatch.setattr(
            ds,
            "_PENDING_TASK_COUNT_CACHE",
            {1: {"value": 3, "expire_at": ds.monotonic() + 60.0}},
        )

        def _boom(*_a, **_k):
            """执行 `boom` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            raise AssertionError("DB must not be queried for a cached priority")

        monkeypatch.setattr(ds.Task, "select", _boom)
        assert ds.get_pending_task_count(1) == 3
