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
本模块收集 `test/unit_test/api/db/services/test_document_service_get_parsing_status.py` 的单元测试，围绕 `document 服务 get 解析 status` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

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

from api.db.services.document_service import DocumentService  # noqa: E402
from common.constants import TaskStatus  # noqa: E402

# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def _unwrapped_get_parsing_status():
    """执行 `unwrapped get 解析 status` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return DocumentService.get_parsing_status_by_kb_ids.__func__.__wrapped__


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


class _FieldStub:
    """定义 `FieldStub` 相关的测试辅助类型，服务当前单元测试。"""

    def in_(self, values):
        """执行 `在` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def alias(self, name):
        """执行 `alias` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self


class _FakeQuery:
    """提供 `FakeQuery` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, rows):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._rows = rows

    def where(self, *_args, **_kwargs):
        """执行 `where` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def group_by(self, *_args, **_kwargs):
        """执行 `group by` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def dicts(self):
        """执行 `dicts` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return list(self._rows)


def _make_fake_model(rows):
    """构造 `make 伪造 model` 所需的测试数据或替身对象，便于复用场景搭建。"""

    class _FakeModel:
        """提供 `FakeModel` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
        id = _FieldStub()
        kb_id = _FieldStub()
        run = _FieldStub()

        @classmethod
        def select(cls, *_args):
            """执行 `select` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return _FakeQuery(rows)

    return _FakeModel


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.fixture()
def call_with_rows(monkeypatch):
    """执行 `调用 with rows` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    def _call(rows, kb_ids):
        """执行 `调用` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        monkeypatch.setattr(DocumentService, "model", _make_fake_model(rows))
        fn = _unwrapped_get_parsing_status()
        return fn(DocumentService, kb_ids)

    return _call


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------

_ALL_STATUS_FIELDS = frozenset(["unstart_count", "running_count", "cancel_count", "done_count", "fail_count"])


@pytest.mark.p2
class TestGetParsingStatusByKbIds:
    # ------------------------------------------------------------------
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # ------------------------------------------------------------------

    """归类 `TestGetParsingStatusByKbIds` 相关的测试场景，便于集中阅读断言意图。"""
    def test_empty_kb_ids_returns_empty_dict(self, call_with_rows):
        """验证 `测试 empty kb ids 返回 empty dict` 场景的行为与断言结果保持一致。"""
        result = call_with_rows([], [])
        assert result == {}

    # ------------------------------------------------------------------
    # 一个 在 输入 没有 文档
    # ------------------------------------------------------------------

    def test_single_kb_id_no_documents(self, call_with_rows):
        """验证 `测试 单个 kb id 没有 文档` 场景的行为与断言结果保持一致。"""
        result = call_with_rows(rows=[], kb_ids=["kb-1"])

        assert set(result.keys()) == {"kb-1"}
        assert set(result["kb-1"].keys()) == _ALL_STATUS_FIELDS
        assert all(v == 0 for v in result["kb-1"].values())

    # ------------------------------------------------------------------
    # 一个 单个 一次 在 每个 运行
    # ------------------------------------------------------------------

    def test_single_kb_id_all_five_statuses(self, call_with_rows):
        """验证 `测试 单个 kb id 全部 five statuses` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-1", "run": TaskStatus.UNSTART.value, "cnt": 3},
            {"kb_id": "kb-1", "run": TaskStatus.RUNNING.value, "cnt": 1},
            {"kb_id": "kb-1", "run": TaskStatus.CANCEL.value, "cnt": 2},
            {"kb_id": "kb-1", "run": TaskStatus.DONE.value, "cnt": 10},
            {"kb_id": "kb-1", "run": TaskStatus.FAIL.value, "cnt": 4},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-1"])

        assert result["kb-1"]["unstart_count"] == 3
        assert result["kb-1"]["running_count"] == 1
        assert result["kb-1"]["cancel_count"] == 2
        assert result["kb-1"]["done_count"] == 10
        assert result["kb-1"]["fail_count"] == 4

    # ------------------------------------------------------------------
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # ------------------------------------------------------------------

    def test_multiple_kb_ids_aggregated_separately(self, call_with_rows):
        """验证 `测试 multiple kb ids aggregated separately` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-a", "run": TaskStatus.DONE.value, "cnt": 5},
            {"kb_id": "kb-a", "run": TaskStatus.FAIL.value, "cnt": 1},
            {"kb_id": "kb-b", "run": TaskStatus.UNSTART.value, "cnt": 7},
            {"kb_id": "kb-b", "run": TaskStatus.DONE.value, "cnt": 2},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-a", "kb-b"])

        assert set(result.keys()) == {"kb-a", "kb-b"}

        assert result["kb-a"]["done_count"] == 5
        assert result["kb-a"]["fail_count"] == 1
        assert result["kb-a"]["unstart_count"] == 0
        assert result["kb-a"]["running_count"] == 0
        assert result["kb-a"]["cancel_count"] == 0

        assert result["kb-b"]["unstart_count"] == 7
        assert result["kb-b"]["done_count"] == 2
        assert result["kb-b"]["fail_count"] == 0

    # ------------------------------------------------------------------
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # ------------------------------------------------------------------

    def test_unknown_run_value_ignored(self, call_with_rows):
        """验证 `测试 unknown 运行 值 ignored` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-1", "run": "9", "cnt": 99},  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            {"kb_id": "kb-1", "run": TaskStatus.DONE.value, "cnt": 4},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-1"])

        assert result["kb-1"]["done_count"] == 4
        assert all(result["kb-1"][f] == 0 for f in _ALL_STATUS_FIELDS - {"done_count"})

    # ------------------------------------------------------------------
    # 一个 不 必须 不 在
    # ------------------------------------------------------------------

    def test_row_with_unrequested_kb_id_is_filtered_out(self, call_with_rows):
        """验证 `测试 row with unrequested kb id 是 filtered 超出` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-requested", "run": TaskStatus.DONE.value, "cnt": 3},
            {"kb_id": "kb-unexpected", "run": TaskStatus.DONE.value, "cnt": 100},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-requested"])

        assert "kb-unexpected" not in result
        assert result["kb-requested"]["done_count"] == 3

    # ------------------------------------------------------------------
    # 必须 作为 无论 的 DB 类型
    # ------------------------------------------------------------------

    def test_cnt_is_cast_to_int(self, call_with_rows):
        """验证 `测试 cnt 是 cast 到 int` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-1", "run": TaskStatus.RUNNING.value, "cnt": "7"},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-1"])

        assert result["kb-1"]["running_count"] == 7
        assert isinstance(result["kb-1"]["running_count"], int)

    # ------------------------------------------------------------------
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # ------------------------------------------------------------------

    def test_run_value_as_integer_is_handled(self, call_with_rows):
        """验证 `测试 运行 值 作为 integer 是 handled` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-1", "run": int(TaskStatus.DONE.value), "cnt": 5},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-1"])

        assert result["kb-1"]["done_count"] == 5

    # ------------------------------------------------------------------
    # 全部 会 到 0 没有
    # ------------------------------------------------------------------

    def test_all_five_fields_initialised_to_zero(self, call_with_rows):
        """验证 `测试 全部 five fields initialised 到 zero` 场景的行为与断言结果保持一致。"""
        result = call_with_rows(rows=[], kb_ids=["kb-empty"])

        assert result["kb-empty"] == {
            "unstart_count": 0,
            "running_count": 0,
            "cancel_count": 0,
            "done_count": 0,
            "fail_count": 0,
        }

    # ------------------------------------------------------------------
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 没有 文档 用于 的
    # ------------------------------------------------------------------

    def test_requested_kb_ids_all_present_in_result(self, call_with_rows):
        """验证 `测试 requested kb ids 全部 present 在 result` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-with-data", "run": TaskStatus.DONE.value, "cnt": 1},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-with-data", "kb-empty-1", "kb-empty-2"])

        assert set(result.keys()) == {"kb-with-data", "kb-empty-1", "kb-empty-2"}
        assert result["kb-empty-1"] == {f: 0 for f in _ALL_STATUS_FIELDS}
        assert result["kb-empty-2"] == {f: 0 for f in _ALL_STATUS_FIELDS}

    # ------------------------------------------------------------------
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # ------------------------------------------------------------------

    def test_schedule_status_is_not_mapped(self, call_with_rows):
        """验证 `测试 schedule status 是 不 mapped` 场景的行为与断言结果保持一致。"""
        rows = [
            {"kb_id": "kb-1", "run": TaskStatus.SCHEDULE.value, "cnt": 3},
            {"kb_id": "kb-1", "run": TaskStatus.DONE.value, "cnt": 2},
        ]
        result = call_with_rows(rows=rows, kb_ids=["kb-1"])

        assert result["kb-1"]["done_count"] == 2
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert "schedule_count" not in result["kb-1"]
        assert all(result["kb-1"][f] == 0 for f in _ALL_STATUS_FIELDS - {"done_count"})
