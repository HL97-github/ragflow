#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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

"""
模块概述：
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_recording_context.py` 的单元测试，围绕 `记录 上下文` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import time
import pytest
from rag.svr.task_executor_refactor.recording_context import (
    RecordingContext,
    get_recording_context,
    set_recording_context,
    recording_context_manager,
    timed_with_recording,
)


class TestRecordingContextInit:
    """归类 `TestRecordingContextInit` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_creates_empty_data(self):
        """验证 `测试 init 创建 empty 数据` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx._data == {}

    def test_init_creates_empty_records(self):
        """验证 `测试 init 创建 empty records` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.records == []


class TestRecordingContextRecord:
    """归类 `TestRecordingContextRecord` 相关的测试场景，便于集中阅读断言意图。"""

    def test_record_single_value(self):
        """验证 `测试 record 单个 值` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("chunk_count", 100)
        assert ctx.get("chunk_count") == 100

    def test_record_overwrites_existing_value(self):
        """验证 `测试 record overwrites existing 值` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value1")
        ctx.record("key", "value2")
        assert ctx.get("key") == "value2"

    def test_record_none_value(self):
        """验证 `测试 record none 值` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", None)
        assert ctx.get("key") is None

    def test_record_complex_object(self):
        """验证 `测试 record complex 对象` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("chunks", [{"id": 1}, {"id": 2}])
        assert ctx.get("chunks") == [{"id": 1}, {"id": 2}]


class TestRecordingContextFuncReturnValues:
    """归类 `TestRecordingContextFuncReturnValues` 相关的测试场景，便于集中阅读断言意图。"""

    def test_save_func_return_value_first_call(self):
        """验证 `测试 save func 返回 值 first 调用` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.save_func_return_value("test_func", 42)
        assert ctx.get_func_return_values("test_func") == [42]

    def test_save_func_return_value_multiple_calls(self):
        """验证 `测试 save func 返回 值 multiple 调用次数` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.save_func_return_value("test_func", 1)
        ctx.save_func_return_value("test_func", 2)
        ctx.save_func_return_value("test_func", 3)
        assert ctx.get_func_return_values("test_func") == [1, 2, 3]

    def test_get_func_return_values_nonexistent_function(self):
        """验证 `测试 get func 返回 values nonexistent function` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.get_func_return_values("nonexistent") == []

    def test_get_func_return_values_multiple_functions(self):
        """验证 `测试 get func 返回 values multiple functions` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.save_func_return_value("func_a", "a1")
        ctx.save_func_return_value("func_b", "b1")
        ctx.save_func_return_value("func_a", "a2")
        assert ctx.get_func_return_values("func_a") == ["a1", "a2"]
        assert ctx.get_func_return_values("func_b") == ["b1"]


class TestRecordingContextGet:
    """归类 `TestRecordingContextGet` 相关的测试场景，便于集中阅读断言意图。"""

    def test_get_existing_key(self):
        """验证 `测试 get existing key` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value")
        assert ctx.get("key") == "value"

    def test_get_nonexistent_key_returns_none(self):
        """验证 `测试 get nonexistent key 返回 none` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.get("missing") is None

    def test_get_nonexistent_key_returns_default(self):
        """验证 `测试 get nonexistent key 返回 默认` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.get("missing", "default") == "default"

    def test_get_with_none_default(self):
        """验证 `测试 get with none 默认` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.get("missing", None) is None


class TestRecordingContextGetAllFuncReturnValues:
    """归类 `TestRecordingContextGetAllFuncReturnValues` 相关的测试场景，便于集中阅读断言意图。"""

    def test_get_all_func_return_values_empty(self):
        """验证 `测试 get 全部 func 返回 values empty` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.get_all_func_return_values() == {}

    def test_get_all_func_return_values_with_data(self):
        """验证 `测试 get 全部 func 返回 values with 数据` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.save_func_return_value("func_a", 1)
        ctx.save_func_return_value("func_b", 2)
        result = ctx.get_all_func_return_values()
        assert result == {"func_a": [1], "func_b": [2]}

    def test_get_all_func_return_values_returns_copy(self):
        """验证 `测试 get 全部 func 返回 values 返回 copy` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.save_func_return_value("func", 1)
        result = ctx.get_all_func_return_values()
        result["func"] = []
        # 原始
        assert ctx.get_func_return_values("func") == [1]


class TestRecordingContextHas:
    """归类 `TestRecordingContextHas` 相关的测试场景，便于集中阅读断言意图。"""

    def test_has_existing_key(self):
        """验证 `测试 has existing key` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value")
        assert ctx.has("key") is True

    def test_has_nonexistent_key(self):
        """验证 `测试 has nonexistent key` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert ctx.has("missing") is False

    def test_has_after_clear(self):
        """验证 `测试 has 之后 clear` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value")
        ctx.clear()
        assert ctx.has("key") is False


class TestRecordingContextClear:
    """归类 `TestRecordingContextClear` 相关的测试场景，便于集中阅读断言意图。"""

    def test_clear_removes_all_data(self):
        """验证 `测试 clear removes 全部 数据` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key1", "value1")
        ctx.record("key2", "value2")
        ctx.clear()
        assert ctx._data == {}

    def test_clear_removes_all_records(self):
        """验证 `测试 clear removes 全部 records` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with ctx.measure("op1"):
            pass
        ctx.clear()
        assert ctx.records == []


class TestRecordingContextMeasure:
    """归类 `TestRecordingContextMeasure` 相关的测试场景，便于集中阅读断言意图。"""

    def test_measure_records_elapsed_time(self):
        """验证 `测试 measure records elapsed time` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with ctx.measure("test_op"):
            time.sleep(0.01)
        assert len(ctx.records) == 1
        assert ctx.records[0][0] == "test_op"
        assert ctx.records[0][1] >= 0.01

    def test_measure_multiple_operations(self):
        """验证 `测试 measure multiple operations` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with ctx.measure("op1"):
            time.sleep(0.01)
        with ctx.measure("op2"):
            time.sleep(0.02)
        assert len(ctx.records) == 2
        assert ctx.records[0][0] == "op1"
        assert ctx.records[1][0] == "op2"

    def test_measure_preserves_context_on_exception(self):
        """验证 `测试 measure preserves 上下文 on exception` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with pytest.raises(ValueError):
            with ctx.measure("failing_op"):
                raise ValueError("test error")
        assert len(ctx.records) == 1
        assert ctx.records[0][0] == "failing_op"


class TestRecordingContextReset:
    """归类 `TestRecordingContextReset` 相关的测试场景，便于集中阅读断言意图。"""

    def test_reset_clears_data(self):
        """验证 `测试 重置 clears 数据` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value")
        ctx.reset()
        assert ctx._data == {}

    def test_reset_clears_records(self):
        """验证 `测试 重置 clears records` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with ctx.measure("op"):
            pass
        ctx.reset()
        assert ctx.records == []


class TestRecordingContextRepr:
    """归类 `TestRecordingContextRepr` 相关的测试场景，便于集中阅读断言意图。"""

    def test_repr_empty_context(self):
        """验证 `测试 repr empty 上下文` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        assert "RecordingContext" in repr(ctx)

    def test_repr_with_data(self):
        """验证 `测试 repr with 数据` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        ctx.record("key", "value")
        r = repr(ctx)
        assert "RecordingContext" in r
        assert "key" in r


class TestContextVariableFunctions:
    """归类 `TestContextVariableFunctions` 相关的测试场景，便于集中阅读断言意图。"""

    def test_set_and_get_recording_context(self):
        """验证 `测试 set 并且 get 记录 上下文` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        set_recording_context(ctx)
        assert get_recording_context() is ctx

    def test_set_recording_context_none_unbinds(self):
        """验证 `测试 set 记录 上下文 none unbinds` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        set_recording_context(ctx)
        set_recording_context(None)
        # 之后， RuntimeError
        with pytest.raises(RuntimeError, match="no context"):
            get_recording_context()


class TestRecordingContextManager:
    """归类 `TestRecordingContextManager` 相关的测试场景，便于集中阅读断言意图。"""

    def test_context_manager_with_provided_context(self):
        """验证 `测试 上下文 管理器 with provided 上下文` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        with recording_context_manager(ctx) as mgr:
            assert mgr is ctx
            mgr.record("key", "value")
        assert ctx.get("key") == "value"

    def test_context_manager_creates_new_context(self):
        """验证 `测试 上下文 管理器 创建 新的 上下文` 场景的行为与断言结果保持一致。"""
        with recording_context_manager() as ctx:
            assert isinstance(ctx, RecordingContext)
            ctx.record("key", "value")
            assert ctx.get("key") == "value"

    def test_context_manager_restores_previous_context(self):
        """验证 `测试 上下文 管理器 restores previous 上下文` 场景的行为与断言结果保持一致。"""
        outer_ctx = RecordingContext()
        set_recording_context(outer_ctx)

        inner_ctx = RecordingContext()
        with recording_context_manager(inner_ctx):
            assert get_recording_context() is inner_ctx

        # 之后， outer_ctx
        assert get_recording_context() is outer_ctx


class TestTimedWithRecordingDecorator:
    """归类 `TestTimedWithRecordingDecorator` 相关的测试场景，便于集中阅读断言意图。"""

    def test_decorator_without_parentheses(self):
        """验证 `测试 decorator 不依赖 parentheses` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()
        set_recording_context(ctx)

        @timed_with_recording
        def test_func():
            """验证 `测试 func` 场景的行为与断言结果保持一致。"""
            time.sleep(0.01)
            return 42

        result = test_func()
        assert result == 42

    def test_decorator_with_parentheses_and_context(self):
        """验证 `测试 decorator with parentheses 并且 上下文` 场景的行为与断言结果保持一致。"""
        ctx = RecordingContext()

        @timed_with_recording(recording_context=ctx)
        def test_func():
            """验证 `测试 func` 场景的行为与断言结果保持一致。"""
            time.sleep(0.01)
            return "hello"

        result = test_func()
        assert result == "hello"

    def test_decorator_without_context_raises_error(self):
        """验证 `测试 decorator 不依赖 上下文 raises 错误` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        set_recording_context(None)

        @timed_with_recording
        def test_func():
            """验证 `测试 func` 场景的行为与断言结果保持一致。"""
            return 123

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        with pytest.raises(RuntimeError, match="no context"):
            test_func()
