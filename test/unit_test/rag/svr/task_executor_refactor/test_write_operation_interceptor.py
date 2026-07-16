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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_write_operation_interceptor.py` 的单元测试，围绕 `write operation interceptor` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from rag.svr.task_executor_refactor.write_operation_interceptor import (
    WriteOperationInterceptor,
    ALLOWED_METHOD_NAMES,
)


def _create_valid_recorded_values():
    """构造 `创建 valid recorded values` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return {method: [] for method in ALLOWED_METHOD_NAMES}


@pytest.fixture
def valid_recorded_values():
    """执行 `valid recorded values` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return _create_valid_recorded_values()


class TestAllowedMethodNames:
    """归类 `TestAllowedMethodNames` 相关的测试场景，便于集中阅读断言意图。"""

    def test_allowed_method_names_count(self):
        """验证 `测试 allowed method names 计数` 场景的行为与断言结果保持一致。"""
        assert len(ALLOWED_METHOD_NAMES) == 10

    def test_allowed_method_names_contains_expected_methods(self):
        """验证 `测试 allowed method names contains expected methods` 场景的行为与断言结果保持一致。"""
        expected_methods = {
            "KnowledgebaseService.update_by_id",
            "TaskService.update_chunk_ids",
            "DocumentService.increment_chunk_num",
            "DocMetadataService.update_document_metadata",
            "PipelineOperationLogService.record_pipeline_operation",
            "handle_save_to_memory_task",
            "PipelineOperationLogService.create",
            "delete_raptor_chunks",
            "docStoreConn.insert",
            "docStoreConn.delete",
        }
        assert ALLOWED_METHOD_NAMES == expected_methods


class TestWriteOperationInterceptorInit:
    """归类 `TestWriteOperationInterceptorInit` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_with_valid_empty_values(self, valid_recorded_values):
        """验证 `测试 init with valid empty values` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor is not None

    def test_init_with_valid_values(self, valid_recorded_values):
        """验证 `测试 init with valid values` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [1, 0]
        valid_recorded_values["handle_save_to_memory_task"] = [None]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor is not None

    def test_init_with_extra_keys_ignored(self, valid_recorded_values):
        """验证 `测试 init with extra keys ignored` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["invalid_method_name"] = [1, 2, 3]
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor is not None
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert "invalid_method_name" not in interceptor._recorded_values


class TestWriteOperationInterceptorIntercept:
    """归类 `TestWriteOperationInterceptorIntercept` 相关的测试场景，便于集中阅读断言意图。"""

    def test_intercept_returns_first_value(self, valid_recorded_values):
        """验证 `测试 intercept 返回 first 值` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [1, 0, 2]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        result = interceptor.intercept("KnowledgebaseService.update_by_id")
        assert result == 1

    def test_intercept_returns_subsequent_values(self, valid_recorded_values):
        """验证 `测试 intercept 返回 subsequent values` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [1, 0, 2]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor.intercept("KnowledgebaseService.update_by_id") == 1
        assert interceptor.intercept("KnowledgebaseService.update_by_id") == 0
        assert interceptor.intercept("KnowledgebaseService.update_by_id") == 2

    def test_intercept_invalid_method_raises_value_error(self, valid_recorded_values):
        """验证 `测试 intercept invalid method raises 值 错误` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        with pytest.raises(ValueError, match="Cannot intercept method"):
            interceptor.intercept("invalid_method_name")

    def test_intercept_empty_list_raises_index_error(self, valid_recorded_values):
        """验证 `测试 intercept empty 列表 raises index 错误` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        with pytest.raises(IndexError, match="No more recorded values"):
            interceptor.intercept("KnowledgebaseService.update_by_id")

    def test_intercept_pops_value(self, valid_recorded_values):
        """验证 `测试 intercept pops 值` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [42]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        interceptor.intercept("KnowledgebaseService.update_by_id")
        # 检查， 不 原始 输入 列表 (是)
        assert len(interceptor._recorded_values["KnowledgebaseService.update_by_id"]) == 0

    def test_intercept_with_none_value(self, valid_recorded_values):
        """验证 `测试 intercept with none 值` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["handle_save_to_memory_task"] = [None]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        result = interceptor.intercept("handle_save_to_memory_task")
        assert result is None

    def test_intercept_with_default_value_when_empty(self, valid_recorded_values):
        """验证 `测试 intercept with 默认 值 when empty` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        result = interceptor.intercept("KnowledgebaseService.update_by_id", default_value=42)
        assert result == 42

    def test_intercept_with_default_value_none_when_empty(self, valid_recorded_values):
        """验证 `测试 intercept with 默认 值 none when empty` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        # 中文学习注释：这里交代默认测试配置、夹具工厂或模拟对象的用途。
        # 中文学习注释：这里交代默认测试配置、夹具工厂或模拟对象的用途。
        result = interceptor.intercept("KnowledgebaseService.update_by_id", default_value=None)
        assert result is None

    def test_intercept_default_value_does_not_affect_existing_values(self, valid_recorded_values):
        """验证 `测试 intercept 默认 值 会 不 affect existing values` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [100]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        # 中文学习注释：这里交代默认测试配置、夹具工厂或模拟对象的用途。
        result = interceptor.intercept("KnowledgebaseService.update_by_id", default_value=999)
        assert result == 100

    @pytest.mark.parametrize(
        "default_value",
        [
            "default_string",
            {"status": "success", "data": [1, 2, 3]},
            [1, 2, 3, 4, 5],
            (1, "two", 3.0),
            True,
            False,
            0,
            "",
            [],
            {},
        ],
    )
    def test_intercept_with_various_default_values(self, valid_recorded_values, default_value):
        """验证 `测试 intercept with various 默认 values` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        result = interceptor.intercept("KnowledgebaseService.update_by_id", default_value=default_value)
        assert result == default_value

    def test_intercept_with_complex_values(self, valid_recorded_values):
        """验证 `测试 intercept with complex values` 场景的行为与断言结果保持一致。"""
        complex_value = {"key": "value", "nested": [1, 2, 3]}
        valid_recorded_values["DocMetadataService.update_document_metadata"] = [complex_value]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        result = interceptor.intercept("DocMetadataService.update_document_metadata")
        assert result == complex_value


class TestWriteOperationInterceptorRemainingCount:
    """归类 `TestWriteOperationInterceptorRemainingCount` 相关的测试场景，便于集中阅读断言意图。"""

    def test_remaining_count_with_values(self, valid_recorded_values):
        """验证 `测试 remaining 计数 with values` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [1, 2, 3]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 3

    def test_remaining_count_empty_list(self, valid_recorded_values):
        """验证 `测试 remaining 计数 empty 列表` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 0

        with pytest.raises(IndexError):
            interceptor.intercept("KnowledgebaseService.update_by_id")

    def test_remaining_count_after_intercept(self, valid_recorded_values):
        """验证 `测试 remaining 计数 之后 intercept` 场景的行为与断言结果保持一致。"""
        valid_recorded_values["KnowledgebaseService.update_by_id"] = [1, 2, 3]
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 3
        interceptor.intercept("KnowledgebaseService.update_by_id")
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 2
        interceptor.intercept("KnowledgebaseService.update_by_id")
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 1
        interceptor.intercept("KnowledgebaseService.update_by_id")
        assert interceptor.remaining_count("KnowledgebaseService.update_by_id") == 0

    def test_remaining_count_invalid_method(self, valid_recorded_values):
        """验证 `测试 remaining 计数 invalid method` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        assert interceptor.remaining_count("invalid_method") == 0


class TestWriteOperationInterceptorRepr:
    """归类 `TestWriteOperationInterceptorRepr` 相关的测试场景，便于集中阅读断言意图。"""

    def test_repr_contains_class_name(self, valid_recorded_values):
        """验证 `测试 repr contains class name` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        repr_str = repr(interceptor)
        assert "WriteOperationInterceptor" in repr_str

    def test_repr_contains_total_recorded(self, valid_recorded_values):
        """验证 `测试 repr contains total recorded` 场景的行为与断言结果保持一致。"""
        interceptor = WriteOperationInterceptor(valid_recorded_values)
        repr_str = repr(interceptor)
        assert "total_recorded=" in repr_str
