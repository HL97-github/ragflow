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
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_comparator.py` 的单元测试，围绕 `comparator` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from rag.svr.task_executor_refactor.report_generator import (
    ComparisonResult,
    ComparisonReport,
)
from rag.svr.task_executor_refactor.comparator import (
    ContextComparator,
)
from rag.svr.task_executor_refactor.recording_context import RecordingContext


class TestComparisonResult:
    """归类 `TestComparisonResult` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_with_required_fields(self):
        """验证 `测试 init with required fields` 场景的行为与断言结果保持一致。"""
        result = ComparisonResult(key="test_key", match=True)
        assert result.key == "test_key"
        assert result.match is True
        assert result.production_value is None
        assert result.dry_run_value is None
        assert result.diff_details is None

    def test_init_with_all_fields(self):
        """验证 `测试 init with 全部 fields` 场景的行为与断言结果保持一致。"""
        result = ComparisonResult(key="test_key", match=False, production_value=100, dry_run_value=200, diff_details="Values differ")
        assert result.key == "test_key"
        assert result.match is False
        assert result.production_value == 100
        assert result.dry_run_value == 200
        assert result.diff_details == "Values differ"

    def test_to_dict_match(self):
        """验证 `测试 到 dict match` 场景的行为与断言结果保持一致。"""
        result = ComparisonResult(key="key", match=True)
        d = result.to_dict()
        assert d == {"key": "key", "match": True, "diff_details": None}

    def test_to_dict_mismatch(self):
        """验证 `测试 到 dict mismatch` 场景的行为与断言结果保持一致。"""
        result = ComparisonResult(key="key", match=False, diff_details="Difference")
        d = result.to_dict()
        assert d == {"key": "key", "match": False, "diff_details": "Difference"}


class TestComparisonReport:
    """归类 `TestComparisonReport` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_with_required_fields(self):
        """验证 `测试 init with required fields` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123")
        assert report.task_id == "task_123"
        assert report.total_keys == 0
        assert report.matched_keys == 0
        assert report.mismatched_keys == 0
        assert report.missing_in_production == []
        assert report.missing_in_dry_run == []
        assert report.details == []

    def test_summary_no_keys(self):
        """验证 `测试 summary 没有 keys` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123")
        assert "No keys to compare" in report.summary()

    def test_summary_with_keys(self):
        """验证 `测试 summary with keys` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123", total_keys=10, matched_keys=8, mismatched_keys=2)
        summary = report.summary()
        assert "8/10" in summary
        assert "80.0%" in summary

    def test_to_dict(self):
        """验证 `测试 到 dict` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123", total_keys=1, matched_keys=1, details=[ComparisonResult(key="k", match=True)])
        d = report.to_dict()
        assert d["task_id"] == "task_123"
        assert d["total_keys"] == 1
        assert len(d["details"]) == 1

    def test_to_markdown(self):
        """验证 `测试 到 markdown` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123", total_keys=1, matched_keys=1, mismatched_keys=0, missing_in_production=[], missing_in_dry_run=[], details=[ComparisonResult(key="k", match=True)])
        md = report.to_markdown()
        assert "# Comparison Report: task_123" in md
        assert "## Summary" in md
        assert "## Details" in md

    def test_to_markdown_empty_details(self):
        """验证 `测试 到 markdown empty details` 场景的行为与断言结果保持一致。"""
        report = ComparisonReport(task_id="task_123")
        md = report.to_markdown()
        assert "No comparison details" in md


class TestContextComparatorCompareValue:
    """归类 `TestContextComparatorCompareValue` 相关的测试场景，便于集中阅读断言意图。"""

    def test_init_default_tolerance(self):
        """验证 `测试 init 默认 tolerance` 场景的行为与断言结果保持一致。"""
        assert ContextComparator().float_tolerance == 1e-6

    def test_init_custom_tolerance(self):
        """验证 `测试 init custom tolerance` 场景的行为与断言结果保持一致。"""
        assert ContextComparator(float_tolerance=0.01).float_tolerance == 0.01

    def setup_method(self):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.comparator = ContextComparator()

    def test_compare_none_values(self):
        """验证 `测试 compare none values` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", None, None)
        assert result.match is True

    def test_compare_one_none(self):
        """验证 `测试 compare 一次 none` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", 1, None)
        assert result.match is False
        assert "None" in result.diff_details

    def test_compare_equal_strings(self):
        """验证 `测试 compare equal strings` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", "hello", "hello")
        assert result.match is True

    def test_compare_different_strings(self):
        """验证 `测试 compare different strings` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", "hello", "world")
        assert result.match is False

    def test_compare_equal_booleans(self):
        """验证 `测试 compare equal booleans` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", True, True)
        assert result.match is True

    def test_compare_different_booleans(self):
        """验证 `测试 compare different booleans` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", True, False)
        assert result.match is False

    def test_compare_equal_integers(self):
        """验证 `测试 compare equal integers` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", 42, 42)
        assert result.match is True

    def test_compare_equal_floats_within_tolerance(self):
        """验证 `测试 compare equal floats within tolerance` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", 1.0000001, 1.0000002)
        assert result.match is True

    def test_compare_different_floats_exceeding_tolerance(self):
        """验证 `测试 compare different floats exceeding tolerance` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", 1.0, 2.0)
        assert result.match is False
        assert "exceeds tolerance" in result.diff_details

    def test_compare_equal_lists(self):
        """验证 `测试 compare equal lists` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", [1, 2, 3], [1, 2, 3])
        assert result.match is True

    def test_compare_different_length_lists(self):
        """验证 `测试 compare different length lists` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", [1, 2], [1, 2, 3])
        assert result.match is False
        assert "Length differs" in result.diff_details

    def test_compare_equal_dicts(self):
        """验证 `测试 compare equal dicts` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", {"a": 1}, {"a": 1})
        assert result.match is True

    def test_compare_different_dicts(self):
        """验证 `测试 compare different dicts` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("key", {"a": 1}, {"a": 2})
        assert result.match is False

    def test_compare_chunks_key_uses_chunk_comparison(self):
        """验证 `测试 compare 分块 key 使用 分块 comparison` 场景的行为与断言结果保持一致。"""
        result = self.comparator.compare_value("raw_chunks", [{"id": "1", "content_with_weight": "a"}], [{"id": "1", "content_with_weight": "a"}])
        assert result.match is True


class TestContextComparatorCompareLists:
    """归类 `TestContextComparatorCompareLists` 相关的测试场景，便于集中阅读断言意图。"""

    def test_equal_lists(self):
        """验证 `测试 equal lists` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_lists("key", [1, 2], [1, 2])
        assert result.match is True

    def test_different_length_lists(self):
        """验证 `测试 different length lists` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_lists("key", [1], [1, 2])
        assert result.match is False

    def test_different_elements(self):
        """验证 `测试 different elements` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_lists("key", [1, 2], [1, 3])
        assert result.match is False


class TestContextComparatorCompareDicts:
    """归类 `TestContextComparatorCompareDicts` 相关的测试场景，便于集中阅读断言意图。"""

    def test_equal_dicts(self):
        """验证 `测试 equal dicts` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_dicts("key", {"a": 1}, {"a": 1})
        assert result.match is True

    def test_dicts_different_keys(self):
        """验证 `测试 dicts different keys` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_dicts("key", {"a": 1}, {"b": 1})
        assert result.match is False
        assert "Keys differ" in result.diff_details

    def test_dicts_same_keys_different_values(self):
        """验证 `测试 dicts 相同 keys different values` 场景的行为与断言结果保持一致。"""
        result = ContextComparator._compare_dicts("key", {"a": 1}, {"a": 2})
        assert result.match is False


class TestContextComparatorCompareNumbers:
    """归类 `TestContextComparatorCompareNumbers` 相关的测试场景，便于集中阅读断言意图。"""

    def test_equal_numbers(self):
        """验证 `测试 equal numbers` 场景的行为与断言结果保持一致。"""
        comparator = ContextComparator()
        result = comparator._compare_numbers("key", 1.0, 1.0)
        assert result.match is True

    def test_numbers_within_tolerance(self):
        """验证 `测试 numbers within tolerance` 场景的行为与断言结果保持一致。"""
        comparator = ContextComparator(float_tolerance=0.1)
        result = comparator._compare_numbers("key", 1.0, 1.05)
        assert result.match is True

    def test_numbers_exceeding_tolerance(self):
        """验证 `测试 numbers exceeding tolerance` 场景的行为与断言结果保持一致。"""
        comparator = ContextComparator(float_tolerance=0.01)
        result = comparator._compare_numbers("key", 1.0, 1.1)
        assert result.match is False


class TestContextComparatorCompareChunks:
    """归类 `TestContextComparatorCompareChunks` 相关的测试场景，便于集中阅读断言意图。"""

    def setup_method(self):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.comparator = ContextComparator()

    def test_equal_chunks(self):
        """验证 `测试 equal 分块` 场景的行为与断言结果保持一致。"""
        prod = [{"id": "1", "content_with_weight": "a"}]
        dry = [{"id": "1", "content_with_weight": "a"}]
        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is True

    def test_different_count_chunks(self):
        """验证 `测试 different 计数 分块` 场景的行为与断言结果保持一致。"""
        prod = [{"id": "1"}]
        dry = [{"id": "1"}, {"id": "2"}]
        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False
        assert "Chunk count differs" in result.diff_details

    def test_different_ids_chunks(self):
        """验证 `测试 different ids 分块` 场景的行为与断言结果保持一致。"""
        prod = [{"id": "1"}]
        dry = [{"id": "2"}]
        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False
        assert "Chunk IDs differ" in result.diff_details

    def test_empty_chunks_lists(self):
        """验证 `测试 empty 分块 lists` 场景的行为与断言结果保持一致。"""
        result = self.comparator._compare_chunks("raw_chunks", [], [])
        assert result.match is True

    def test_all_chunks_compared_not_sampled(self):
        """验证 `测试 全部 分块 compared 不 sampled` 场景的行为与断言结果保持一致。"""
        prod = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(10)]
        dry = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(10)]
        # 仅 分块 5 (不 在 旧的)
        dry[5]["content_with_weight"] = "different_content"

        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False
        assert "Content differs" in result.diff_details

    def test_all_chunks_detect_first_difference(self):
        """验证 `测试 全部 分块 detect first difference` 场景的行为与断言结果保持一致。"""
        prod = [{"id": "1", "content_with_weight": "a"}, {"id": "2", "content_with_weight": "b"}]
        dry = [{"id": "1", "content_with_weight": "different"}, {"id": "2", "content_with_weight": "b"}]

        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False

    def test_all_chunks_detect_last_difference(self):
        """验证 `测试 全部 分块 detect last difference` 场景的行为与断言结果保持一致。"""
        prod = [{"id": "1", "content_with_weight": "a"}, {"id": "2", "content_with_weight": "b"}]
        dry = [{"id": "1", "content_with_weight": "a"}, {"id": "2", "content_with_weight": "different"}]

        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False

    def test_all_chunks_large_list_all_match(self):
        """验证 `测试 全部 分块 large 列表 全部 match` 场景的行为与断言结果保持一致。"""
        prod = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(100)]
        dry = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(100)]

        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is True

    def test_all_chunks_large_list_one_mismatch(self):
        """验证 `测试 全部 分块 large 列表 一次 mismatch` 场景的行为与断言结果保持一致。"""
        prod = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(100)]
        dry = [{"id": str(i), "content_with_weight": f"content_{i}"} for i in range(100)]
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        dry[99]["content_with_weight"] = "different"

        result = self.comparator._compare_chunks("raw_chunks", prod, dry)
        assert result.match is False


class TestContextComparatorExtractChunkIds:
    """归类 `TestContextComparatorExtractChunkIds` 相关的测试场景，便于集中阅读断言意图。"""

    def test_extract_ids_from_valid_chunks(self):
        """验证 `测试 extract ids 从 valid 分块` 场景的行为与断言结果保持一致。"""
        chunks = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
        ids = ContextComparator._extract_chunk_ids(chunks)
        assert ids == {"1", "2", "3"}

    def test_extract_ids_from_empty_chunks(self):
        """验证 `测试 extract ids 从 empty 分块` 场景的行为与断言结果保持一致。"""
        ids = ContextComparator._extract_chunk_ids([])
        assert ids == set()

    def test_extract_ids_from_chunks_without_id(self):
        """验证 `测试 extract ids 从 分块 不依赖 id` 场景的行为与断言结果保持一致。"""
        chunks = [{"content": "a"}, {"id": "1"}]
        ids = ContextComparator._extract_chunk_ids(chunks)
        assert ids == {"1"}


class TestContextComparatorGetChunkId:
    """归类 `TestContextComparatorGetChunkId` 相关的测试场景，便于集中阅读断言意图。"""

    def test_get_id_from_valid_chunk(self):
        """验证 `测试 get id 从 valid 分块` 场景的行为与断言结果保持一致。"""
        chunk = {"id": "123"}
        assert ContextComparator._get_chunk_id(chunk) == "123"

    def test_get_id_from_chunk_without_id(self):
        """验证 `测试 get id 从 分块 不依赖 id` 场景的行为与断言结果保持一致。"""
        chunk = {"content": "a"}
        assert ContextComparator._get_chunk_id(chunk) == ""

    def test_get_id_from_non_dict(self):
        """验证 `测试 get id 从 non dict` 场景的行为与断言结果保持一致。"""
        assert ContextComparator._get_chunk_id("not a dict") == ""


class TestContextComparatorCompare:
    """归类 `TestContextComparatorCompare` 相关的测试场景，便于集中阅读断言意图。"""

    def setup_method(self):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.comparator = ContextComparator()

    def test_compare_empty_contexts(self):
        """验证 `测试 compare empty contexts` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        report = self.comparator.compare("task_1", ctx1, ctx2)
        assert report.total_keys == 0

    def test_compare_matching_values(self):
        """验证 `测试 compare matching values` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("key", "value")
        ctx2.record("key", "value")
        report = self.comparator.compare("task_1", ctx1, ctx2)
        assert report.matched_keys == 1
        assert report.mismatched_keys == 0

    def test_compare_mismatching_values(self):
        """验证 `测试 compare mismatching values` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("key1", "value1")
        ctx2.record("key1", "value2")
        report = self.comparator.compare("task_1", ctx1, ctx2)
        assert report.mismatched_keys == 1

    def test_compare_missing_key_in_one_context(self):
        """验证 `测试 compare missing key 在 一次 上下文` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("key1", "value1")
        report = self.comparator.compare("task_1", ctx1, ctx2)
        assert "key1" in report.missing_in_dry_run

    def test_compare_with_specific_keys(self):
        """验证 `测试 compare with specific keys` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("key1", "value1")
        ctx1.record("key2", "value2")
        ctx2.record("key1", "value1")
        ctx2.record("key2", "value2")
        report = self.comparator.compare("task_1", ctx1, ctx2, comparison_keys=["key1"])
        assert report.total_keys == 1

    def test_compare_filters_out_time_keys(self):
        """验证 `测试 compare 过滤条件 超出 time keys` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("operation_time", 1.0)
        ctx2.record("operation_time", 1.0)
        report = self.comparator.compare("task_1", ctx1, ctx2)
        assert report.total_keys == 0


class TestContextComparatorStripNonDeterministicFields:
    """归类 `TestContextComparatorStripNonDeterministicFields` 相关的测试场景，便于集中阅读断言意图。"""

    def setup_method(self):
        """执行 `setup method` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.comparator = ContextComparator()

    def test_strip_seconds_from_dict_value(self):
        """验证 `测试 strip seconds 从 dict 值` 场景的行为与断言结果保持一致。"""
        data = {"graphrag_result": {"seconds": 45.48, "status": "done"}, "other_key": "value"}
        result = self.comparator._strip_non_deterministic_fields(data)
        assert "seconds" not in result["graphrag_result"]
        assert result["graphrag_result"] == {"status": "done"}
        assert result["other_key"] == "value"

    def test_strip_seconds_from_multiple_dict_values(self):
        """验证 `测试 strip seconds 从 multiple dict values` 场景的行为与断言结果保持一致。"""
        data = {"result1": {"seconds": 10.0, "count": 5}, "result2": {"seconds": 20.0, "name": "test"}, "simple_key": 123}
        result = self.comparator._strip_non_deterministic_fields(data)
        assert result["result1"] == {"count": 5}
        assert result["result2"] == {"name": "test"}
        assert result["simple_key"] == 123

    def test_strip_does_not_modify_original_dict(self):
        """验证 `测试 strip 会 不 modify 原始 dict` 场景的行为与断言结果保持一致。"""
        data = {"result": {"seconds": 1.0, "value": "test"}}
        _ = data["result"].copy()
        self.comparator._strip_non_deterministic_fields(data)
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert "seconds" in data["result"]

    def test_strip_with_empty_dict_values(self):
        """验证 `测试 strip with empty dict values` 场景的行为与断言结果保持一致。"""
        data = {"empty_dict": {}, "normal_key": "value"}
        result = self.comparator._strip_non_deterministic_fields(data)
        assert result["empty_dict"] == {}
        assert result["normal_key"] == "value"

    def test_strip_with_non_dict_values(self):
        """验证 `测试 strip with non dict values` 场景的行为与断言结果保持一致。"""
        data = {"string_val": "test", "int_val": 42, "list_val": [1, 2, 3], "dict_val": {"seconds": 1.0, "name": "test"}}
        result = self.comparator._strip_non_deterministic_fields(data)
        assert result["string_val"] == "test"
        assert result["int_val"] == 42
        assert result["list_val"] == [1, 2, 3]
        assert result["dict_val"] == {"name": "test"}

    def test_strip_seconds_from_graphrag_result(self):
        """验证 `测试 strip seconds 从 graphrag result` 场景的行为与断言结果保持一致。"""
        prod_data = {"graphrag_result": {"seconds": 45.48, "status": "success", "entity_count": 100}}
        dry_run_data = {"graphrag_result": {"seconds": 0.99, "status": "success", "entity_count": 100}}
        prod_stripped = self.comparator._strip_non_deterministic_fields(prod_data)
        dry_run_stripped = self.comparator._strip_non_deterministic_fields(dry_run_data)

        # 之后， (用于)
        assert prod_stripped["graphrag_result"] == {"status": "success", "entity_count": 100}
        assert dry_run_stripped["graphrag_result"] == {"status": "success", "entity_count": 100}
        assert prod_stripped["graphrag_result"] == dry_run_stripped["graphrag_result"]

    def test_compare_with_seconds_in_dict_values(self):
        """验证 `测试 compare with seconds 在 dict values` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("graphrag_result", {"seconds": 45.48, "status": "success"})
        ctx2.record("graphrag_result", {"seconds": 0.99, "status": "success"})

        report = self.comparator.compare("task_1", ctx1, ctx2)
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert report.matched_keys == 1
        assert report.mismatched_keys == 0

    def test_compare_with_different_dict_values_excluding_seconds(self):
        """验证 `测试 compare with different dict values excluding seconds` 场景的行为与断言结果保持一致。"""
        ctx1 = RecordingContext()
        ctx2 = RecordingContext()
        ctx1.record("graphrag_result", {"seconds": 45.48, "status": "success", "count": 100})
        ctx2.record("graphrag_result", {"seconds": 0.99, "status": "failed", "count": 50})

        report = self.comparator.compare("task_1", ctx1, ctx2)
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert report.mismatched_keys == 1
        assert report.matched_keys == 0
