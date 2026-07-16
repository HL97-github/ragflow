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
本模块收集 `test/unit_test/rag/utils/test_raptor_utils.py` 的单元测试，围绕 `raptor utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from rag.utils.raptor_utils import (
    RAPTOR_TREE_BUILDER,
    PSI_TREE_BUILDER,
    GMM_CLUSTERING_METHOD,
    AHC_CLUSTERING_METHOD,
    get_raptor_tree_builder,
    get_raptor_clustering_method,
    _as_extra_dict,
    _has_raptor_marker,
    _raptor_methods_from_fields,
    collect_raptor_methods,
    collect_raptor_chunk_ids,
    make_raptor_summary_chunk_id,
    is_structured_file_type,
    is_tabular_pdf,
    should_skip_raptor,
    get_skip_reason,
)


class TestGetRaptorTreeBuilder:
    """归类 `TestGetRaptorTreeBuilder` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_default_raptor_tree_builder(self):
        """验证 `测试 返回 默认 raptor tree builder` 场景的行为与断言结果保持一致。"""
        result = get_raptor_tree_builder(None)
        assert result == RAPTOR_TREE_BUILDER

    def test_returns_default_with_empty_config(self):
        """验证 `测试 返回 默认 with empty config` 场景的行为与断言结果保持一致。"""
        result = get_raptor_tree_builder({})
        assert result == RAPTOR_TREE_BUILDER

    def test_returns_configured_tree_builder(self):
        """验证 `测试 返回 已配置 tree builder` 场景的行为与断言结果保持一致。"""
        config = {"tree_builder": PSI_TREE_BUILDER}
        result = get_raptor_tree_builder(config)
        assert result == PSI_TREE_BUILDER

    def test_returns_ext_tree_builder(self):
        """验证 `测试 返回 ext tree builder` 场景的行为与断言结果保持一致。"""
        config = {"tree_builder": "old", "ext": {"tree_builder": PSI_TREE_BUILDER}}
        result = get_raptor_tree_builder(config)
        assert result == PSI_TREE_BUILDER

    def test_raises_error_for_unsupported_tree_builder(self):
        """验证 `测试 raises 错误 用于 unsupported tree builder` 场景的行为与断言结果保持一致。"""
        config = {"tree_builder": "unknown"}
        with pytest.raises(ValueError, match="Unsupported RAPTOR tree builder"):
            get_raptor_tree_builder(config)


class TestGetRaptorClusteringMethod:
    """归类 `TestGetRaptorClusteringMethod` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_default_gmm(self):
        """验证 `测试 返回 默认 gmm` 场景的行为与断言结果保持一致。"""
        result = get_raptor_clustering_method(None)
        assert result == GMM_CLUSTERING_METHOD

    def test_returns_configured_clustering_method(self):
        """验证 `测试 返回 已配置 clustering method` 场景的行为与断言结果保持一致。"""
        config = {"clustering_method": AHC_CLUSTERING_METHOD}
        result = get_raptor_clustering_method(config)
        assert result == AHC_CLUSTERING_METHOD

    def test_returns_ext_clustering_method(self):
        """验证 `测试 返回 ext clustering method` 场景的行为与断言结果保持一致。"""
        config = {"clustering_method": "old", "ext": {"clustering_method": AHC_CLUSTERING_METHOD}}
        result = get_raptor_clustering_method(config)
        assert result == AHC_CLUSTERING_METHOD

    def test_raises_error_for_unsupported_clustering_method(self):
        """验证 `测试 raises 错误 用于 unsupported clustering method` 场景的行为与断言结果保持一致。"""
        config = {"clustering_method": "unknown"}
        with pytest.raises(ValueError, match="Unsupported RAPTOR clustering method"):
            get_raptor_clustering_method(config)


class TestAsExtraDict:
    """归类 `TestAsExtraDict` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_dict_as_is(self):
        """验证 `测试 返回 dict 作为 是` 场景的行为与断言结果保持一致。"""
        input_dict = {"key": "value"}
        result = _as_extra_dict(input_dict)
        assert result == input_dict

    def test_returns_empty_dict_for_none(self):
        """验证 `测试 返回 empty dict 用于 none` 场景的行为与断言结果保持一致。"""
        result = _as_extra_dict(None)
        assert result == {}

    def test_returns_empty_dict_for_empty_string(self):
        """验证 `测试 返回 empty dict 用于 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = _as_extra_dict("")
        assert result == {}

    def test_parses_valid_json_string(self):
        """验证 `测试 parses valid json 字符串` 场景的行为与断言结果保持一致。"""
        input_str = '{"key": "value"}'
        result = _as_extra_dict(input_str)
        assert result == {"key": "value"}

    def test_returns_empty_dict_for_non_dict_json(self):
        """验证 `测试 返回 empty dict 用于 non dict json` 场景的行为与断言结果保持一致。"""
        input_str = "[1, 2, 3]"
        result = _as_extra_dict(input_str)
        assert result == {}

    def test_parses_python_dict_literal(self):
        """验证 `测试 parses python dict literal` 场景的行为与断言结果保持一致。"""
        input_str = "{'key': 'value'}"
        result = _as_extra_dict(input_str)
        assert result == {"key": "value"}

    def test_returns_empty_dict_for_malformed_string(self):
        """验证 `测试 返回 empty dict 用于 格式异常的 字符串` 场景的行为与断言结果保持一致。"""
        input_str = "{invalid json}"
        result = _as_extra_dict(input_str)
        assert result == {}


class TestHasRaptorMarker:
    """归类 `TestHasRaptorMarker` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_true_for_raptor_string(self):
        """验证 `测试 返回 true 用于 raptor 字符串` 场景的行为与断言结果保持一致。"""
        assert _has_raptor_marker("raptor") is True

    def test_returns_true_for_raptor_in_list(self):
        """验证 `测试 返回 true 用于 raptor 在 列表` 场景的行为与断言结果保持一致。"""
        assert _has_raptor_marker(["raptor", "other"]) is True

    def test_returns_false_for_other_string(self):
        """验证 `测试 返回 false 用于 其他 字符串` 场景的行为与断言结果保持一致。"""
        assert _has_raptor_marker("other") is False

    def test_returns_false_for_empty_list(self):
        """验证 `测试 返回 false 用于 empty 列表` 场景的行为与断言结果保持一致。"""
        assert _has_raptor_marker([]) is False

    def test_returns_false_for_list_without_raptor(self):
        """验证 `测试 返回 false 用于 列表 不依赖 raptor` 场景的行为与断言结果保持一致。"""
        assert _has_raptor_marker(["psi", "other"]) is False


class TestRaptorMethodsFromFields:
    """归类 `TestRaptorMethodsFromFields` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_default_raptor_method(self):
        """验证 `测试 返回 默认 raptor method` 场景的行为与断言结果保持一致。"""
        result = _raptor_methods_from_fields({})
        assert result == {RAPTOR_TREE_BUILDER}

    def test_returns_method_from_extra_dict(self):
        """验证 `测试 返回 method 从 extra dict` 场景的行为与断言结果保持一致。"""
        fields = {"extra": {"raptor_method": PSI_TREE_BUILDER}}
        result = _raptor_methods_from_fields(fields)
        assert result == {PSI_TREE_BUILDER}

    def test_returns_method_from_extra_field(self):
        """验证 `测试 返回 method 从 extra field` 场景的行为与断言结果保持一致。"""
        fields = {"extra": "{'raptor_method': 'psi'}"}
        result = _raptor_methods_from_fields(fields)
        assert result == {PSI_TREE_BUILDER}

    def test_handles_list_method(self):
        """验证 `测试 handles 列表 method` 场景的行为与断言结果保持一致。"""
        fields = {"extra": {"raptor_method": ["raptor", "psi"]}}
        result = _raptor_methods_from_fields(fields)
        assert result == {RAPTOR_TREE_BUILDER, PSI_TREE_BUILDER}

    def test_handles_empty_method(self):
        """验证 `测试 handles empty method` 场景的行为与断言结果保持一致。"""
        fields = {"extra": {"raptor_method": ""}}
        result = _raptor_methods_from_fields(fields)
        assert result == {RAPTOR_TREE_BUILDER}


class TestCollectRaptorMethods:
    """归类 `TestCollectRaptorMethods` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_empty_set_for_empty_map(self):
        """验证 `测试 返回 empty set 用于 empty map` 场景的行为与断言结果保持一致。"""
        result = collect_raptor_methods({})
        assert result == set()

    def test_collects_methods_from_raptor_chunks(self):
        """验证 `测试 collects methods 从 raptor 分块` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": PSI_TREE_BUILDER}}}
        result = collect_raptor_methods(field_map)
        assert result == {PSI_TREE_BUILDER}

    def test_skips_non_raptor_chunks(self):
        """验证 `测试 skips non raptor 分块` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "other", "extra": {"raptor_method": PSI_TREE_BUILDER}}}
        result = collect_raptor_methods(field_map)
        assert result == set()

    def test_collects_multiple_methods(self):
        """验证 `测试 collects multiple methods` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}, "chunk_2": {"raptor_kwd": "raptor", "extra": {"raptor_method": "psi"}}}
        result = collect_raptor_methods(field_map)
        assert result == {RAPTOR_TREE_BUILDER, PSI_TREE_BUILDER}


class TestCollectRaptorChunkIds:
    """归类 `TestCollectRaptorChunkIds` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_empty_set_for_empty_map(self):
        """验证 `测试 返回 empty set 用于 empty map` 场景的行为与断言结果保持一致。"""
        result = collect_raptor_chunk_ids({})
        assert result == set()

    def test_collects_ids_of_raptor_chunks(self):
        """验证 `测试 collects ids 的 raptor 分块` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "raptor"}, "chunk_2": {"raptor_kwd": "raptor"}}
        result = collect_raptor_chunk_ids(field_map)
        assert result == {"chunk_1", "chunk_2"}

    def test_excludes_specified_methods(self):
        """验证 `测试 excludes specified methods` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}, "chunk_2": {"raptor_kwd": "raptor", "extra": {"raptor_method": "psi"}}}
        result = collect_raptor_chunk_ids(field_map, exclude_methods={"raptor"})
        assert result == {"chunk_2"}

    def test_skips_non_raptor_chunks(self):
        """验证 `测试 skips non raptor 分块` 场景的行为与断言结果保持一致。"""
        field_map = {"chunk_1": {"raptor_kwd": "raptor"}, "chunk_2": {"raptor_kwd": "other"}}
        result = collect_raptor_chunk_ids(field_map)
        assert result == {"chunk_1"}


class TestMakeRaptorSummaryChunkId:
    """归类 `TestMakeRaptorSummaryChunkId` 相关的测试场景，便于集中阅读断言意图。"""

    def test_generates_consistent_id(self):
        """验证 `测试 generates consistent id` 场景的行为与断言结果保持一致。"""
        id1 = make_raptor_summary_chunk_id("content", "doc_1")
        id2 = make_raptor_summary_chunk_id("content", "doc_1")
        assert id1 == id2

    def test_generates_different_ids_for_different_content(self):
        """验证 `测试 generates different ids 用于 different content` 场景的行为与断言结果保持一致。"""
        id1 = make_raptor_summary_chunk_id("content1", "doc_1")
        id2 = make_raptor_summary_chunk_id("content2", "doc_1")
        assert id1 != id2

    def test_generates_different_ids_for_different_doc(self):
        """验证 `测试 generates different ids 用于 different doc` 场景的行为与断言结果保持一致。"""
        id1 = make_raptor_summary_chunk_id("content", "doc_1")
        id2 = make_raptor_summary_chunk_id("content", "doc_2")
        assert id1 != id2

    def test_returns_string(self):
        """验证 `测试 返回 字符串` 场景的行为与断言结果保持一致。"""
        result = make_raptor_summary_chunk_id("content", "doc_1")
        assert isinstance(result, str)


class TestIsStructuredFileType:
    """归类 `TestIsStructuredFileType` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_true_for_xlsx(self):
        """验证 `测试 返回 true 用于 xlsx` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".xlsx") is True

    def test_returns_true_for_xls(self):
        """验证 `测试 返回 true 用于 xls` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".xls") is True

    def test_returns_true_for_csv(self):
        """验证 `测试 返回 true 用于 csv` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".csv") is True

    def test_returns_true_for_tsv(self):
        """验证 `测试 返回 true 用于 tsv` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".tsv") is True

    def test_returns_false_for_pdf(self):
        """验证 `测试 返回 false 用于 pdf` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".pdf") is False

    def test_returns_false_for_txt(self):
        """验证 `测试 返回 false 用于 txt` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".txt") is False

    def test_returns_false_for_none(self):
        """验证 `测试 返回 false 用于 none` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(None) is False

    def test_returns_false_for_empty_string(self):
        """验证 `测试 返回 false 用于 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type("") is False

    def test_handles_case_insensitive(self):
        """验证 `测试 handles case insensitive` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type(".XLSX") is True
        assert is_structured_file_type("xlsx") is True

    def test_handles_missing_dot(self):
        """验证 `测试 handles missing dot` 场景的行为与断言结果保持一致。"""
        assert is_structured_file_type("xlsx") is True


class TestIsTabularPdf:
    """归类 `TestIsTabularPdf` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_true_for_table_parser(self):
        """验证 `测试 返回 true 用于 table parser` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("table", {}) is True

    def test_returns_true_for_html4excel(self):
        """验证 `测试 返回 true 用于 html4excel` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("naive", {"html4excel": True}) is True

    def test_returns_false_for_naive_parser(self):
        """验证 `测试 返回 false 用于 naive parser` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("naive", {}) is False

    def test_returns_false_for_empty_parser_id(self):
        """验证 `测试 返回 false 用于 empty parser id` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("", {}) is False

    def test_returns_false_for_html4excel_false(self):
        """验证 `测试 返回 false 用于 html4excel false` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("naive", {"html4excel": False}) is False

    def test_handles_case_insensitive_parser_id(self):
        """验证 `测试 handles case insensitive parser id` 场景的行为与断言结果保持一致。"""
        assert is_tabular_pdf("TABLE", {}) is True
        assert is_tabular_pdf("Table", {}) is True


class TestShouldSkipRaptor:
    """归类 `TestShouldSkipRaptor` 相关的测试场景，便于集中阅读断言意图。"""

    def test_skips_for_xlsx_file(self):
        """验证 `测试 skips 用于 xlsx 文件` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".xlsx") is True

    def test_skips_for_csv_file(self):
        """验证 `测试 skips 用于 csv 文件` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".csv") is True

    def test_skips_for_tabular_pdf(self):
        """验证 `测试 skips 用于 tabular pdf` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".pdf", parser_id="table") is True

    def test_does_not_skip_for_normal_pdf(self):
        """验证 `测试 会 不 skip 用于 normal pdf` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".pdf", parser_id="naive") is False

    def test_does_not_skip_for_txt_file(self):
        """验证 `测试 会 不 skip 用于 txt 文件` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".txt") is False

    def test_respects_auto_disable_config_false(self):
        """验证 `测试 respects auto disable config false` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".xlsx", raptor_config={"auto_disable_for_structured_data": False}) is False

    def test_respects_auto_disable_config_true(self):
        """验证 `测试 respects auto disable config true` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".xlsx", raptor_config={"auto_disable_for_structured_data": True}) is True

    def test_default_auto_disable_is_true(self):
        """验证 `测试 默认 auto disable 是 true` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=".xlsx") is True

    def test_returns_false_for_none_file_type(self):
        """验证 `测试 返回 false 用于 none 文件 类型` 场景的行为与断言结果保持一致。"""
        assert should_skip_raptor(file_type=None) is False


class TestGetSkipReason:
    """归类 `TestGetSkipReason` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_reason_for_structured_file(self):
        """验证 `测试 返回 reason 用于 structured 文件` 场景的行为与断言结果保持一致。"""
        reason = get_skip_reason(file_type=".xlsx")
        assert "Structured data file" in reason
        assert ".xlsx" in reason

    def test_returns_reason_for_tabular_pdf(self):
        """验证 `测试 返回 reason 用于 tabular pdf` 场景的行为与断言结果保持一致。"""
        reason = get_skip_reason(file_type=".pdf", parser_id="table")
        assert "Tabular PDF" in reason
        assert "table" in reason

    def test_returns_empty_for_normal_pdf(self):
        """验证 `测试 返回 empty 用于 normal pdf` 场景的行为与断言结果保持一致。"""
        reason = get_skip_reason(file_type=".pdf", parser_id="naive")
        assert reason == ""

    def test_returns_empty_for_txt_file(self):
        """验证 `测试 返回 empty 用于 txt 文件` 场景的行为与断言结果保持一致。"""
        reason = get_skip_reason(file_type=".txt")
        assert reason == ""

    def test_returns_empty_for_none_file_type(self):
        """验证 `测试 返回 empty 用于 none 文件 类型` 场景的行为与断言结果保持一致。"""
        reason = get_skip_reason(file_type=None)
        assert reason == ""
