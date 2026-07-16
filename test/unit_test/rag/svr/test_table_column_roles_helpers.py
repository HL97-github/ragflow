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
本模块收集 `test/unit_test/rag/svr/test_table_column_roles_helpers.py` 的单元测试，围绕 `table column roles 辅助函数` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from rag.utils.table_es_metadata import (
    _es_field_value_to_doc_metadata,
    _es_raw_field_key_from_typed,
    _probe_es_typed_key_for_column,
    _resolve_es_chunk_field_key,
    merge_table_parser_config_from_kb,
    table_parser_strip_doc_metadata_keys,
)


class TestProbeEsTypedKeyForColumn:
    """归类 `TestProbeEsTypedKeyForColumn` 相关的测试场景，便于集中阅读断言意图。"""
    def test_probe_es_typed_key_tks(self):
        """验证 `测试 probe es typed key tks` 场景的行为与断言结果保持一致。"""
        chunk = {"country_tks": "tok", "other": 1}
        assert _probe_es_typed_key_for_column("country", chunk) == "country_tks"

    def test_probe_es_typed_key_dt(self):
        """验证 `测试 probe es typed key dt` 场景的行为与断言结果保持一致。"""
        chunk = {"published_date_dt": "2024-01-01"}
        assert _probe_es_typed_key_for_column("published_date", chunk) == "published_date_dt"

    def test_probe_es_typed_key_raw(self):
        # 仅 (没有 _tks) — 返回
        """验证 `测试 probe es typed key raw` 场景的行为与断言结果保持一致。"""
        chunk = {"country_raw": "Brazil"}
        assert _probe_es_typed_key_for_column("country", chunk) == "country_raw"

    def test_probe_es_typed_key_no_match(self):
        """验证 `测试 probe es typed key 没有 match` 场景的行为与断言结果保持一致。"""
        chunk = {"other_kwd": "x"}
        assert _probe_es_typed_key_for_column("country", chunk) is None

    def test_probe_es_typed_key_empty_col(self):
        """验证 `测试 probe es typed key empty col` 场景的行为与断言结果保持一致。"""
        assert _probe_es_typed_key_for_column("", {"a_tks": "x"}) is None
        assert _probe_es_typed_key_for_column(None, {"a_tks": "x"}) is None


class TestResolveEsChunkFieldKey:
    """归类 `TestResolveEsChunkFieldKey` 相关的测试场景，便于集中阅读断言意图。"""
    def test_resolve_es_field_empty_fieldmap_uses_probe(self):
        """验证 `测试 resolve es field empty fieldmap 使用 probe` 场景的行为与断言结果保持一致。"""
        sample = {"country_tks": ["tok"]}
        tk, src = _resolve_es_chunk_field_key("country", {}, sample)
        assert tk == "country_tks"
        assert src == "probe"

    def test_resolve_es_field_fieldmap_priority(self):
        """验证 `测试 resolve es field fieldmap priority` 场景的行为与断言结果保持一致。"""
        fm = {"guojia_tks": "country"}
        sample = {"guojia_tks": ["x"], "country_tks": ["y"]}
        tk, src = _resolve_es_chunk_field_key("country", fm, sample)
        assert tk == "guojia_tks"
        assert src == "field_map"


class TestEsRawFieldKeyFromTyped:
    """归类 `TestEsRawFieldKeyFromTyped` 相关的测试场景，便于集中阅读断言意图。"""
    def test_es_raw_field_key_from_tks(self):
        """验证 `测试 es raw field key 从 tks` 场景的行为与断言结果保持一致。"""
        assert _es_raw_field_key_from_typed("country_tks") == "country_raw"

    def test_es_raw_field_key_from_non_tks(self):
        """验证 `测试 es raw field key 从 non tks` 场景的行为与断言结果保持一致。"""
        assert _es_raw_field_key_from_typed("country_dt") is None

    def test_es_raw_field_key_from_none(self):
        """验证 `测试 es raw field key 从 none` 场景的行为与断言结果保持一致。"""
        assert _es_raw_field_key_from_typed(None) is None


class TestEsFieldValueToDocMetadata:
    """归类 `TestEsFieldValueToDocMetadata` 相关的测试场景，便于集中阅读断言意图。"""
    def test_es_field_value_string(self):
        """验证 `测试 es field 值 字符串` 场景的行为与断言结果保持一致。"""
        assert _es_field_value_to_doc_metadata("Brazil", from_tks_fallback=False) == "Brazil"

    def test_es_field_value_list_joined(self):
        """验证 `测试 es field 值 列表 joined` 场景的行为与断言结果保持一致。"""
        assert _es_field_value_to_doc_metadata(["hello", "world"], from_tks_fallback=True) == "hello world"

    def test_es_field_value_empty(self):
        """验证 `测试 es field 值 empty` 场景的行为与断言结果保持一致。"""
        assert _es_field_value_to_doc_metadata(None, from_tks_fallback=True) is None
        assert _es_field_value_to_doc_metadata("", from_tks_fallback=True) is None
        assert _es_field_value_to_doc_metadata([], from_tks_fallback=True) is None


class TestMergeTableParserConfigFromKb:
    """归类 `TestMergeTableParserConfigFromKb` 相关的测试场景，便于集中阅读断言意图。"""
    def test_merge_table_parser_config_from_kb(self):
        """验证 `测试 merge table parser config 从 kb` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {"llm_id": "x"},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {"a": "metadata"},
                "table_column_names": ["a", "b"],
            },
        }
        merged = merge_table_parser_config_from_kb(task)
        assert merged["table_column_mode"] == "manual"
        assert merged["table_column_roles"] == {"a": "metadata"}
        assert merged["table_column_names"] == ["a", "b"]
        assert merged["llm_id"] == "x"

    def test_merge_table_parser_config_auto_default(self):
        """验证 `测试 merge table parser config auto 默认` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {"foo": 1},
            "kb_parser_config": {"llm_id": "abc"},
        }
        merged = merge_table_parser_config_from_kb(task)
        assert merged == {"foo": 1}  # 没有 table_* 从 不依赖 kb_parser_config


class TestTableParserStripDocMetadataKeys:
    """归类 `TestTableParserStripDocMetadataKeys` 相关的测试场景，便于集中阅读断言意图。"""
    def test_uses_table_column_names_when_present(self):
        """验证 `测试 使用 table column names when present` 场景的行为与断言结果保持一致。"""
        eff = {"table_column_names": ["Region", " SKU "]}
        assert table_parser_strip_doc_metadata_keys(eff) == frozenset({"Region", "SKU"})

    def test_falls_back_to_role_keys_when_no_names(self):
        """验证 `测试 falls back 到 role keys when 没有 names` 场景的行为与断言结果保持一致。"""
        eff = {"table_column_roles": {"x": "metadata", "y": "indexing"}}
        assert table_parser_strip_doc_metadata_keys(eff) == frozenset({"x", "y"})

    def test_empty_names_falls_back_to_roles(self):
        """验证 `测试 empty names falls back 到 roles` 场景的行为与断言结果保持一致。"""
        eff = {"table_column_names": [], "table_column_roles": {"only": "both"}}
        assert table_parser_strip_doc_metadata_keys(eff) == frozenset({"only"})
