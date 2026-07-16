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
本模块收集 `test/unit_test/rag/svr/test_table_metadata_aggregation.py` 的单元测试，围绕 `table metadata aggregation` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from rag.utils.table_es_metadata import aggregate_table_doc_metadata, merge_table_parser_config_from_kb


@pytest.fixture
def es_engine(monkeypatch):
    """执行 `es engine` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    monkeypatch.setattr("rag.utils.table_es_metadata.settings.DOC_ENGINE_INFINITY", False)
    monkeypatch.setattr("rag.utils.table_es_metadata.settings.DOC_ENGINE_OCEANBASE", False)


@pytest.fixture
def infinity_engine(monkeypatch):
    """执行 `infinity engine` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    monkeypatch.setattr("rag.utils.table_es_metadata.settings.DOC_ENGINE_INFINITY", True)
    monkeypatch.setattr("rag.utils.table_es_metadata.settings.DOC_ENGINE_OCEANBASE", False)


def _table_task(**kb_extra):
    """执行 `table task` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {
        "parser_id": "table",
        "parser_config": {},
        "kb_parser_config": {
            "table_column_mode": "manual",
            "table_column_roles": {"country": "metadata", "category": "metadata"},
            "table_column_names": ["country", "category"],
            "field_map": {
                "country_tks": "country",
                "category_tks": "category",
            },
            **kb_extra,
        },
    }


class TestAggregateTableManualDocMetadata:
    """归类 `TestAggregateTableManualDocMetadata` 相关的测试场景，便于集中阅读断言意图。"""
    def test_aggregate_manual_mode_happy_path(self, es_engine):
        """验证 `测试 aggregate manual mode happy 路径` 场景的行为与断言结果保持一致。"""
        task = _table_task()
        chunks = [
            {
                "country_raw": "Brazil",
                "category_raw": "Economy",
                "country_tks": "x",
                "category_tks": "y",
            },
            {
                "country_raw": "Turkey",
                "category_raw": "Disaster",
                "country_tks": "x",
                "category_tks": "y",
            },
            {
                "country_raw": "Brazil",
                "category_raw": "Economy",
                "country_tks": "x",
                "category_tks": "y",
            },
        ]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out["country"] == ["Brazil", "Turkey"]
        assert out["category"] == ["Economy", "Disaster"]

    def test_aggregate_auto_mode_returns_data(self, es_engine):
        """验证 `测试 aggregate auto mode 返回 数据` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "auto",
                "table_column_names": ["country"],
                "field_map": {"country_tks": "country"},
            },
        }
        chunks = [{"country_raw": "Brazil", "country_tks": "x"}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["Brazil"]}

    def test_aggregate_auto_mode_all_columns_both(self, es_engine):
        """验证 `测试 aggregate auto mode 全部 columns both` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "auto",
                "table_column_names": ["country", "category"],
                "field_map": {"country_tks": "country", "category_tks": "category"},
            },
        }
        chunks = [
            {"country_raw": "Brazil", "country_tks": "x", "category_raw": "Economy", "category_tks": "y"},
            {"country_raw": "Turkey", "country_tks": "x", "category_raw": "Disaster", "category_tks": "y"},
        ]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out["country"] == ["Brazil", "Turkey"]
        assert out["category"] == ["Economy", "Disaster"]

    def test_aggregate_no_mode_defaults_to_auto(self, es_engine):
        """验证 `测试 aggregate 没有 mode defaults 到 auto` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_names": ["country"],
                "field_map": {"country_tks": "country"},
            },
        }
        chunks = [{"country_raw": "Brazil", "country_tks": "x"}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["Brazil"]}

    def test_aggregate_no_mode_no_columns_returns_empty(self, es_engine):
        """验证 `测试 aggregate 没有 mode 没有 columns 返回 empty` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {},
        }
        assert aggregate_table_doc_metadata([{}], task) == {}

    def test_aggregate_no_metadata_columns(self, es_engine):
        """验证 `测试 aggregate 没有 metadata columns` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {"country": "indexing"},
                "table_column_names": ["country"],
            },
        }
        assert aggregate_table_doc_metadata([{"country_tks": "x"}], task) == {}

    def test_aggregate_prefers_raw_over_tks(self, es_engine):
        """验证 `测试 aggregate prefers raw over tks` 场景的行为与断言结果保持一致。"""
        task = _table_task()
        task["kb_parser_config"]["table_column_roles"] = {"country": "metadata"}
        task["kb_parser_config"]["table_column_names"] = ["country"]
        chunks = [{"country_raw": "Brazil", "country_tks": ["brazil"]}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["Brazil"]}

    def test_aggregate_tks_fallback(self, es_engine):
        """验证 `测试 aggregate tks 回退` 场景的行为与断言结果保持一致。"""
        task = _table_task()
        task["kb_parser_config"]["table_column_roles"] = {"country": "metadata"}
        task["kb_parser_config"]["table_column_names"] = ["country"]
        chunks = [{"country_tks": ["brazil"]}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["brazil"]}

    def test_aggregate_partial_roles_defaults_to_both(self, es_engine):
        """验证 `测试 aggregate partial roles defaults 到 both` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {"country": "indexing"},
                "table_column_names": ["country", "city"],
                "field_map": {"city_tks": "city"},
            },
        }
        chunks = [{"city_raw": "SP", "city_tks": "t", "country_tks": "x"}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"city": ["SP"]}
        assert "country" not in out

    def test_aggregate_empty_roles_all_columns_both(self, es_engine):
        """验证 `测试 aggregate empty roles 全部 columns both` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {},
                "table_column_names": ["country", "city"],
                "field_map": {"country_tks": "country", "city_tks": "city"},
            },
        }
        chunks = [
            {"country_raw": "BR", "city_raw": "SP", "country_tks": "x", "city_tks": "y"},
        ]
        out = aggregate_table_doc_metadata(chunks, task)
        assert "country" in out and "city" in out

    def test_aggregate_deduplicates_values(self, es_engine):
        """验证 `测试 aggregate deduplicates values` 场景的行为与断言结果保持一致。"""
        task = _table_task()
        task["kb_parser_config"]["table_column_roles"] = {"country": "metadata"}
        task["kb_parser_config"]["table_column_names"] = ["country"]
        chunks = [
            {"country_raw": "US", "country_tks": "x"},
            {"country_raw": "UK", "country_tks": "y"},
            {"country_raw": "US", "country_tks": "x"},
        ]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out["country"] == ["US", "UK"]

    def test_aggregate_kb_reload_field_map(self, es_engine, monkeypatch):
        """验证 `测试 aggregate kb reload field map` 场景的行为与断言结果保持一致。"""
        from unittest.mock import MagicMock

        class MockKBS:
            """提供 `MockKBS` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
            @staticmethod
            def get_by_id(kid):
                """执行 `get by id` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
                kb = MagicMock()
                kb.parser_config = {"field_map": {"country_tks": "country"}}
                return True, kb

        monkeypatch.setattr(
            "rag.utils.table_es_metadata._knowledgebase_service_cls",
            lambda: MockKBS,
        )

        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {"country": "metadata"},
                "table_column_names": ["country"],
            },
            "kb_id": "kb-1",
        }
        chunks = [{"country_raw": "X", "country_tks": "t"}]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["X"]}

    def test_merge_infinity_chunk_data(self, infinity_engine):
        """验证 `测试 merge infinity 分块 数据` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "table",
            "parser_config": {},
            "kb_parser_config": {
                "table_column_mode": "manual",
                "table_column_roles": {"country": "both"},
                "table_column_names": ["country"],
            },
        }
        chunks = [
            {"chunk_data": {"country": "US"}},
            {"chunk_data": {"country": "UK"}},
        ]
        out = aggregate_table_doc_metadata(chunks, task)
        assert out == {"country": ["US", "UK"]}


class TestMergeTableParserConfigFromKbExtra:
    """归类 `TestMergeTableParserConfigFromKbExtra` 相关的测试场景，便于集中阅读断言意图。"""

    def test_merge_preserves_parser_config_when_parser_not_table(self):
        """验证 `测试 merge preserves parser config when parser 不 table` 场景的行为与断言结果保持一致。"""
        task = {
            "parser_id": "naive",
            "parser_config": {"a": 1},
            "kb_parser_config": {"table_column_mode": "manual"},
        }
        assert merge_table_parser_config_from_kb(task) == {"a": 1}
