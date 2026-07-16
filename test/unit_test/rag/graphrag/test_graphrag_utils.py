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
本模块收集 `test/unit_test/rag/graphrag/test_graphrag_utils.py` 的单元测试，围绕 `graphrag utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import json
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

import rag.graphrag.utils as graphrag_utils
from rag.graphrag.utils import (
    GRAPH_FIELD_SEP,
    GraphChange,
    clean_str,
    compute_args_hash,
    dict_has_keys_with_types,
    flat_uniq_list,
    get_from_to,
    graph_merge,
    handle_single_entity_extraction,
    handle_single_relationship_extraction,
    is_continuous_subsequence,
    is_float_regex,
    merge_tuples,
    n_neighbor,
    pack_user_ass_to_openai_messages,
    perform_variable_replacements,
    split_string_by_multi_markers,
    tidy_graph,
)


class TestCleanStr:
    """归类 `TestCleanStr` 相关的测试场景，便于集中阅读断言意图。"""

    def test_basic_string(self):
        """验证 `测试 basic 字符串` 场景的行为与断言结果保持一致。"""
        assert clean_str("hello world") == "hello world"

    def test_strips_whitespace(self):
        """验证 `测试 strips whitespace` 场景的行为与断言结果保持一致。"""
        assert clean_str("  hello  ") == "hello"

    def test_removes_html_escapes(self):
        """验证 `测试 removes html escapes` 场景的行为与断言结果保持一致。"""
        assert clean_str("&amp; &lt; &gt;") == "& < >"

    def test_removes_control_characters(self):
        """验证 `测试 removes control 字符` 场景的行为与断言结果保持一致。"""
        assert clean_str("hello\x00world") == "helloworld"
        assert clean_str("test\x1f") == "test"
        assert clean_str("\x7fdata") == "data"

    def test_removes_double_quotes(self):
        """验证 `测试 removes double quotes` 场景的行为与断言结果保持一致。"""
        assert clean_str('"quoted"') == "quoted"

    def test_non_string_passthrough(self):
        """验证 `测试 non 字符串 passthrough` 场景的行为与断言结果保持一致。"""
        assert clean_str(123) == 123
        assert clean_str(None) is None
        assert clean_str([1, 2]) == [1, 2]

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert clean_str("") == ""

    def test_combined_html_and_control(self):
        """验证 `测试 combined html 并且 control` 场景的行为与断言结果保持一致。"""
        assert clean_str("  &amp;\x00test\x1f  ") == "&test"


class TestDictHasKeysWithTypes:
    """归类 `TestDictHasKeysWithTypes` 相关的测试场景，便于集中阅读断言意图。"""

    def test_matching_keys_and_types(self):
        """验证 `测试 matching keys 并且 types` 场景的行为与断言结果保持一致。"""
        data = {"name": "Alice", "age": 30}
        assert dict_has_keys_with_types(data, [("name", str), ("age", int)]) is True

    def test_missing_key(self):
        """验证 `测试 missing key` 场景的行为与断言结果保持一致。"""
        data = {"name": "Alice"}
        assert dict_has_keys_with_types(data, [("name", str), ("age", int)]) is False

    def test_wrong_type(self):
        """验证 `测试 错误 类型` 场景的行为与断言结果保持一致。"""
        data = {"name": "Alice", "age": "thirty"}
        assert dict_has_keys_with_types(data, [("name", str), ("age", int)]) is False

    def test_empty_expected_fields(self):
        """验证 `测试 empty expected fields` 场景的行为与断言结果保持一致。"""
        assert dict_has_keys_with_types({"a": 1}, []) is True

    def test_empty_data(self):
        """验证 `测试 empty 数据` 场景的行为与断言结果保持一致。"""
        assert dict_has_keys_with_types({}, [("key", str)]) is False

    def test_subclass_type_match(self):
        """验证 `测试 subclass 类型 match` 场景的行为与断言结果保持一致。"""
        assert dict_has_keys_with_types({"val": True}, [("val", int)]) is True


class TestPerformVariableReplacements:
    """归类 `TestPerformVariableReplacements` 相关的测试场景，便于集中阅读断言意图。"""

    def test_simple_replacement(self):
        """验证 `测试 simple replacement` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements("Hello {name}!", variables={"name": "World"})
        assert result == "Hello World!"

    def test_multiple_replacements(self):
        """验证 `测试 multiple replacements` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements(
            "{greeting} {name}!",
            variables={"greeting": "Hi", "name": "Alice"},
        )
        assert result == "Hi Alice!"

    def test_no_variables(self):
        """验证 `测试 没有 variables` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements("No vars here")
        assert result == "No vars here"

    def test_empty_variables_dict(self):
        """验证 `测试 empty variables dict` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements("{keep}", variables={})
        assert result == "{keep}"

    def test_history_system_message_replacement(self):
        """验证 `测试 history 系统 message replacement` 场景的行为与断言结果保持一致。"""
        history = [
            {"role": "system", "content": "You are {role}"},
            {"role": "user", "content": "Hello {role}"},
        ]
        perform_variable_replacements("input", history=history, variables={"role": "assistant"})
        assert history[0]["content"] == "You are assistant"
        assert history[1]["content"] == "Hello {role}"

    def test_none_defaults(self):
        """验证 `测试 none defaults` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements("text")
        assert result == "text"

    def test_non_string_variable_value(self):
        """验证 `测试 non 字符串 variable 值` 场景的行为与断言结果保持一致。"""
        result = perform_variable_replacements("count: {n}", variables={"n": 42})
        assert result == "count: 42"


class TestGetFromTo:
    """归类 `TestGetFromTo` 相关的测试场景，便于集中阅读断言意图。"""

    def test_ordered_pair(self):
        """验证 `测试 ordered pair` 场景的行为与断言结果保持一致。"""
        assert get_from_to("A", "B") == ("A", "B")

    def test_reversed_pair(self):
        """验证 `测试 reversed pair` 场景的行为与断言结果保持一致。"""
        assert get_from_to("B", "A") == ("A", "B")

    def test_equal_values(self):
        """验证 `测试 equal values` 场景的行为与断言结果保持一致。"""
        assert get_from_to("X", "X") == ("X", "X")

    def test_numeric_strings(self):
        """验证 `测试 numeric strings` 场景的行为与断言结果保持一致。"""
        assert get_from_to("2", "1") == ("1", "2")


class TestComputeArgsHash:
    """归类 `TestComputeArgsHash` 相关的测试场景，便于集中阅读断言意图。"""

    def test_deterministic(self):
        """验证 `测试 稳定可复现` 场景的行为与断言结果保持一致。"""
        h1 = compute_args_hash("a", "b", "c")
        h2 = compute_args_hash("a", "b", "c")
        assert h1 == h2

    def test_different_args_different_hash(self):
        """验证 `测试 different args different hash` 场景的行为与断言结果保持一致。"""
        h1 = compute_args_hash("a", "b")
        h2 = compute_args_hash("a", "c")
        assert h1 != h2

    def test_returns_hex_string(self):
        """验证 `测试 返回 hex 字符串` 场景的行为与断言结果保持一致。"""
        result = compute_args_hash("test")
        assert isinstance(result, str)
        assert len(result) == 32
        int(result, 16)

    def test_empty_args(self):
        """验证 `测试 empty args` 场景的行为与断言结果保持一致。"""
        result = compute_args_hash()
        assert isinstance(result, str)


class TestIsFloatRegex:
    """归类 `TestIsFloatRegex` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.parametrize(
        "value",
        ["1.0", "0.5", "100", "-3.14", "+2.7", ".5", "0"],
    )
    def test_valid_floats(self, value):
        """验证 `测试 valid floats` 场景的行为与断言结果保持一致。"""
        assert is_float_regex(value)

    @pytest.mark.parametrize(
        "value",
        ["abc", "", "1.2.3", "1e10", "inf", "NaN", " 1.0", "1.0 "],
    )
    def test_invalid_floats(self, value):
        """验证 `测试 invalid floats` 场景的行为与断言结果保持一致。"""
        assert not is_float_regex(value)


class TestGraphChange:
    """归类 `TestGraphChange` 相关的测试场景，便于集中阅读断言意图。"""

    def test_default_empty_sets(self):
        """验证 `测试 默认 empty sets` 场景的行为与断言结果保持一致。"""
        change = GraphChange()
        assert change.removed_nodes == set()
        assert change.added_updated_nodes == set()
        assert change.removed_edges == set()
        assert change.added_updated_edges == set()

    def test_mutable_default_independence(self):
        """验证 `测试 mutable 默认 independence` 场景的行为与断言结果保持一致。"""
        c1 = GraphChange()
        c2 = GraphChange()
        c1.removed_nodes.add("A")
        assert "A" not in c2.removed_nodes


class TestHandleSingleEntityExtraction:
    """归类 `TestHandleSingleEntityExtraction` 相关的测试场景，便于集中阅读断言意图。"""

    def test_valid_entity(self):
        """验证 `测试 valid entity` 场景的行为与断言结果保持一致。"""
        attrs = ['"entity"', "Alice", "Person", "A character"]
        result = handle_single_entity_extraction(attrs, "chunk1")
        assert result is not None
        assert result["entity_name"] == "ALICE"
        assert result["entity_type"] == "PERSON"
        assert result["description"] == "A character"
        assert result["source_id"] == "chunk1"

    def test_not_entity_type(self):
        """验证 `测试 不 entity 类型` 场景的行为与断言结果保持一致。"""
        attrs = ['"relationship"', "A", "B", "desc"]
        assert handle_single_entity_extraction(attrs, "c1") is None

    def test_too_few_attributes(self):
        """验证 `测试 too few attributes` 场景的行为与断言结果保持一致。"""
        attrs = ['"entity"', "name", "type"]
        assert handle_single_entity_extraction(attrs, "c1") is None

    def test_empty_entity_name(self):
        """验证 `测试 empty entity name` 场景的行为与断言结果保持一致。"""
        attrs = ['"entity"', '""', "Type", "Desc"]
        assert handle_single_entity_extraction(attrs, "c1") is None

    def test_entity_name_uppercased(self):
        """验证 `测试 entity name uppercased` 场景的行为与断言结果保持一致。"""
        attrs = ['"entity"', "alice", "person", "desc"]
        result = handle_single_entity_extraction(attrs, "c1")
        assert result["entity_name"] == "ALICE"
        assert result["entity_type"] == "PERSON"


class TestHandleSingleRelationshipExtraction:
    """归类 `TestHandleSingleRelationshipExtraction` 相关的测试场景，便于集中阅读断言意图。"""

    def test_valid_relationship(self):
        """验证 `测试 valid relationship` 场景的行为与断言结果保持一致。"""
        attrs = ['"relationship"', "Alice", "Bob", "friends with", "friendship", "2.0"]
        result = handle_single_relationship_extraction(attrs, "chunk1")
        assert result is not None
        assert result["src_id"] == "ALICE"
        assert result["tgt_id"] == "BOB"
        assert result["weight"] == 2.0
        assert result["description"] == "friends with"
        assert result["keywords"] == "friendship"
        assert result["source_id"] == "chunk1"
        assert "created_at" in result["metadata"]

    def test_not_relationship_type(self):
        """验证 `测试 不 relationship 类型` 场景的行为与断言结果保持一致。"""
        attrs = ['"entity"', "A", "B", "desc", "kw"]
        assert handle_single_relationship_extraction(attrs, "c1") is None

    def test_too_few_attributes(self):
        """验证 `测试 too few attributes` 场景的行为与断言结果保持一致。"""
        attrs = ['"relationship"', "A", "B", "desc"]
        assert handle_single_relationship_extraction(attrs, "c1") is None

    def test_non_float_weight_defaults_to_one(self):
        """验证 `测试 non float weight defaults 到 一次` 场景的行为与断言结果保持一致。"""
        attrs = ['"relationship"', "A", "B", "desc", "kw", "not_a_number"]
        result = handle_single_relationship_extraction(attrs, "c1")
        assert result["weight"] == 1.0

    def test_source_target_sorted(self):
        """验证 `测试 source target sorted` 场景的行为与断言结果保持一致。"""
        attrs = ['"relationship"', "Zebra", "Apple", "desc", "kw", "1.0"]
        result = handle_single_relationship_extraction(attrs, "c1")
        assert result["src_id"] == "APPLE"
        assert result["tgt_id"] == "ZEBRA"


class TestPackUserAssToOpenaiMessages:
    """归类 `TestPackUserAssToOpenaiMessages` 相关的测试场景，便于集中阅读断言意图。"""

    def test_single_message(self):
        """验证 `测试 单个 message` 场景的行为与断言结果保持一致。"""
        result = pack_user_ass_to_openai_messages("hello")
        assert result == [{"role": "user", "content": "hello"}]

    def test_alternating_roles(self):
        """验证 `测试 alternating roles` 场景的行为与断言结果保持一致。"""
        result = pack_user_ass_to_openai_messages("q1", "a1", "q2")
        assert result == [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]

    def test_empty(self):
        """验证 `测试 empty` 场景的行为与断言结果保持一致。"""
        result = pack_user_ass_to_openai_messages()
        assert result == []


class TestSplitStringByMultiMarkers:
    """归类 `TestSplitStringByMultiMarkers` 相关的测试场景，便于集中阅读断言意图。"""

    def test_single_marker(self):
        """验证 `测试 单个 marker` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("a|b|c", ["|"])
        assert result == ["a", "b", "c"]

    def test_multiple_markers(self):
        """验证 `测试 multiple markers` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("a|b;c", ["|", ";"])
        assert result == ["a", "b", "c"]

    def test_no_markers(self):
        """验证 `测试 没有 markers` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("abc", [])
        assert result == ["abc"]

    def test_strips_whitespace(self):
        """验证 `测试 strips whitespace` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("a | b | c", ["|"])
        assert result == ["a", "b", "c"]

    def test_empty_segments_removed(self):
        """验证 `测试 empty segments removed` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("a||b", ["|"])
        assert result == ["a", "b"]

    def test_regex_special_chars_escaped(self):
        """验证 `测试 regex special chars escaped` 场景的行为与断言结果保持一致。"""
        result = split_string_by_multi_markers("a.b.c", ["."])
        assert result == ["a", "b", "c"]


class TestGraphMerge:
    """归类 `TestGraphMerge` 相关的测试场景，便于集中阅读断言意图。"""

    def _make_node(self, description="desc", source_id=None):
        """构造 `make node` 所需的测试数据或替身对象，便于复用场景搭建。"""
        return {"description": description, "source_id": source_id or ["s1"]}

    def _make_edge(self, weight=1.0, description="edge", keywords=None, source_id=None):
        """构造 `make edge` 所需的测试数据或替身对象，便于复用场景搭建。"""
        return {
            "weight": weight,
            "description": description,
            "keywords": keywords or [],
            "source_id": source_id or ["s1"],
        }

    def test_merge_disjoint_graphs(self):
        """验证 `测试 merge disjoint graphs` 场景的行为与断言结果保持一致。"""
        g1 = nx.Graph()
        g1.add_node("A", **self._make_node("A desc"))
        g1.graph["source_id"] = ["doc1"]

        g2 = nx.Graph()
        g2.add_node("B", **self._make_node("B desc"))
        g2.graph["source_id"] = ["doc2"]

        change = GraphChange()
        result = graph_merge(g1, g2, change)

        assert result.has_node("A")
        assert result.has_node("B")
        assert "B" in change.added_updated_nodes
        assert result.graph["source_id"] == ["doc1", "doc2"]

    def test_merge_overlapping_nodes(self):
        """验证 `测试 merge overlapping nodes` 场景的行为与断言结果保持一致。"""
        g1 = nx.Graph()
        g1.add_node("A", description="first", source_id=["s1"])
        g1.graph["source_id"] = ["doc1"]

        g2 = nx.Graph()
        g2.add_node("A", description="second", source_id=["s2"])
        g2.graph["source_id"] = ["doc2"]

        change = GraphChange()
        graph_merge(g1, g2, change)

        assert f"first{GRAPH_FIELD_SEP}second" == g1.nodes["A"]["description"]
        assert g1.nodes["A"]["source_id"] == ["s1", "s2"]

    def test_merge_overlapping_edges(self):
        """验证 `测试 merge overlapping edges` 场景的行为与断言结果保持一致。"""
        g1 = nx.Graph()
        g1.add_node("A", **self._make_node())
        g1.add_node("B", **self._make_node())
        g1.add_edge("A", "B", **self._make_edge(weight=1.0, description="e1", keywords=["k1"], source_id=["s1"]))
        g1.graph["source_id"] = ["doc1"]

        g2 = nx.Graph()
        g2.add_node("A", **self._make_node())
        g2.add_node("B", **self._make_node())
        g2.add_edge("A", "B", **self._make_edge(weight=2.0, description="e2", keywords=["k2"], source_id=["s2"]))
        g2.graph["source_id"] = ["doc2"]

        change = GraphChange()
        graph_merge(g1, g2, change)

        edge = g1.get_edge_data("A", "B")
        assert edge["weight"] == 3.0
        assert f"e1{GRAPH_FIELD_SEP}e2" == edge["description"]
        assert edge["keywords"] == ["k1", "k2"]
        assert edge["source_id"] == ["s1", "s2"]

    def test_merge_tracks_changes(self):
        """验证 `测试 merge tracks changes` 场景的行为与断言结果保持一致。"""
        g1 = nx.Graph()
        g1.graph["source_id"] = []

        g2 = nx.Graph()
        g2.add_node("X", **self._make_node())
        g2.add_node("Y", **self._make_node())
        g2.add_edge("X", "Y", **self._make_edge())
        g2.graph["source_id"] = ["doc1"]

        change = GraphChange()
        graph_merge(g1, g2, change)

        assert {"X", "Y"} == change.added_updated_nodes
        assert {("X", "Y")} == change.added_updated_edges

    def test_merge_sets_rank(self):
        """验证 `测试 merge sets rank` 场景的行为与断言结果保持一致。"""
        g1 = nx.Graph()
        g1.graph["source_id"] = []

        g2 = nx.Graph()
        g2.add_node("A", **self._make_node())
        g2.add_node("B", **self._make_node())
        g2.add_edge("A", "B", **self._make_edge())
        g2.graph["source_id"] = ["doc1"]

        change = GraphChange()
        graph_merge(g1, g2, change)

        assert g1.nodes["A"]["rank"] == 1
        assert g1.nodes["B"]["rank"] == 1


class TestTidyGraph:
    """归类 `TestTidyGraph` 相关的测试场景，便于集中阅读断言意图。"""

    def test_removes_nodes_missing_attributes(self):
        """验证 `测试 removes nodes missing attributes` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("good", description="d", source_id="s")
        g.add_node("bad")
        messages = []
        tidy_graph(g, lambda msg: messages.append(msg))
        assert g.has_node("good")
        assert not g.has_node("bad")
        assert len(messages) == 1

    def test_removes_edges_missing_attributes(self):
        """验证 `测试 removes edges missing attributes` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("A", description="d", source_id="s")
        g.add_node("B", description="d", source_id="s")
        g.add_edge("A", "B")
        messages = []
        tidy_graph(g, lambda msg: messages.append(msg))
        assert not g.has_edge("A", "B")

    def test_adds_keywords_to_edges_without_it(self):
        """验证 `测试 adds keywords 到 edges 不依赖 它` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("A", description="d", source_id="s")
        g.add_node("B", description="d", source_id="s")
        g.add_edge("A", "B", description="d", source_id="s")
        tidy_graph(g, None)
        assert g.edges["A", "B"]["keywords"] == []

    def test_skip_attribute_check(self):
        """验证 `测试 skip attribute 检查` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("no_attrs")
        g.add_edge("no_attrs", "no_attrs")
        tidy_graph(g, None, check_attribute=False)
        assert g.has_node("no_attrs")

    def test_none_callback_no_error(self):
        """验证 `测试 none callback 没有 错误` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("bad")
        tidy_graph(g, None)
        assert not g.has_node("bad")


class TestIsContinuousSubsequence:
    """归类 `TestIsContinuousSubsequence` 相关的测试场景，便于集中阅读断言意图。"""

    def test_basic_match(self):
        """验证 `测试 basic match` 场景的行为与断言结果保持一致。"""
        assert is_continuous_subsequence(("A", "B"), ("A", "B", "C")) is True

    def test_no_match(self):
        """验证 `测试 没有 match` 场景的行为与断言结果保持一致。"""
        assert is_continuous_subsequence(("A", "C"), ("A", "B", "C")) is False

    def test_at_end(self):
        """验证 `测试 at end` 场景的行为与断言结果保持一致。"""
        assert is_continuous_subsequence(("B", "C"), ("A", "B", "C")) is True

    def test_single_element_sequence(self):
        """验证 `测试 单个 element sequence` 场景的行为与断言结果保持一致。"""
        assert is_continuous_subsequence(("A", "B"), ("A",)) is False


class TestMergeTuples:
    """归类 `TestMergeTuples` 相关的测试场景，便于集中阅读断言意图。"""

    def test_basic_merge(self):
        """验证 `测试 basic merge` 场景的行为与断言结果保持一致。"""
        list1 = [("A", "B")]
        list2 = [("B", "C")]
        result = merge_tuples(list1, list2)
        assert ("A", "B", "C") in result

    def test_no_merge_possible(self):
        """验证 `测试 没有 merge possible` 场景的行为与断言结果保持一致。"""
        list1 = [("A", "B")]
        list2 = [("C", "D")]
        result = merge_tuples(list1, list2)
        assert ("A", "B") in result

    def test_self_loop_kept(self):
        """验证 `测试 self loop 保持` 场景的行为与断言结果保持一致。"""
        list1 = [("A", "B", "A")]
        list2 = []
        result = merge_tuples(list1, list2)
        assert ("A", "B", "A") in result

    def test_empty_lists(self):
        """验证 `测试 empty lists` 场景的行为与断言结果保持一致。"""
        assert merge_tuples([], []) == []


@pytest.mark.p1
class TestNNeighbor:
    """归类 `TestNNeighbor` 相关的测试场景，便于集中阅读断言意图。"""

    def _line_graph(self):
        # 一个 1 B 2 C 3 D
        """执行 `line graph` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        g = nx.Graph()
        g.add_edge("A", "B", weight=1)
        g.add_edge("B", "C", weight=2)
        g.add_edge("C", "D", weight=3)
        return g

    def test_isolated_node_returns_empty(self):
        """验证 `测试 隔离 node 返回 empty` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_node("A")
        assert n_neighbor(g, "A") == []

    def test_result_shape(self):
        """验证 `测试 result 形状` 场景的行为与断言结果保持一致。"""
        nbrs = n_neighbor(self._line_graph(), "A")
        assert isinstance(nbrs, list)
        for nbr in nbrs:
            assert set(nbr.keys()) == {"path", "weights"}
            assert len(nbr["weights"]) == len(nbr["path"]) - 1

    def test_two_hop_paths_and_weights(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """验证 `测试 两个 hop 路径 并且 weights` 场景的行为与断言结果保持一致。"""
        nbrs = n_neighbor(self._line_graph(), "A", n_hop=2)
        paths = {tuple(n["path"]): n["weights"] for n in nbrs}
        assert ("A", "B", "C") in paths
        assert paths[("A", "B", "C")] == [1, 2]

    def test_one_hop_only(self):
        """验证 `测试 一次 hop 仅` 场景的行为与断言结果保持一致。"""
        nbrs = n_neighbor(self._line_graph(), "A", n_hop=1)
        paths = {tuple(n["path"]) for n in nbrs}
        assert paths == {("A", "B")}

    def test_missing_weight_defaults_to_zero(self):
        """验证 `测试 missing weight defaults 到 zero` 场景的行为与断言结果保持一致。"""
        g = nx.Graph()
        g.add_edge("A", "B")  # 没有
        nbrs = n_neighbor(g, "A", n_hop=1)
        assert nbrs[0]["weights"] == [0]

    def test_weight_lookup_is_direction_agnostic(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 必须 仍然 无论 的
        """验证 `测试 weight lookup 是 direction agnostic` 场景的行为与断言结果保持一致。"""
        nbrs = n_neighbor(self._line_graph(), "D", n_hop=1)
        assert nbrs[0]["path"][0] == "D"
        assert nbrs[0]["weights"] == [3]


@pytest.mark.p1
class TestGraphNodeToChunk:
    """归类 `TestGraphNodeToChunk` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.fixture
    def fake_embd(self, monkeypatch):
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        """提供 `伪造 embd` 的测试替身逻辑，减少外部依赖干扰。"""
        monkeypatch.setattr(graphrag_utils, "get_embed_cache", lambda *_a, **_k: np.array([0.1, 0.2, 0.3]))
        return graphrag_utils

    @pytest.mark.asyncio
    async def test_writes_rank_flt_from_pagerank(self, fake_embd):
        """验证 `测试 writes rank flt 从 pagerank` 场景的行为与断言结果保持一致。"""
        chunks = []
        meta = {"entity_type": "PERSON", "description": "desc", "source_id": ["s1"], "pagerank": 0.42}
        await fake_embd.graph_node_to_chunk("kb1", SimpleNamespace(llm_name="m"), "ALICE", meta, chunks)
        assert len(chunks) == 1
        assert chunks[0]["rank_flt"] == pytest.approx(0.42)

    @pytest.mark.asyncio
    async def test_rank_flt_defaults_to_zero_without_pagerank(self, fake_embd):
        """验证 `测试 rank flt defaults 到 zero 不依赖 pagerank` 场景的行为与断言结果保持一致。"""
        chunks = []
        meta = {"entity_type": "PERSON", "description": "desc", "source_id": ["s1"]}
        await fake_embd.graph_node_to_chunk("kb1", SimpleNamespace(llm_name="m"), "ALICE", meta, chunks)
        assert chunks[0]["rank_flt"] == 0.0

    @pytest.mark.asyncio
    async def test_writes_n_hop_with_weight(self, fake_embd):
        """验证 `测试 writes n hop with weight` 场景的行为与断言结果保持一致。"""
        chunks = []
        meta = {"entity_type": "PERSON", "description": "desc", "source_id": ["s1"], "pagerank": 0.1}
        nhop = [{"path": ("ALICE", "BOB"), "weights": [3]}]
        await fake_embd.graph_node_to_chunk("kb1", SimpleNamespace(llm_name="m"), "ALICE", meta, chunks, nhop)
        stored = json.loads(chunks[0]["n_hop_with_weight"])
        assert stored == [{"path": ["ALICE", "BOB"], "weights": [3]}]

    @pytest.mark.asyncio
    async def test_n_hop_defaults_to_empty_list(self, fake_embd):
        """验证 `测试 n hop defaults 到 empty 列表` 场景的行为与断言结果保持一致。"""
        chunks = []
        meta = {"entity_type": "PERSON", "description": "desc", "source_id": ["s1"]}
        await fake_embd.graph_node_to_chunk("kb1", SimpleNamespace(llm_name="m"), "ALICE", meta, chunks)
        assert json.loads(chunks[0]["n_hop_with_weight"]) == []


class TestFlatUniqList:
    """归类 `TestFlatUniqList` 相关的测试场景，便于集中阅读断言意图。"""

    def test_flat_lists(self):
        """验证 `测试 flat lists` 场景的行为与断言结果保持一致。"""
        arr = [{"k": [1, 2]}, {"k": [2, 3]}]
        result = flat_uniq_list(arr, "k")
        assert set(result) == {1, 2, 3}

    def test_scalar_values(self):
        """验证 `测试 scalar values` 场景的行为与断言结果保持一致。"""
        arr = [{"k": "a"}, {"k": "b"}, {"k": "a"}]
        result = flat_uniq_list(arr, "k")
        assert set(result) == {"a", "b"}

    def test_empty_list(self):
        """验证 `测试 empty 列表` 场景的行为与断言结果保持一致。"""
        assert flat_uniq_list([], "k") == []

    def test_mixed_list_and_scalar(self):
        """验证 `测试 mixed 列表 并且 scalar` 场景的行为与断言结果保持一致。"""
        arr = [{"k": [1, 2]}, {"k": 3}]
        result = flat_uniq_list(arr, "k")
        assert set(result) == {1, 2, 3}
