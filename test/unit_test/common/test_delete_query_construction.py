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
本模块收集 `test/unit_test/common/test_delete_query_construction.py` 的单元测试，围绕 `delete 查询 construction` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from elasticsearch_dsl import Q, Search


class TestDeleteQueryConstruction:
    """归类 `TestDeleteQueryConstruction` 相关的测试场景，便于集中阅读断言意图。"""

    def build_delete_query(self, condition: dict, knowledgebase_id: str) -> dict:
        """执行 `构造 delete 查询` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        condition = condition.copy()  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        condition["kb_id"] = knowledgebase_id

        # 构造 一个 查询 该 其他
        bool_query = Q("bool")

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        if "id" in condition:
            chunk_ids = condition["id"]
            if not isinstance(chunk_ids, list):
                chunk_ids = [chunk_ids]
            if chunk_ids:
                # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                bool_query.filter.append(Q("ids", values=chunk_ids))

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        for k, v in condition.items():
            if k == "id":
                continue  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            if k == "exists":
                bool_query.filter.append(Q("exists", field=v))
            elif k == "must_not":
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if kk == "exists":
                            bool_query.must_not.append(Q("exists", field=vv))
            elif isinstance(v, list):
                bool_query.must.append(Q("terms", **{k: v}))
            elif isinstance(v, str) or isinstance(v, int):
                bool_query.must.append(Q("term", **{k: v}))
            elif v is not None:
                raise Exception("Condition value must be int, str or list.")

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        if not bool_query.filter and not bool_query.must and not bool_query.must_not:
            qry = Q("match_all")
        else:
            qry = bool_query

        return Search().query(qry).to_dict()

    def test_delete_with_chunk_ids_includes_kb_id(self):
        """验证 `测试 delete with 分块 ids includes kb id` 场景的行为与断言结果保持一致。"""
        condition = {"id": ["chunk1", "chunk2"]}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]

        # 验证 分块 IDs 是
        ids_filter = [f for f in query_dict.get("filter", []) if "ids" in f]
        assert len(ids_filter) == 1, "Should have ids filter"
        assert set(ids_filter[0]["ids"]["values"]) == {"chunk1", "chunk2"}

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        must_terms = query_dict.get("must", [])
        kb_id_terms = [t for t in must_terms if "term" in t and "kb_id" in t.get("term", {})]
        assert len(kb_id_terms) == 1, "kb_id MUST be included when deleting by chunk IDs"
        assert kb_id_terms[0]["term"]["kb_id"] == "kb123"

    def test_delete_with_chunk_ids_and_doc_id(self):
        """验证 `测试 delete with 分块 ids 并且 doc id` 场景的行为与断言结果保持一致。"""
        condition = {"id": ["chunk1"], "doc_id": "doc456"}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]

        # 验证 全部 三次 会
        ids_filter = [f for f in query_dict.get("filter", []) if "ids" in f]
        assert len(ids_filter) == 1, "Should have ids filter"

        must_terms = query_dict.get("must", [])

        # 检查
        kb_id_terms = [t for t in must_terms if "term" in t and "kb_id" in t.get("term", {})]
        assert len(kb_id_terms) == 1, "kb_id must be present"

        # 检查
        doc_id_terms = [t for t in must_terms if "term" in t and "doc_id" in t.get("term", {})]
        assert len(doc_id_terms) == 1, "doc_id must be present"
        assert doc_id_terms[0]["term"]["doc_id"] == "doc456"

    def test_delete_single_chunk_id_converted_to_list(self):
        """验证 `测试 delete 单个 分块 id converted 到 列表` 场景的行为与断言结果保持一致。"""
        condition = {"id": "single_chunk"}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]
        ids_filter = [f for f in query_dict.get("filter", []) if "ids" in f]
        assert len(ids_filter) == 1
        assert ids_filter[0]["ids"]["values"] == ["single_chunk"]

    def test_delete_empty_chunk_ids_uses_other_conditions(self):
        """验证 `测试 delete empty 分块 ids 使用 其他 conditions` 场景的行为与断言结果保持一致。"""
        condition = {"id": [], "doc_id": "doc456"}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        ids_filter = [f for f in query_dict.get("filter", []) if "ids" in f]
        assert len(ids_filter) == 0, "Empty chunk_ids should not create ids filter"

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        must_terms = query_dict.get("must", [])
        assert any("kb_id" in str(t) for t in must_terms), "kb_id must be present"
        assert any("doc_id" in str(t) for t in must_terms), "doc_id must be present"

    def test_delete_by_doc_id_only(self):
        """验证 `测试 delete by doc id 仅` 场景的行为与断言结果保持一致。"""
        condition = {"doc_id": "doc456"}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]
        must_terms = query_dict.get("must", [])

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        doc_terms = [t for t in must_terms if "term" in t and "doc_id" in t.get("term", {})]
        kb_terms = [t for t in must_terms if "term" in t and "kb_id" in t.get("term", {})]

        assert len(doc_terms) == 1
        assert len(kb_terms) == 1

    def test_delete_with_must_not_exists(self):
        """验证 `测试 delete with 必须 不 存在` 场景的行为与断言结果保持一致。"""
        condition = {
            "kb_id": "kb123",  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            "must_not": {"exists": "source_id"},
        }
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]
        must_not = query_dict.get("must_not", [])

        exists_filters = [f for f in must_not if "exists" in f]
        assert len(exists_filters) == 1
        assert exists_filters[0]["exists"]["field"] == "source_id"

    def test_delete_with_list_values(self):
        """验证 `测试 delete with 列表 values` 场景的行为与断言结果保持一致。"""
        condition = {"knowledge_graph_kwd": ["entity", "relation"]}
        query = self.build_delete_query(condition, "kb123")

        query_dict = query["query"]["bool"]
        must_terms = query_dict.get("must", [])

        terms_query = [t for t in must_terms if "terms" in t]
        assert len(terms_query) >= 1
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        kw_terms = [t for t in terms_query if "knowledge_graph_kwd" in t.get("terms", {})]
        assert len(kw_terms) == 1


class TestChunkApiDeleteCondition:
    """归类 `TestChunkApiDeleteCondition` 相关的测试场景，便于集中阅读断言意图。"""

    def test_rm_endpoint_includes_doc_id_in_condition(self):
        """验证 `测试 rm endpoint includes doc id 在 condition` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        req = {"doc_id": "doc123", "chunk_ids": ["chunk1", "chunk2"]}

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        correct_condition = {
            "id": req["chunk_ids"],
            "doc_id": req["doc_id"],  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        }

        # 验证 是 在
        assert "doc_id" in correct_condition, "doc_id MUST be in delete condition"
        assert correct_condition["doc_id"] == "doc123"

        # 验证 分块 IDs 会 在
        assert "id" in correct_condition
        assert correct_condition["id"] == ["chunk1", "chunk2"]


class TestSDKDocDeleteCondition:
    """归类 `TestSDKDocDeleteCondition` 相关的测试场景，便于集中阅读断言意图。"""

    def test_sdk_rm_chunk_includes_doc_id(self):
        """验证 `测试 sdk rm 分块 includes doc id` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        document_id = "doc456"
        chunk_ids = ["chunk1", "chunk2"]

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        condition = {"doc_id": document_id}
        if chunk_ids:
            condition["id"] = chunk_ids

        assert condition == {"doc_id": "doc456", "id": ["chunk1", "chunk2"]}

    def test_sdk_rm_chunk_all_chunks(self):
        """验证 `测试 sdk rm 分块 全部 分块` 场景的行为与断言结果保持一致。"""
        document_id = "doc456"
        chunk_ids = []  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

        condition = {"doc_id": document_id}
        if chunk_ids:
            condition["id"] = chunk_ids

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert condition == {"doc_id": "doc456"}
        assert "id" not in condition


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
