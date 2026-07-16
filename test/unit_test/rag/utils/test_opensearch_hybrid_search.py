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
本模块收集 `test/unit_test/rag/utils/test_opensearch_hybrid_search.py` 的单元测试，围绕 `opensearch hybrid search` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest


# 中文学习注释：这里先做导入隔离或依赖打桩，避免测试拉起真实重依赖。
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
opensearchpy = pytest.importorskip("opensearchpy")


def _install_module(name: str, **attrs) -> types.ModuleType:
    """执行 `install 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for key, value in attrs.items():
        if not hasattr(mod, key):
            setattr(mod, key, value)
    return mod


def _install_module_stubs() -> None:
    """执行 `install 模块 stubs` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    _install_module(
        "common.settings",
        OS={"hosts": "stub", "username": "u", "password": "p"},
        ES={},
        DOC_ENGINE_INFINITY=False,
        DOC_ENGINE_OCEANBASE=False,
        DOC_ENGINE="opensearch",
        docStoreConn=None,
    )
    _install_module(
        "rag.nlp",
        is_english=lambda *_args, **_kwargs: False,
        rag_tokenizer=MagicMock(),
    )


_install_module_stubs()

from common.doc_store.doc_store_base import (  # noqa: E402
    FusionExpr,
    MatchDenseExpr,
    MatchTextExpr,
)


def _resolve_os_connection_class():
    """执行 `resolve os connection class` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    from rag.utils import opensearch_conn

    candidate = opensearch_conn.OSConnection
    if isinstance(candidate, type):
        return candidate
    closure = getattr(candidate, "__closure__", None) or ()
    for cell in closure:
        contents = cell.cell_contents
        if isinstance(contents, type):
            return contents
    raise RuntimeError("Could not locate the OSConnection class in module scope")


def _make_os_connection(hybrid_search_enabled: bool = True):
    """构造 `make os connection` 所需的测试数据或替身对象，便于复用场景搭建。"""
    cls = _resolve_os_connection_class()
    conn = cls.__new__(cls)
    conn.os = MagicMock()
    conn.os.search.return_value = {
        "hits": {"total": {"value": 0}, "hits": []},
        "timed_out": False,
    }
    conn.info = {"version": {"number": "2.18.0"}}
    conn.hybrid_search_enabled = hybrid_search_enabled
    conn._hybrid_pipeline = "ragflow_hybrid_pipeline"
    return conn


def _text_expr():
    """执行 `文本 expr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return MatchTextExpr(fields=["content_ltks"], matching_text="what is kubernetes", topn=10, extra_options={})


def _dense_expr():
    """执行 `dense expr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return MatchDenseExpr(
        vector_column_name="q_1024_vec",
        embedding_data=[0.1] * 8,
        embedding_data_type="float",
        distance_type="cosine",
        topn=5,
        extra_options={"similarity": 0.0},
    )


def _fusion_expr():
    """执行 `fusion expr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return FusionExpr(method="weighted_sum", topn=5, fusion_params={"weights": "0.5,0.5"})


def _call_search(conn, match_expressions):
    """执行 `调用 search` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    conn.search(
        select_fields=["content_ltks"],
        highlight_fields=[],
        condition={},
        match_expressions=match_expressions,
        order_by=None,
        offset=0,
        limit=10,
        index_names=["idx1"],
        knowledgebase_ids=["kb1"],
    )
    call = conn.os.search.call_args
    return call.kwargs.get("body"), call.kwargs.get("params")


class TestHybridSearchDSL:
    """归类 `TestHybridSearchDSL` 相关的测试场景，便于集中阅读断言意图。"""
    def test_hybrid_query_structure(self):
        """验证 `测试 hybrid 查询 structure` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        body, _ = _call_search(conn, [_text_expr(), _dense_expr(), _fusion_expr()])

        assert "hybrid" in body["query"], "hybrid query not present"
        queries = body["query"]["hybrid"]["queries"]
        assert len(queries) == 2, "hybrid must have exactly two sub-queries"
        keyword_q, knn_q = queries
        assert "bool" in keyword_q, "first hybrid leg must be the keyword bool query"
        assert "knn" in knn_q, "second hybrid leg must be the knn query"

    def test_hybrid_passes_search_pipeline_param(self):
        """验证 `测试 hybrid passes search pipeline param` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        _, params = _call_search(conn, [_text_expr(), _dense_expr(), _fusion_expr()])

        assert params is not None, "search_pipeline params must be passed for hybrid search"
        assert params.get("search_pipeline") == "ragflow_hybrid_pipeline"

    def test_knn_only_query_structure(self):
        """验证 `测试 knn 仅 查询 structure` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        body, params = _call_search(conn, [_dense_expr()])

        assert "knn" in body["query"], "knn-only search must use a knn query"
        assert "hybrid" not in body["query"], "knn-only must not be hybrid"
        assert params is None, "knn-only must not pass a search_pipeline"

    def test_text_only_query_structure(self):
        """验证 `测试 文本 仅 查询 structure` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        body, params = _call_search(conn, [_text_expr()])

        assert "knn" not in body.get("query", {}), "text-only must not use knn"
        assert "hybrid" not in body.get("query", {}), "text-only must not use hybrid"
        assert params is None, "text-only must not pass a search_pipeline"

    def test_knn_filter_excludes_text_must_clause(self):
        """验证 `测试 knn filter excludes 文本 必须 clause` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        body, _ = _call_search(conn, [_text_expr(), _dense_expr(), _fusion_expr()])

        knn_clause = body["query"]["hybrid"]["queries"][1]["knn"]
        vec_params = next(iter(knn_clause.values()))
        knn_filter = vec_params.get("filter", {})
        assert "query_string" not in str(knn_filter), "knn filter must not include the text query_string clause"

    def test_falls_back_to_knn_when_pipeline_unavailable(self):
        """验证 `测试 falls back 到 knn when pipeline unavailable` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection(hybrid_search_enabled=False)
        body, params = _call_search(conn, [_text_expr(), _dense_expr(), _fusion_expr()])

        assert "hybrid" not in body["query"], "must not build a hybrid query without a pipeline"
        assert "knn" in body["query"], "must fall back to a pure knn query"
        assert params is None, "must not reference a search_pipeline when disabled"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
