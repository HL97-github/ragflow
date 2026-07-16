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
本模块收集 `test/unit_test/rag/graphrag/test_merge_graph_nodes.py` 的单元测试，围绕 `merge graph nodes` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
from types import SimpleNamespace

import networkx as nx
import pytest

from rag.graphrag.general.extractor import Extractor
from rag.graphrag.utils import GraphChange


def _stub_extractor() -> Extractor:
    """执行 `桩对象 extractor` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    llm = SimpleNamespace(llm_name="test-llm", max_length=4096)
    ext = Extractor.__new__(Extractor)
    ext._llm = llm
    ext._language = "English"

    async def _summary(_name, desc, task_id=""):
        """异步执行 `summary` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return desc

    ext._handle_entity_relation_summary = _summary  # type: ignore[assignment]
    return ext


def _make_node(graph: nx.Graph, name: str) -> None:
    """构造 `make node` 所需的测试数据或替身对象，便于复用场景搭建。"""
    graph.add_node(
        name,
        description=f"desc-{name}",
        source_id=[name],
        entity_type="person",
    )


def _make_edge(graph: nx.Graph, src: str, tgt: str) -> None:
    """构造 `make edge` 所需的测试数据或替身对象，便于复用场景搭建。"""
    graph.add_edge(
        src,
        tgt,
        src_id=src,
        tgt_id=tgt,
        description=f"{src}->{tgt}",
        weight=1.0,
        keywords=[],
        source_id=[src],
    )


@pytest.mark.p1
@pytest.mark.asyncio
async def test_merge_graph_nodes_handles_dense_neighbourhood():
    """验证 `测试 merge graph nodes handles dense neighbourhood` 场景的行为与断言结果保持一致。"""
    graph = nx.Graph()
    for name in ["A", "B"] + [f"N{i}" for i in range(20)]:
        _make_node(graph, name)
    for i in range(20):
        _make_edge(graph, "A", f"N{i}")
        _make_edge(graph, "B", f"N{i}")

    ext = _stub_extractor()
    change = GraphChange()
    await ext._merge_graph_nodes(graph, ["A", "B"], change)

    assert "B" not in graph.nodes
    assert "A" in graph.nodes
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert set(graph.neighbors("A")) == {f"N{i}" for i in range(20)}


@pytest.mark.p1
@pytest.mark.asyncio
async def test_merge_graph_nodes_neighbours_are_snapshotted():
    """验证 `测试 merge graph nodes neighbours 会 snapshotted` 场景的行为与断言结果保持一致。"""
    graph = nx.Graph()
    for name in ["A", "B", "C", "D"]:
        _make_node(graph, name)
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 用于 B 是
    _make_edge(graph, "B", "C")
    _make_edge(graph, "B", "D")
    _make_edge(graph, "A", "D")

    ext = _stub_extractor()
    change = GraphChange()
    await ext._merge_graph_nodes(graph, ["A", "B"], change)

    assert "B" not in graph.nodes
    assert graph.has_edge("A", "C")
    assert graph.has_edge("A", "D")


@pytest.mark.p1
@pytest.mark.asyncio
async def test_concurrent_merges_do_not_raise_under_semaphore():
    """验证 `测试 concurrent merges do 不 raise 低于 semaphore` 场景的行为与断言结果保持一致。"""
    graph = nx.Graph()
    for name in ["A1", "A2", "B1", "B2", "X"]:
        _make_node(graph, name)
    _make_edge(graph, "A1", "X")
    _make_edge(graph, "A2", "X")
    _make_edge(graph, "B1", "X")
    _make_edge(graph, "B2", "X")

    ext = _stub_extractor()
    change = GraphChange()
    sem = asyncio.Semaphore(1)

    async def merge(nodes):
        """异步执行 `merge` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        async with sem:
            await ext._merge_graph_nodes(graph, nodes, change)

    await asyncio.gather(merge(["A1", "A2"]), merge(["B1", "B2"]))

    assert "A2" not in graph.nodes and "B2" not in graph.nodes
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    assert graph.has_edge("A1", "X")
    assert graph.has_edge("B1", "X")
