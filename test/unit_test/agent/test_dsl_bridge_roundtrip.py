#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
本模块收集 `test/unit_test/agent/test_dsl_bridge_roundtrip.py` 的单元测试，围绕 `dsl bridge roundtrip` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import pytest


# 中文学习注释：说明当前测试场景或辅助步骤的目的。
#
# 仅 是 TS 同时
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 路径 并且 会

_COMPONENT_NAME_TO_NODE_TYPE: dict[str, str] = {
    "Begin": "beginNode",
    "Retrieval": "ragNode",
    "Categorize": "categorizeNode",
    "Message": "messageNode",
    "Answer": "messageNode",
    "RewriteQuestion": "rewriteNode",
    "ExeSQL": "toolNode",
    "Switch": "switchNode",
    "Agent": "agentNode",
    "Tool": "toolNode",
    "File": "fileNode",
    "Parser": "parserNode",
    "Tokenizer": "tokenizerNode",
    "TokenChunker": "chunkerNode",
    "TitleChunker": "chunkerNode",
    "Extractor": "contextNode",
    "Loop": "loopNode",
    "LoopStart": "loopStartNode",
    "ExitLoop": "exitLoopNode",
    "Iteration": "iterationNode",
    "IterationStart": "iterationStartNode",
    "DataOperations": "dataOperationsNode",
    "ListOperations": "listOperationsNode",
    "VariableAssigner": "variableAssignerNode",
    "VariableAggregator": "variableAggregatorNode",
    "Keyword": "keywordNode",
    "Note": "noteNode",
    "Placeholder": "placeholderNode",
    "Code": "toolNode",
}


def _component_name_to_node_type(name: str) -> str:
    """执行 `component name 到 node 类型` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return _COMPONENT_NAME_TO_NODE_TYPE.get(name, "agentNode")


def _to_string_list(value: Any) -> list[str]:
    """执行 `到 字符串 列表` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str) and v]


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def _v1_components_to_graph(components: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """执行 `v1 components 到 graph` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    nodes: list[dict] = []
    edges: list[dict] = []
    for i, (key, raw) in enumerate(components.items()):
        comp = raw if isinstance(raw, dict) else {}
        obj = comp.get("obj") if isinstance(comp.get("obj"), dict) else {}
        name = obj.get("component_name") or comp.get("name") or key
        params = obj.get("params") if isinstance(obj.get("params"), dict) else (comp.get("params") if isinstance(comp.get("params"), dict) else {})
        nodes.append(
            {
                "id": key,
                "type": _component_name_to_node_type(name),
                "position": {"x": 50 + i * 350, "y": 200},
                "data": {"label": name, "name": name, "form": params},
                "sourcePosition": "right",
                "targetPosition": "left",
            }
        )
        for dst in _to_string_list(comp.get("downstream")):
            edges.append(
                {
                    "id": f"xy-edge__{key}-{dst}",
                    "source": key,
                    "target": dst,
                    "sourceHandle": "start",
                    "targetHandle": "end",
                }
            )
    return nodes, edges


def _graph_to_v1_components(graph: dict[str, Any]) -> dict[str, Any]:
    """执行 `graph 到 v1 components` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    edges = graph.get("edges") or []
    downstream_map: dict[str, list[str]] = {}
    upstream_map: dict[str, list[str]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        downstream_map.setdefault(src, []).append(dst)
        upstream_map.setdefault(dst, []).append(src)

    components: dict[str, Any] = {}
    for raw_node in graph.get("nodes") or []:
        if not isinstance(raw_node, dict):
            continue
        node_id = raw_node.get("id")
        if not isinstance(node_id, str) or not node_id:
            continue
        data = raw_node.get("data") if isinstance(raw_node.get("data"), dict) else {}
        label = data.get("label") or node_id
        form = data.get("form") if isinstance(data.get("form"), dict) else {}
        components[node_id] = {
            "obj": {
                "component_name": label,
                "params": form,
            },
            "downstream": downstream_map.get(node_id, []),
            "upstream": upstream_map.get(node_id, []),
        }
    return components


def _build_dsl_components_by_graph(nodes: list[dict], edges: list[dict], seed: dict[str, Any]) -> dict[str, Any]:
    """执行 `构造 dsl components by graph` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    downstream_map: dict[str, list[str]] = {}
    upstream_map: dict[str, list[str]] = {}
    for edge in edges or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source")
        dst = edge.get("target")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        downstream_map.setdefault(src, []).append(dst)
        upstream_map.setdefault(dst, []).append(src)

    out: dict[str, Any] = dict(seed)  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    for raw_node in nodes or []:
        if not isinstance(raw_node, dict):
            continue
        node_id = raw_node.get("id")
        if not isinstance(node_id, str) or not node_id:
            continue
        data = raw_node.get("data") if isinstance(raw_node.get("data"), dict) else {}
        label = data.get("label") or node_id
        form = data.get("form") if isinstance(data.get("form"), dict) else {}
        out[node_id] = {
            "obj": {
                "component_name": label,
                "params": form,
            },
            "downstream": downstream_map.get(node_id, []),
            "upstream": upstream_map.get(node_id, []),
        }
    return out


def _build_v1_dsl_from_import(raw: dict[str, Any], is_agent: bool) -> dict[str, Any]:
    """执行 `构造 v1 dsl 从 导入` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    out: dict[str, Any] = dict(raw)  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    if isinstance(raw.get("components"), dict) and raw["components"]:
        out["components"] = raw["components"]
        layout = raw.get("_layout")
        out["_layout"] = layout
    elif isinstance(raw.get("graph"), dict) and (isinstance(raw["graph"].get("nodes"), list) and raw["graph"]["nodes"]):
        graph = raw["graph"]
        out["components"] = _graph_to_v1_components(graph)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        out["_layout"] = {
            "nodes": graph.get("nodes") or [],
            "edges": graph.get("edges") or [],
        }
    return out


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def _build_v2_dsl_from_import(raw: dict[str, Any], is_agent: bool) -> dict[str, Any]:
    """执行 `构造 v2 dsl 从 导入` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    out: dict[str, Any] = dict(raw)
    if isinstance(raw.get("graph"), dict) and (isinstance(raw["graph"].get("nodes"), list) and raw["graph"]["nodes"]):
        out["graph"] = raw["graph"]
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 或 一个 Go 服务端 载荷 该 不依赖
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 服务端 仍然 一个 文件
        if not isinstance(raw.get("components"), dict):
            out["components"] = _build_dsl_components_by_graph(
                out["graph"].get("nodes") or [],
                out["graph"].get("edges") or [],
                {},
            )
    elif isinstance(raw.get("components"), dict) and raw["components"]:
        components = raw["components"]
        out["components"] = components
        layout = raw.get("_layout")
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 默认 50 350 200
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        if isinstance(layout, dict) and isinstance(layout.get("nodes"), list) and layout["nodes"]:
            out["graph"] = {
                "nodes": layout["nodes"],
                "edges": layout.get("edges") or [],
            }
        else:
            nodes, edges = _v1_components_to_graph(components)
            out["graph"] = {"nodes": nodes, "edges": edges}
    else:
        out["graph"] = {"nodes": [], "edges": []}
        out["components"] = {}
    return out


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def dsl_to_graph(dsl: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """执行 `dsl 到 graph` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    graph = dsl.get("graph") if isinstance(dsl.get("graph"), dict) else None
    if graph and isinstance(graph.get("nodes"), list) and graph["nodes"]:
        return list(graph["nodes"]), list(graph.get("edges") or [])
    return [], []


def graph_to_dsl(mode: str, nodes: list[dict], edges: list[dict], old_dsl: dict[str, Any]) -> dict[str, Any]:
    """执行 `graph 到 dsl` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    out = dict(old_dsl)
    if mode == "v1":
        out["_layout"] = {"nodes": list(nodes), "edges": list(edges)}
        if "graph" in out:
            del out["graph"]
    else:
        out["graph"] = {"nodes": list(nodes), "edges": list(edges)}
        if "_layout" in out:
            del out["_layout"]
    return out


def export_dsl(mode: str, nodes: list[dict], edges: list[dict], old_dsl: dict[str, Any]) -> dict[str, Any]:
    """执行 `export dsl` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    full = graph_to_dsl(mode, nodes, edges, old_dsl)
    if mode == "v1":
        return {
            "components": full.get("components", {}),
            "_layout": full.get("_layout"),
            "retrieval": full.get("retrieval", []),
            "history": full.get("history", []),
            "path": full.get("path", []),
            "variables": full.get("variables", []),
            "globals": full.get("globals", {}),
        }
    return {
        "graph": full.get("graph"),
        "components": full.get("components", {}),
        "globals": full.get("globals", {}),
        "variables": full.get("variables", []),
    }


def import_dsl(raw: dict[str, Any], is_agent: bool) -> tuple[str, dict[str, Any]]:
    """执行 `导入 dsl` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return "v2", _build_v2_dsl_from_import(raw, is_agent)


def round_trip(raw: dict[str, Any]) -> dict[str, Any]:
    """执行 `round trip` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mode, imported = import_dsl(raw, is_agent=True)
    nodes, edges = dsl_to_graph(imported)
    redrawn = graph_to_dsl(mode, nodes, edges, imported)
    n2, e2 = dsl_to_graph(redrawn)
    return export_dsl(mode, n2, e2, redrawn)


# 中文学习注释：说明当前测试场景或辅助步骤的目的。
#
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 一个 到 路径

_NODE_INTERNALS = {"dragging", "selected", "measured"}
_EDGE_INTERNALS = {"isHovered"}


def _is_internal(path: str, key: str) -> bool:
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """执行 `是 internal` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if key in _NODE_INTERNALS:
        return True
    if key in _EDGE_INTERNALS:
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        segments = path.split(".")
        return any(seg.startswith("edges") or seg == "data" for seg in segments)
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 是 React 流程 并且 任意
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    if any(seg in _NODE_INTERNALS or seg in _EDGE_INTERNALS for seg in path.split(".")):
        return True
    return False


class Diff:
    """定义 `Diff` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.warnings: list[str] = []
        self.failures: list[str] = []

    def add(self, path: str, kind: str, exp: Any, act: Any, key: str) -> None:
        """执行 `add` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        msg = f"{path}: {kind} ({_stable(exp)} vs {_stable(act)})"
        if _is_internal(path, key):
            self.warnings.append(msg)
        else:
            self.failures.append(msg)

    def assert_stable(self) -> None:
        """执行 `assert stable` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        for w in self.warnings:
            warnings.warn(f"[React-Flow-internal] {w}", stacklevel=2)
        assert self.failures == [], f"{len(self.failures)} round-trip mismatches:\n" + "\n".join(f"  - {f}" for f in self.failures)


def _stable(v: Any) -> str:
    """执行 `stable` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if v is None:
        return "null"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(v)


def diff_dsl(expected: Any, actual: Any, path: str = "") -> Diff:
    """执行 `diff dsl` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    out = Diff()
    _compare_into(expected, actual, path, out)
    return out


def _compare_into(expected: Any, actual: Any, path: str, out: Diff) -> None:
    """执行 `compare into` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if expected == actual:
        return
    if expected is None or actual is None or type(expected) is not type(actual):
        out.add(path or "<root>", "value", expected, actual, "")
        return
    if not isinstance(expected, (dict, list)):
        out.add(path or "<root>", "value", expected, actual, "")
        return

    exp_arr = isinstance(expected, list)
    act_arr = isinstance(actual, list)
    if exp_arr != act_arr:
        out.failures.append(f"{path or '<root>'}: array/object mismatch")
        return

    if exp_arr:
        if len(expected) != len(actual):
            out.failures.append(f"{path or '<root>'}: length {len(expected)} != {len(actual)}")
        for i in range(min(len(expected), len(actual))):
            _compare_into(expected[i], actual[i], f"{path}[{i}]", out)
        return

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    all_keys = set(expected) | set(actual)
    for key in all_keys:
        sub = f"{path}.{key}" if path else key
        if key not in expected:
            out.add(sub, "missing in expected", None, actual[key], key)
        elif key not in actual:
            out.add(sub, "missing in actual", expected[key], None, key)
        elif isinstance(expected[key], dict) and expected[key] is not None:
            _compare_into(expected[key], actual[key], sub, out)
        elif expected[key] != actual[key]:
            out.add(sub, "value", expected[key], actual[key], key)


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class TestDslBridgeRoundTrip:
    """归类 `TestDslBridgeRoundTrip` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p3
    def test_diff_classifier_routes_correctly(self) -> None:
        """验证 `测试 diff classifier routes 正确地` 场景的行为与断言结果保持一致。"""
        expected = {
            "id": "n1",
            "type": "beginNode",
            "position": {"x": 100, "y": 100},
            "dragging": False,
            "selected": False,
            "measured": {"width": 200, "height": 81},
        }
        actual = {
            "id": "n1",
            "type": "beginNode",
            "position": {"x": 999, "y": 100},  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            "dragging": True,  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            "selected": True,  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            "measured": {"width": 999, "height": 81},  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        }
        diff = diff_dsl(expected, actual)

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        warning_paths = [w.split(":", 1)[0] for w in diff.warnings]
        assert any(p == "dragging" for p in warning_paths)
        assert any(p == "selected" for p in warning_paths)
        assert any(p.startswith("measured") for p in warning_paths)

        # 必须 一个 一个
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert diff.failures == ["position.x: value (100 vs 999)"]
