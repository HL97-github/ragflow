"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `gating` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from rag.advanced_rag.harness.types import OrchestratorContext
from rag.advanced_rag.harness.tools.registry import TOOL_REGISTRY


# 说明：Search phase definitions

SEARCH_PHASES = {
    "locate": {
        "goal": "Locate documents or regions that may contain the answer.",
        "tools_priority": [
            "toc_navigate",
            "mindmap_navigate",
            "page_index_navigate",
            "wiki_query",
            "hybrid_search",
            "bm25_search",
        ],
        "max_returned": 5,
        "tool_hint": "Prefer navigation tools to locate document regions before directly searching keywords.",
    },
    "explore": {
        "goal": "Explore deeply within the already located region.",
        "tools_priority": [
            "hybrid_search",
            "vector_search",
            "bm25_search",
            "graph_explore",
            "inspector_open_context",
            "inspector_request_adjacent",
        ],
        "max_returned": 4,
        "tool_hint": "Prefer retrieval tools to gather detailed information within the located region.",
    },
    "verify": {
        "goal": "Verify consistency across multiple sources.",
        "tools_priority": [
            "inspector_open_context",
            "inspector_compare",
            "inspector_grep_within",
            "hybrid_search",
            "web_search",
        ],
        "max_returned": 4,
        "tool_hint": "Prefer inspector tools to compare existing evidence before searching for new content.",
    },
    "cross_domain": {
        "goal": "Explore cross-domain relationships for discovered entities.",
        "tools_priority": [
            "graph_explore",
            "wiki_query",
            "hybrid_search",
            "web_search",
        ],
        "max_returned": 3,
        "tool_hint": "Prefer walking the graph to discover cross-domain relationships.",
    },
}


def compilation_available(tool_name: str, compilation_map: dict) -> bool:
    """处理 `compilation_available` 的内部逻辑，围绕 compilation、available 完成当前步骤需要的转换或编排。"""
    tool = TOOL_REGISTRY.get(tool_name)
    if not tool or not tool.get("requires_compilation"):
        return True
    comp_type = tool["compilation_type"]
    if not compilation_map:
        return False
    return any(comp_type in comps for comps in compilation_map.values())


def tool_fits_context(tool_name: str, context: OrchestratorContext) -> bool:
    """处理 `tool_fits_context` 的内部逻辑，围绕 工具、fits、上下文 完成当前步骤需要的转换或编排。"""
    if tool_name.startswith("inspector_") and not context.has_any_chunks():
        return False
    if tool_name == "toc_navigate" and not context.current_claim:
        return False
    if tool_name == "graph_explore" and not context.last_entity:
        return False
    if tool_name == "mindmap_navigate" and not context.current_claim:
        return False
    return True


def get_gated_tools(
    phase: str,
    available_tools: list[str],
    compilation_map: dict[str, set[str]],
    context: OrchestratorContext,
) -> list[dict]:
    """获取gated、tools相关信息，供当前流程继续使用。"""
    phase_config = SEARCH_PHASES.get(phase)
    if not phase_config:
        return _default_defs(available_tools)

    sorted_tools = []
    for tool_name in phase_config["tools_priority"]:
        if tool_name not in available_tools:
            continue
        if not compilation_available(tool_name, compilation_map):
            continue
        if not tool_fits_context(tool_name, context):
            continue
        sorted_tools.append(tool_name)

    selected = sorted_tools[: phase_config["max_returned"]]
    defs = [TOOL_REGISTRY[n]["function_schema"] for n in selected if n in TOOL_REGISTRY]
    for d in defs:
        d["x_phase"] = phase
        d["x_phase_hint"] = phase_config["tool_hint"]
    return defs


def _default_defs(tool_names: list[str]) -> list[dict]:
    """处理 `_default_defs` 的内部逻辑，围绕 default、defs 完成当前步骤需要的转换或编排。"""
    return [TOOL_REGISTRY[n]["function_schema"] for n in tool_names if n in TOOL_REGISTRY]


def determine_current_phase(context: OrchestratorContext) -> str:
    """处理 `determine_current_phase` 的内部逻辑，围绕 determine、current、phase 完成当前步骤需要的转换或编排。"""
    if not context.has_any_chunks():
        return "locate"
    if context.verdict and context.verdict.has_conflicts:
        return "verify"
    return "explore"
