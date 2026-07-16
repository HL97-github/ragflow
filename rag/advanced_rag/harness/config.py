"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `config` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from rag.advanced_rag.harness.types import ExecutionStrategy

THINKING_MODES: dict[str, ExecutionStrategy] = {
    "low": ExecutionStrategy(
        label="low",
        execution_strategy="direct_search",
        requires_decomposition=False,
        requires_agent_loop=False,
        requires_sufficiency_judge=False,
        requires_selective_gen=False,
        allows_dynamic_claims=False,
        allows_replan=False,
        max_orchestrator_cycles=1,
        max_agent_cycles=0,
        max_parallel_agents=1,
        available_tools=["hybrid_search"],
        sufficiency_threshold=0.85,
        partial_threshold=0.50,
        fallback_to_direct_llm=False,
    ),
    "medium": ExecutionStrategy(
        label="medium",
        execution_strategy="decompose_and_search",
        requires_decomposition=True,
        requires_agent_loop=False,
        requires_sufficiency_judge=True,
        requires_selective_gen=True,
        allows_dynamic_claims=False,
        allows_replan=False,
        max_orchestrator_cycles=3,
        max_agent_cycles=0,
        max_parallel_agents=1,
        available_tools=["hybrid_search"],
        sufficiency_threshold=0.75,
        partial_threshold=0.40,
        fallback_to_direct_llm=False,
    ),
    "high": ExecutionStrategy(
        label="high",
        execution_strategy="agentic_research",
        requires_decomposition=True,
        requires_agent_loop=True,
        requires_sufficiency_judge=True,
        requires_selective_gen=True,
        allows_dynamic_claims=False,
        allows_replan=False,
        max_orchestrator_cycles=3,
        max_agent_cycles=2,
        max_parallel_agents=2,
        available_tools=[
            "hybrid_search",
            "web_search",
            "toc_navigate",
            "page_index_navigate",
            "graph_explore",
            "inspector_open_context",
            "inspector_compare",
        ],
        sufficiency_threshold=0.65,
        partial_threshold=0.30,
        fallback_to_direct_llm=False,
    ),
    "ultra": ExecutionStrategy(
        label="ultra",
        execution_strategy="deep_research",
        requires_decomposition=True,
        requires_agent_loop=True,
        requires_sufficiency_judge=True,
        requires_selective_gen=True,
        allows_dynamic_claims=True,
        allows_replan=True,
        max_orchestrator_cycles=4,
        max_agent_cycles=2,
        max_parallel_agents=3,
        available_tools=[
            "hybrid_search",
            "bm25_search",
            "web_search",
            "structured_query",
            "toc_navigate",
            "page_index_navigate",
            "mindmap_navigate",
            "graph_explore",
            "wiki_query",
            "inspector_open_context",
            "inspector_compare",
            "inspector_grep_within",
            "inspector_request_adjacent",
        ],
        sufficiency_threshold=0.55,
        partial_threshold=0.20,
        fallback_to_direct_llm=True,
    ),
}


def get_mode(label: str) -> ExecutionStrategy:
    """获取模式相关信息，供当前流程继续使用。"""
    mode = THINKING_MODES.get(label)
    if not mode:
        raise ValueError(f"Unknown thinking mode: {label}. Available: {list(THINKING_MODES.keys())}")
    return mode
