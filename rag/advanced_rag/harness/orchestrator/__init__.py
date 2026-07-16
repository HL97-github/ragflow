"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `__init__` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import logging

from rag.advanced_rag.harness.config import get_mode
from rag.advanced_rag.harness.orchestrator.direct import direct_search
from rag.advanced_rag.harness.orchestrator.decompose import decompose_and_search
from rag.advanced_rag.harness.orchestrator.agentic import agentic_research

_LOG = logging.getLogger(__name__)


async def orchestrator_loop(state: dict, tools) -> dict:
    """处理 `orchestrator_loop` 的内部逻辑，围绕 orchestrator、loop 完成当前步骤需要的转换或编排。"""
    route = state.get("route")
    if not route:
        _LOG.warning("orchestrator: no route, using direct_search")
        return await direct_search(state, tools)

    mode_label = route.thinking_mode if isinstance(route, dict) else route.thinking_mode
    mode = get_mode(mode_label)

    _LOG.info("[orchestrator] strategy=%s mode=%s", mode.execution_strategy, mode_label)

    if mode.execution_strategy == "direct_search":
        return await direct_search(state, tools)

    if mode.execution_strategy == "decompose_and_search":
        return await decompose_and_search(state, tools)

    if mode.execution_strategy in ("agentic_research", "deep_research"):
        return await agentic_research(state, tools)

    _LOG.warning("orchestrator: unknown strategy %s, fallback to direct", mode.execution_strategy)
    return await direct_search(state, tools)
