"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `route` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import json
import logging
import re

from rag.advanced_rag.harness.types import RouteDecision
from rag.advanced_rag.harness.config import get_mode
from rag.advanced_rag.harness.prompts.route_prompt import ROUTE_PROMPT

_LOG = logging.getLogger(__name__)


def _extract_json(text: str) -> dict:
    """抽取json相关内容，服务当前模块的内部流程。"""
    text = re.sub(r"^.*</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    try:
        import json_repair

        return json_repair.loads(text)
    except Exception:
        try:
            return json.loads(text)
        except Exception:
            _LOG.warning("route: failed to parse LLM output: %s", text[:200])
            return {}


async def route_node(state: dict, tools) -> dict:
    """路由节点相关内容，服务当前模块的内部流程。"""
    question = state.get("question", "")
    if not question:
        return _fallback_route(question)

    mode_label = getattr(tools, "thinking_mode", "medium")
    mode = get_mode(mode_label)

    try:
        system = ROUTE_PROMPT.format(question=question)
        msg = await tools._fit_messages(system, question)
        ans = await tools.chat_mdl.async_chat(msg[0]["content"], msg[1:], {"temperature": 0.1})
        if isinstance(ans, tuple):
            ans = ans[0]
        result = _extract_json(ans)
    except Exception:
        _LOG.exception("route_node failed")
        result = {}

    question_type = result.get("question_type", "factual")
    requires_decomp = result.get("requires_decomposition", True)
    suggests_comp = result.get("suggests_compilation")

    route = RouteDecision(
        question=question,
        thinking_mode=mode_label,
        question_type=question_type,
        requires_decomposition=mode.requires_decomposition and requires_decomp,
        suggests_compilation=suggests_comp,
        execution_strategy=mode.execution_strategy,
        reasoning=result.get("reasoning", ""),
    )

    return {"route": route}


def _fallback_route(question: str) -> dict:
    """处理 `_fallback_route` 的内部逻辑，围绕 fallback、路由 完成当前步骤需要的转换或编排。"""
    route = RouteDecision(
        question=question,
        thinking_mode="medium",
        question_type="factual",
        requires_decomposition=False,
        suggests_compilation=None,
        execution_strategy="direct_search",
        reasoning="fallback: empty question",
    )
    return {"route": route}
