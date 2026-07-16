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
#

"""
================================================================================
功能概述：负责高级 RAG 相关能力，实现代理式检索、结构化查询或思考日志中的…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG 相关能力，实现代理式检索、结构化查询或思考日志中的一个环节。
  核心流程：主要流程围绕问题拆解、检索编排、结果整合与中间状态记录展开。
  关键对象：关键对象通常包括 `agentic_rag_graph` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag.prompts.generator import form_message, kb_prompt, message_fit_in

_LOG = logging.getLogger(__name__)


def _snip(value: Any, limit: int = 240) -> str:
    """截断``相关内容，服务当前模块的内部流程。"""
    try:
        s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        s = str(value)
    s = " ".join(s.split())
    if len(s) > limit:
        s = s[:limit] + f"...(+{len(s) - limit} chars)"
    return s


class AgenticState(TypedDict, total=False):
    """封装 agentic、state 相关能力，作为当前模块的核心对象之一。"""
    messages: list
    question: str
    keywords: str  # 说明：search keywords + close synonyms for the formalized question
    seed_chunks: list  # 说明：preliminary hybrid_search chunks used to ground the plan
    route: dict  # 说明：RouteDecision serialized
    plan: dict  # 说明：WorkflowPlan serialized
    claims: list  # 说明：ClaimTarget[] serialized
    kbinfos: dict  # 说明：accumulated chunks & doc_aggs
    verdict: dict  # 说明：SufficiencyVerdict serialized
    partial_answer: bool
    abstain: bool
    empty_result: bool
    final_answer: str
    loop: int
    feedback: str  # 说明：replanning feedback


# 说明：── Think tag helpers ──

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _partial_tag_tail(s: str, tag: str) -> int:
    """处理 `_partial_tag_tail` 的内部逻辑，围绕 partial、tag、tail 完成当前步骤需要的转换或编排。"""
    for k in range(min(len(s), len(tag) - 1), 0, -1):
        if s.endswith(tag[:k]):
            return k
    return 0


async def _strip_think_stream(stream):
    """清理think、stream相关内容，服务当前模块的内部流程。"""
    buf = ""
    in_think = False
    async for token in stream:
        if not isinstance(token, str):
            yield token
            continue
        buf += token
        out = []
        while buf:
            if not in_think:
                idx = buf.find(_THINK_OPEN)
                if idx == -1:
                    hold = _partial_tag_tail(buf, _THINK_OPEN)
                    if hold:
                        out.append(buf[: len(buf) - hold])
                        buf = buf[len(buf) - hold :]
                    else:
                        out.append(buf)
                        buf = ""
                    break
                out.append(buf[:idx])
                buf = buf[idx + len(_THINK_OPEN) :]
                in_think = True
            else:
                idx = buf.find(_THINK_CLOSE)
                if idx != -1:
                    buf = buf[idx + len(_THINK_CLOSE) :]
                    in_think = False
                    continue
                hold = _partial_tag_tail(buf, _THINK_CLOSE)
                buf = buf[len(buf) - hold :] if hold else ""
                break
        piece = "".join(out)
        if piece:
            yield piece
    if buf and not in_think:
        yield buf


# 说明：── Graph construction ──


def _merge_result_into_kbinfos(tools, result: dict) -> None:
    """合并result、into、kbinfos相关内容，服务当前模块的内部流程。"""
    if not result or not result.get("chunks"):
        return
    kb = tools.kbinfos
    seen = {c.get("chunk_id") or c.get("id") or id(c) for c in kb.get("chunks", [])}
    for c in result.get("chunks", []):
        k = c.get("chunk_id") or c.get("id") or id(c)
        if k in seen:
            continue
        seen.add(k)
        kb.setdefault("chunks", []).append(c)
    dseen = {d.get("doc_id") for d in kb.get("doc_aggs", [])}
    for d in result.get("doc_aggs", []):
        if d.get("doc_id") in dseen:
            continue
        dseen.add(d.get("doc_id"))
        kb.setdefault("doc_aggs", []).append(d)


def build_agentic_graph(tools, token_queue: asyncio.Queue, gen_conf: dict | None = None):
    """构建agentic、图结构相关内容，服务当前模块的内部流程。"""
    answer_conf = dict(gen_conf) if gen_conf else {"temperature": 0.3}

    # 说明：── Node: formalize_question ──
    async def formalize_question(state: AgenticState) -> dict:
        """处理 `formalize_question` 的内部逻辑，围绕 formalize、question 完成当前步骤需要的转换或编排。"""
        msgs = state.get("messages") or []
        _LOG.info("[formalize_question] IN | %d msg(s)", len(msgs))
        q, kw = await tools.formalize(msgs)
        q = (q or "").strip()
        kw = (kw or "").strip()
        _LOG.info("[formalize_question] OUT | question=%s | keywords=%s", _snip(q), _snip(kw))
        return {
            "question": q,
            "keywords": kw,
            "kbinfos": {"chunks": [], "doc_aggs": []},
            "loop": 0,
            "partial_answer": False,
            "abstain": False,
        }

    # 说明：── Node: route ──
    async def route(state: AgenticState) -> dict:
        """路由``相关内容，服务当前模块的内部流程。"""
        from rag.advanced_rag.harness.route import route_node

        return await route_node(state, tools)

    # 说明：── Node: pre_search ──
    async def pre_search(state: AgenticState) -> dict:
        """处理 `pre_search` 的内部逻辑，围绕 pre、检索 完成当前步骤需要的转换或编排。"""
        route = state.get("route")
        if not route or not getattr(route, "requires_decomposition", False):
            _LOG.info("[pre_search] SKIP | direct/low mode (no decomposition)")
            return {"seed_chunks": []}

        from rag.advanced_rag.harness.tools.search import hybrid_search

        q = state.get("question", "")
        kw = state.get("keywords", "")
        _LOG.info("[pre_search] IN | question=%s | keywords=%s", _snip(q), _snip(kw))
        try:
            result = await hybrid_search(tools, query=q, keywords=kw)
        except Exception:
            _LOG.exception("[pre_search] hybrid_search failed")
            return {"seed_chunks": []}

        chunks = result.get("chunks", []) or []
        _merge_result_into_kbinfos(tools, result)
        _LOG.info("[pre_search] OUT | %d seed chunk(s), kbinfos now %d", len(chunks), len(tools.kbinfos.get("chunks", [])))
        return {"seed_chunks": chunks}

    # 说明：── Node: planner ──
    async def planner(state: AgenticState) -> dict:
        """处理 `planner` 的内部逻辑，围绕 planner 完成当前步骤需要的转换或编排。"""
        from rag.advanced_rag.harness.planner import planner_node

        return await planner_node(state, tools)

    # 说明：── Node: orchestrator_loop ──
    async def orchestrator_loop(state: AgenticState) -> dict:
        """处理 `orchestrator_loop` 的内部逻辑，围绕 orchestrator、loop 完成当前步骤需要的转换或编排。"""
        from rag.advanced_rag.harness.orchestrator import orchestrator_loop as _run

        return await _run(state, tools)

    # 说明：── Node: formalize_answer ──
    async def formalize_answer(state: AgenticState) -> dict:
        """处理 `formalize_answer` 的内部逻辑，围绕 formalize、answer 完成当前步骤需要的转换或编排。"""
        kbinfos = state.get("kbinfos") or {"chunks": [], "doc_aggs": []}
        question = state.get("question") or ""
        partial = state.get("partial_answer", False)
        abstain = state.get("abstain", False)
        empty_result = state.get("empty_result", False)

        _LOG.info("[formalize_answer] IN | question=%s | chunks=%d | partial=%s | abstain=%s", _snip(question), len(kbinfos["chunks"]), partial, abstain)

        tools.kbinfos = kbinfos

        # 说明：Abstain
        if abstain:
            msg = "I cannot answer this question based on the available information."
            token_queue.put_nowait(msg)
            return {"final_answer": msg}

        # 说明：Empty result
        if empty_result or not kbinfos["chunks"]:
            msg = "I don't have enough information based on the available sources."
            token_queue.put_nowait(msg)
            return {"final_answer": msg}

        # 说明：Build evidence
        evidence = kb_prompt(kbinfos, tools.chat_mdl.max_length)
        parts = [f"Question:\n{question}\n"]

        # 说明：Include pre_summary from agent results if available
        pre_summary = kbinfos.get("pre_summary")
        if pre_summary:
            parts.append(f"Research Summary:\n{pre_summary}\n")

        if partial:
            from rag.advanced_rag.harness.prompts.report_prompt import PARTIAL_ANSWER_PREAMBLE

            parts.append(f"{PARTIAL_ANSWER_PREAMBLE}\n")

        from rag.advanced_rag.harness.prompts.report_prompt import FINAL_ANSWER_SYSTEM
        from rag.prompts.generator import citation_prompt as cp

        rules = cp(tools.user_defined_prompts).strip()
        system = FINAL_ANSWER_SYSTEM.format(cite_rules=rules)

        parts.append(f"Evidence:\n{evidence}")
        user_content = "\n".join(parts)

        _, msg = message_fit_in(form_message(system, user_content), tools.chat_mdl.max_length)
        try:
            async for tok in tools.chat_mdl.async_chat_streamly_delta(msg[0]["content"], msg[1:], answer_conf):
                token_queue.put_nowait(tok)
        except Exception:
            _LOG.exception("formalize_answer: stream failed")
            token_queue.put_nowait("I'm sorry, I encountered an error while composing the answer.")

        return {"final_answer": ""}

    # 说明：── Build graph ──
    g = StateGraph(AgenticState)
    g.add_node("formalize_question", formalize_question)
    g.add_node("route", route)
    g.add_node("pre_search", pre_search)
    g.add_node("planner", planner)
    g.add_node("orchestrator_loop", orchestrator_loop)
    g.add_node("formalize_answer", formalize_answer)

    g.add_edge(START, "formalize_question")
    g.add_edge("formalize_question", "route")
    g.add_edge("route", "pre_search")
    g.add_edge("pre_search", "planner")
    g.add_edge("planner", "orchestrator_loop")
    g.add_edge("orchestrator_loop", "formalize_answer")
    g.add_edge("formalize_answer", END)

    return g.compile()


# 说明：── Runner ──


async def run_agentic_rag(tools, messages: list, max_loops: int = 3, gen_conf: dict | None = None):
    """处理 `run_agentic_rag` 的内部逻辑，围绕 run、agentic、RAG 完成当前步骤需要的转换或编排。"""
    _LOG.info("[agentic-rag] RUN START | %d message(s), max_loops=%d", len(messages or []), max_loops)

    token_queue: asyncio.Queue = asyncio.Queue()
    graph = build_agentic_graph(tools, token_queue, gen_conf=gen_conf)
    _SENTINEL = object()
    holder: dict[str, Any] = {}

    async def _drive():
        """处理 `_drive` 的内部逻辑，围绕 drive 完成当前步骤需要的转换或编排。"""
        try:
            holder["state"] = await graph.ainvoke(
                {"messages": messages},
                {"recursion_limit": max(25, max_loops * 8)},
            )
        except Exception:
            logging.exception("run_agentic_rag: graph execution failed")
            holder["error"] = True
        finally:
            token_queue.put_nowait(_SENTINEL)

    task = asyncio.create_task(_drive())
    produced = False
    try:
        while True:
            item = await token_queue.get()
            if item is _SENTINEL:
                break
            produced = True
            yield item
    finally:
        await task

    state = holder.get("state") or {}
    final_kb = state.get("kbinfos")
    if isinstance(final_kb, dict) and final_kb.get("chunks"):
        tools.kbinfos = final_kb

    _LOG.info("[agentic-rag] RUN END | streamed=%s, loops=%d, chunks=%d", produced, state.get("loop", 0), len((state.get("kbinfos") or {}).get("chunks", [])))

    if not produced and holder.get("error"):
        yield "I couldn't complete the search due to an internal error."
