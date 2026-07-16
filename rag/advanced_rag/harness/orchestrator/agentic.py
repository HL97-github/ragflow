"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `agentic` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import asyncio
import logging

from rag.advanced_rag.harness.types import (
    ClaimTarget,
    AgentResult,
    OrchestratorContext,
)
from rag.advanced_rag.harness.config import get_mode
from rag.advanced_rag.harness.pipeline import Pipeline
from rag.advanced_rag.harness.agent import research_agent_loop
from rag.advanced_rag.harness.sufficiency import (
    cross_check_claim,
    compute_fusion_score,
    route_sufficiency_verdict,
)

_LOG = logging.getLogger(__name__)
CLAIM_RESEARCH_TIMEOUT_SECONDS = 180


def _snip(text: str, limit: int = 160) -> str:
    """截断``相关内容，服务当前模块的内部流程。"""
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


async def agentic_research(state: dict, tools) -> dict:
    """处理 `agentic_research` 的内部逻辑，围绕 agentic、research 完成当前步骤需要的转换或编排。"""
    question = state.get("question", "")
    claims_raw = state.get("claims", [])
    route = state.get("route", {})
    mode_label = route.thinking_mode if route else "high"
    mode = get_mode(mode_label)

    # 说明：Resolve compilation map
    compilation_map = await _get_compilation_map(tools)

    claims = [ClaimTarget(**c) if isinstance(c, dict) else c for c in claims_raw]
    ctx = OrchestratorContext(question=question, claims=claims, mode=mode_label)
    pipeline = Pipeline(tools, compilation_map)

    for cycle in range(mode.max_orchestrator_cycles):
        ctx.iteration = cycle
        _LOG.info("[agentic] cycle %d/%d, claims: %d unverified", cycle + 1, mode.max_orchestrator_cycles, sum(1 for c in ctx.claims if not c.is_verified))

        # 说明：── Step A: Research unverified claims (parallel if mode allows) ──
        unverified = [c for c in ctx.claims if not c.is_verified]

        if unverified:
            # 说明：Process in batches of max_parallel_agents
            batch_size = mode.max_parallel_agents
            for i in range(0, len(unverified), batch_size):
                batch = unverified[i : i + batch_size]
                _LOG.info(
                    "[agentic] batch start cycle=%d offset=%d size=%d claim_ids=%s",
                    cycle + 1,
                    i,
                    len(batch),
                    [c.claim_id for c in batch],
                )
                tasks = [_run_claim_research(c, tools, pipeline, ctx, mode, compilation_map) for c in batch]
                agent_results = await asyncio.gather(*tasks)
                _LOG.info(
                    "[agentic] batch done cycle=%d offset=%d size=%d",
                    cycle + 1,
                    i,
                    len(agent_results),
                )

                for c, result in zip(batch, agent_results):
                    is_verified = result.get("is_verified", False)
                    c.is_verified = is_verified
                    c.confidence = result.get("confidence", 0.0)
                    c.agent_result = AgentResult(
                        claim_id=c.claim_id,
                        report=result.get("report", ""),
                        is_verified=is_verified,
                        confidence=c.confidence,
                        evidence_ids=result.get("evidence_ids", []),
                        gaps=result.get("gaps", []),
                        discovered_claims=result.get("discovered_claims", []),
                    )

                    # 说明：Ultra: dynamic claim expansion
                    if mode.allows_dynamic_claims and result.get("discovered_claims"):
                        for dc in result["discovered_claims"]:
                            if dc and dc not in [cc.description for cc in ctx.claims]:
                                ctx.claims.append(
                                    ClaimTarget(
                                        claim_id=f"c_dyn_{len(ctx.claims)}",
                                        description=dc,
                                    )
                                )
                                _LOG.info("[agentic] discovered new claim: %s", dc)

        # 说明：── Step B: Sufficiency Check ──
        all_chunks = {i: c for i, c in enumerate(tools.kbinfos.get("chunks", []))}
        agent_results_list = [c.agent_result for c in ctx.claims if c.agent_result]
        cross_results = [cross_check_claim(r, all_chunks) for r in agent_results_list]

        verdict = compute_fusion_score(agent_results_list, cross_results, mode)
        ctx.verdict = verdict

        action, should_continue = route_sufficiency_verdict(
            verdict,
            mode_label,
            cycle,
            mode.max_orchestrator_cycles,
        )

        _LOG.info("[agentic] cycle=%d verdict=%s score=%.2f action=%s", cycle, verdict.status, verdict.score, action)

        if action == "ANSWER":
            return _finalize(ctx, tools, partial=False)
        if action == "ANSWER_PARTIAL":
            return _finalize(ctx, tools, partial=True)
        if action == "ABSTAIN":
            tools.kbinfos["chunks"] = []
            return {"verdict": verdict.__dict__, "abstain": True}
        if action == "REPLAN":
            # 说明：Ultra: re-plan on low score
            from rag.advanced_rag.harness.planner import planner_node

            state["feedback"] = verdict.feedback
            state["route"] = route
            new_plan = await planner_node(state, tools)
            ctx.claims = new_plan.get("claims", ctx.claims)
        if action == "FALLBACK_LLM":
            return _finalize(ctx, tools, partial=True, fallback=True)

    # 说明：Max cycles reached
    return _finalize(ctx, tools, partial=True)


async def _run_claim_research(
    claim: ClaimTarget,
    tools,
    pipeline: Pipeline,
    ctx: OrchestratorContext,
    mode,
    compilation_map: dict,
) -> dict:
    """处理 `_run_claim_research` 的内部逻辑，围绕 run、声明、research 完成当前步骤需要的转换或编排。"""
    _LOG.info("[agentic] claim start id=%s desc=%s", claim.claim_id, _snip(claim.description))
    try:
        result = await asyncio.wait_for(
            research_agent_loop(claim, tools, pipeline, ctx, mode, compilation_map),
            timeout=CLAIM_RESEARCH_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError:
        _LOG.warning(
            "[agentic] claim timeout id=%s timeout=%ss desc=%s",
            claim.claim_id,
            CLAIM_RESEARCH_TIMEOUT_SECONDS,
            _snip(claim.description),
        )
        return {
            "report": "",
            "is_verified": False,
            "confidence": 0.0,
            "evidence_ids": [],
            "gaps": [f"claim research timeout after {CLAIM_RESEARCH_TIMEOUT_SECONDS}s"],
            "discovered_claims": [],
        }
    except Exception:
        _LOG.exception("[agentic] claim failed id=%s desc=%s", claim.claim_id, _snip(claim.description))
        return {
            "report": "",
            "is_verified": False,
            "confidence": 0.0,
            "evidence_ids": [],
            "gaps": ["claim research failed"],
            "discovered_claims": [],
        }

    _LOG.info(
        "[agentic] claim done id=%s verified=%s confidence=%.2f evidence=%d gaps=%d",
        claim.claim_id,
        result.get("is_verified", False),
        float(result.get("confidence") or 0.0),
        len(result.get("evidence_ids") or []),
        len(result.get("gaps") or []),
    )
    return result


def _finalize(ctx: OrchestratorContext, tools, partial: bool = False, fallback: bool = False) -> dict:
    """处理 `_finalize` 的内部逻辑，围绕 finalize 完成当前步骤需要的转换或编排。"""
    _merge_agent_results(ctx, tools)
    return {
        "verdict": ctx.verdict.__dict__ if ctx.verdict else None,
        "partial_answer": partial or fallback,
        "kbinfos": tools.kbinfos,
    }


def _merge_agent_results(ctx: OrchestratorContext, tools):
    """合并agent、results相关内容，服务当前模块的内部流程。"""
    combined = []
    seen_evidence = set()

    for c in ctx.claims:
        if c.agent_result and c.agent_result.report:
            status = "✅" if c.is_verified else "❌"
            combined.append(f"【{c.claim_id}】{status} {c.agent_result.report[:500]}")

    if combined:
        tools.kbinfos["pre_summary"] = "\n\n".join(combined)

    # 说明：Collect evidence chunks from agent results
    for c in ctx.claims:
        if c.agent_result and c.agent_result.evidence_ids:
            for eid in c.agent_result.evidence_ids:
                if eid not in seen_evidence:
                    seen_evidence.add(eid)


async def _get_compilation_map(tools) -> dict[str, set[str]]:
    """获取compilation、映射相关信息，供当前流程继续使用。"""
    result = {}
    if not tools.kbs:
        return result
    for kb in tools.kbs:
        comps = set()
        parser_config = getattr(kb, "parser_config", None) or {}
        if parser_config.get("toc"):
            comps.add("toc")
        if parser_config.get("knowledge_graph"):
            comps.add("knowledge_graph")
        if parser_config.get("wiki"):
            comps.add("wiki")
        if parser_config.get("mindmap"):
            comps.add("mindmap")
        if parser_config.get("page_index"):
            comps.add("page_index")
        if comps:
            result[kb.id] = comps
    return result
