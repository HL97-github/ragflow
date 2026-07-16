"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `sufficiency` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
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

from rag.advanced_rag.harness.types import (
    AgentResult,
    ClaimCrossCheckResult,
    SufficiencyVerdict,
    ExecutionStrategy,
)
from rag.advanced_rag.harness.config import get_mode

_LOG = logging.getLogger(__name__)


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Cross-check: code-only
# 说明：═══════════════════════════════════════════════════════════════

import re


def extract_numbers(text: str) -> list[float]:
    """抽取numbers相关内容，服务当前模块的内部流程。"""
    return [float(m) for m in re.findall(r"\d+\.?\d*", text)]


def extract_named_entities(text: str) -> list[str]:
    """抽取named、实体相关内容，服务当前模块的内部流程。"""
    entities = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    return list(set(entities))


def cross_check_claim(agent_result: AgentResult, all_chunks: dict) -> ClaimCrossCheckResult:
    """处理 `cross_check_claim` 的内部逻辑，围绕 cross、check、声明 完成当前步骤需要的转换或编排。"""
    report = agent_result.report
    claimed = agent_result.is_verified

    if not claimed:
        return ClaimCrossCheckResult(
            claim_id=agent_result.claim_id,
            cross_check_passed=False,
            cross_check_score=0.0,
            mismatches=["agent self-reported as unverified"],
        )

    numbers = extract_numbers(report)
    entities = extract_named_entities(report)

    mismatches = []
    matches = []

    for eid in agent_result.evidence_ids or []:
        chunk = all_chunks.get(eid)
        if not chunk:
            mismatches.append(f"evidence_id={eid}: chunk not found")
            continue
        text = chunk.get("content_with_weight", chunk.get("text", ""))
        text_lower = text.lower()

        for num in numbers:
            if str(num) not in text_lower:
                mismatches.append(f"number {num} not found in chunk {eid}")
            else:
                matches.append(f"number {num} found in chunk {eid}")

        for ent in entities:
            if ent.lower() not in text_lower:
                mismatches.append(f"entity '{ent}' not found in chunk {eid}")

    total = len(matches) + len(mismatches)
    cross_score = len(matches) / max(total, 1) if total > 0 else 0.0
    cross_passed = len(mismatches) < len(matches) * 0.5

    return ClaimCrossCheckResult(
        claim_id=agent_result.claim_id,
        cross_check_passed=cross_passed,
        cross_check_score=cross_score,
        evidence_matches=matches,
        mismatches=mismatches,
    )


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Fusion score
# 说明：═══════════════════════════════════════════════════════════════


def compute_fusion_score(
    agent_results: list[AgentResult],
    cross_check_results: list[ClaimCrossCheckResult],
    mode: ExecutionStrategy,
) -> SufficiencyVerdict:
    """计算fusion、score相关内容，服务当前模块的内部流程。"""
    # 说明：Signal A: agent self-assessment
    verified_count = sum(1 for r in agent_results if r.is_verified)
    agent_score = verified_count / max(len(agent_results), 1)

    # 说明：Signal B: cross-check
    passed_count = sum(1 for r in cross_check_results if r.cross_check_passed)
    cross_score = passed_count / max(len(cross_check_results), 1)

    # 说明：Fusion strategy by mode
    fusion = {
        "ultra": lambda a, c: min(a, c),
        "high": lambda a, c: (a + c) / 2,
        "medium": lambda a, c: max(a, c),
        "low": lambda a, c: max(a, c),
    }.get(mode.label, lambda a, c: max(a, c))
    fusion_score = fusion(agent_score, cross_score)

    # 说明：Conflict detection
    has_conflicts = any(len(r.mismatches) > 0 for r in cross_check_results)

    # 说明：5-way verdict
    if has_conflicts and fusion_score < mode.partial_threshold:
        status = "CONFLICTING"
    elif fusion_score >= mode.sufficiency_threshold:
        status = "SUFFICIENT"
    elif fusion_score >= mode.partial_threshold:
        status = "USEFUL_BUT_INCOMPLETE"
    elif not any(r.cross_check_passed for r in cross_check_results):
        status = "UNANSWERABLE"
    else:
        status = "INSUFFICIENT"

    missing = [r.claim_id for r in cross_check_results if not r.cross_check_passed]

    return SufficiencyVerdict(
        status=status,
        score=fusion_score,
        agent_score=agent_score,
        cross_score=cross_score,
        claim_assessments=[{"claim_id": r.claim_id, "is_verified": r.cross_check_passed, "score": r.cross_check_score, "mismatches": r.mismatches} for r in cross_check_results],
        has_conflicts=has_conflicts,
        missing_claims=missing,
        feedback=_build_feedback(missing, cross_check_results),
        overall_reason=_format_reason(status, fusion_score, missing),
    )


# 说明：═══════════════════════════════════════════════════════════════
# 辅助函数
# 说明：═══════════════════════════════════════════════════════════════


def _build_feedback(missing: list[str], results: list[ClaimCrossCheckResult]) -> str:
    """构建feedback相关内容，服务当前模块的内部流程。"""
    if not missing:
        return "all claims verified"
    hints = []
    for r in results:
        if not r.cross_check_passed:
            hints.append(f"claim {r.claim_id}: {len(r.mismatches)} mismatch(es)")
    return "missing: " + "; ".join(hints)


def _format_reason(status: str, score: float, missing: list[str]) -> str:
    """格式化reason相关内容，服务当前模块的内部流程。"""
    return f"{status} score={score:.2f} missing={missing}"


def route_sufficiency_verdict(verdict: SufficiencyVerdict, mode_label: str, cycle: int, max_cycles: int) -> tuple:
    """路由充分性、verdict相关内容，服务当前模块的内部流程。"""
    mode = get_mode(mode_label)

    if verdict.status == "SUFFICIENT":
        return ("ANSWER", False)

    if verdict.status == "USEFUL_BUT_INCOMPLETE":
        if mode.requires_selective_gen:
            return ("ANSWER_PARTIAL", False)
        return ("CONTINUE", False)

    if verdict.status == "INSUFFICIENT":
        if cycle >= max_cycles * 0.8:
            return ("ANSWER_PARTIAL", False)
        return ("CONTINUE", True)

    if verdict.status == "CONFLICTING":
        if mode.allows_replan and cycle < max_cycles * 0.5:
            return ("REPLAN", True)
        return ("ANSWER_PARTIAL", False)

    if verdict.status == "UNANSWERABLE":
        if mode.fallback_to_direct_llm:
            return ("FALLBACK_LLM", False)
        return ("ABSTAIN", False)

    return ("CONTINUE", True)
