"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `types` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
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

from dataclasses import dataclass, field
from typing import Any, Literal


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Route
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class RouteDecision:
    """封装 路由、decision 相关能力，作为当前模块的核心对象之一。"""
    question: str
    thinking_mode: str
    question_type: str  # 说明：factual | comparative | analytical | procedural | exploratory | verification | summarization
    requires_decomposition: bool
    suggests_compilation: str | None
    execution_strategy: str
    reasoning: str = ""


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Thinking Mode
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class ExecutionStrategy:
    """封装 execution、strategy 相关能力，作为当前模块的核心对象之一。"""
    label: Literal["low", "medium", "high", "ultra"]
    execution_strategy: Literal["direct_search", "decompose_and_search", "agentic_research", "deep_research"]
    requires_decomposition: bool
    requires_agent_loop: bool
    requires_sufficiency_judge: bool
    requires_selective_gen: bool
    allows_dynamic_claims: bool
    allows_replan: bool
    max_orchestrator_cycles: int
    max_agent_cycles: int
    max_parallel_agents: int
    available_tools: list[str]
    sufficiency_threshold: float
    partial_threshold: float
    fallback_to_direct_llm: bool


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Plan & Claims
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class ClaimTarget:
    """封装 声明、目标 相关能力，作为当前模块的核心对象之一。"""
    claim_id: str
    description: str
    priority: int = 0
    is_verified: bool = False
    confidence: float = 0.0
    suggested_tools: list[str] = field(default_factory=list)
    agent_result: dict | None = None


@dataclass
class WorkflowPlan:
    """封装 workflow、规划 相关能力，作为当前模块的核心对象之一。"""
    plan_type: str  # 说明：direct | fact_decomposition | comparative_decomposition | procedural_decomposition | exploratory_decomposition
    claims: list[ClaimTarget]
    max_iterations: int


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Agent Result
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class AgentResult:
    """封装 agent、result 相关能力，作为当前模块的核心对象之一。"""
    claim_id: str
    report: str
    is_verified: bool
    confidence: float
    evidence_ids: list[int] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    discovered_claims: list[str] = field(default_factory=list)


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Cross Check
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class ClaimCrossCheckResult:
    """封装 声明、cross、check、result 相关能力，作为当前模块的核心对象之一。"""
    claim_id: str
    cross_check_passed: bool
    cross_check_score: float
    evidence_matches: list[str] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Sufficiency Verdict
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class SufficiencyVerdict:
    """封装 充分性、verdict 相关能力，作为当前模块的核心对象之一。"""
    status: str  # 说明：SUFFICIENT | USEFUL_BUT_INCOMPLETE | INSUFFICIENT | CONFLICTING | UNANSWERABLE
    score: float
    agent_score: float
    cross_score: float
    claim_assessments: list[dict]
    has_conflicts: bool
    missing_claims: list[str]
    feedback: str
    overall_reason: str


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Pipeline
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class ToolResult:
    """封装 工具、result 相关能力，作为当前模块的核心对象之一。"""
    chunks: list[dict]
    metadata: dict = field(default_factory=dict)
    error: str | None = None


# 说明：═══════════════════════════════════════════════════════════════
# 说明：Orchestrator Context
# 说明：═══════════════════════════════════════════════════════════════


@dataclass
class OrchestratorContext:
    """封装 orchestrator、上下文 相关能力，作为当前模块的核心对象之一。"""
    question: str
    claims: list[ClaimTarget]
    mode: str
    iteration: int = 0
    current_phase: str = "locate"
    agent_results: dict[str, Any] = field(default_factory=dict)
    verdict: SufficiencyVerdict | None = None
    history: list[dict] = field(default_factory=list)
    _last_entity: str | None = None

    @property
    def last_entity(self) -> str | None:
        """处理 `last_entity` 的内部逻辑，围绕 last、实体 完成当前步骤需要的转换或编排。"""
        return self._last_entity

    @property
    def current_claim(self) -> str | None:
        """处理 `current_claim` 的内部逻辑，围绕 current、声明 完成当前步骤需要的转换或编排。"""
        unverified = [c for c in self.claims if not c.is_verified]
        return unverified[0].description if unverified else None

    def has_any_chunks(self) -> bool:
        """判断 any、分块 是否满足当前流程约束，并返回对应结论。"""
        return any(r.get("evidence_ids") for r in self.agent_results.values())

    def record_fallback(self, tool_name: str, fallback_from: str | None = None):
        """处理 `record_fallback` 的内部逻辑，围绕 record、fallback 完成当前步骤需要的转换或编排。"""
        pass
