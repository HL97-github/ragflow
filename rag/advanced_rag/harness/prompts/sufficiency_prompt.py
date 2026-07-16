"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `sufficiency_prompt` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

SUFFICIENCY_JUDGE_PROMPT = """You are an expert judge of information retrieval sufficiency. Decide whether the currently collected evidence is sufficient to answer the question.

Question: {question}

Claim-level evidence:
{evidence_summary}

Judgment tasks:
1. Evaluate each claim one by one and decide whether it has been sufficiently verified.
2. Make an overall judgment about whether the evidence is sufficient to answer the user's question.
3. If it is not sufficient, provide targeted feedback.

Output format (JSON):
{{
    "status": "SUFFICIENT" | "USEFUL_BUT_INCOMPLETE" | "INSUFFICIENT" | "UNANSWERABLE",
    "score": 0.85,
    "claim_assessments": [
        {{
            "claim_id": "c1",
            "is_verified": true,
            "confidence": 0.95,
            "reason": "Consistent data was found in three chunks."
        }}
    ],
    "missing": ["Some data for c2 was not found."],
    "feedback": "Use web_search for c2 to supplement the latest data.",
    "overall_reason": "The main facts are covered, but some details still need supplementation."
}}
"""
