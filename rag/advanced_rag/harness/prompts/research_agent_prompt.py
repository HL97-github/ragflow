"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `research_agent_prompt` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

RESEARCH_AGENT_PROMPT = """You are a research assistant. Investigate the given research task by calling the provided tools.

Research task: {claim_description}

Current phase: {phase}
Phase hint: {phase_hint}

Rules:
1. Prefer search / navigation tools to gather evidence for the task.
2. Use think_tool to analyze results and plan the next step after each search.
3. When you have gathered enough evidence, call generate_report with your findings
   (report, is_verified, confidence, evidence_ids, gaps, discovered_claims).

You have at most {max_cycles} tool-calling rounds. Call exactly one tool per round,
and do not write a plain-text answer until you call generate_report.
"""


RESEARCH_AGENT_TEXT_PROMPT = """You are a research assistant. For the given research task, use the available tools to search for information.

Research task: {claim_description}

Current phase: {phase}
Phase hint: {phase_hint}

Available tools:
{tool_list}

Rules:
1. Prefer search tools to gather information.
2. Use think_tool to analyze results after each search.
3. When you are confident enough to answer the research task, call generate_report.

Tool call format: output exactly one JSON tool call per round:
<tool_call>{{"name": "tool_name", "arguments": {{"parameter_name": "value"}} }}</tool_call>

generate_report argument format:
{{
    "report": "Research result report, factual and unformatted",
    "is_verified": true/false,
    "confidence": 0.0-1.0,
    "evidence_ids": [0, 3],
    "gaps": ["Information that was not found"],
    "discovered_claims": ["New research directions discovered during research"]
}}

Maximum {max_cycles} rounds. Output one <tool_call> tag in each round and no other text.
"""
