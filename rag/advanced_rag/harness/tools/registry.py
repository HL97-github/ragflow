"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `registry` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from typing import Any

# Tool registry: tool_name -> {metadata, function_schema, fn}
# 说明：'fn' filled at registration time; schema used for LLM tool definitions.
TOOL_REGISTRY: dict[str, dict[str, Any]] = {}

# 说明：Executor interface
# 说明：Each tool registers a callable with signature:
#   async def fn(tools, **kwargs) -> dict # {"chunks": [...], ...}


def register_tool(name: str, schema: dict, fn: callable, requires_compilation: bool = False, compilation_type: str | None = None, processing_time: str = "fast") -> None:
    """处理 `register_tool` 的内部逻辑，围绕 register、工具 完成当前步骤需要的转换或编排。"""
    TOOL_REGISTRY[name] = {
        "name": name,
        "function_schema": schema,
        "fn": fn,
        "requires_compilation": requires_compilation,
        "compilation_type": compilation_type,
        "processing_time": processing_time,
    }


def get_tool(tool_name: str) -> dict | None:
    """获取工具相关信息，供当前流程继续使用。"""
    return TOOL_REGISTRY.get(tool_name)


def get_function_schemas(tool_names: list[str]) -> list[dict]:
    """获取function、schemas相关信息，供当前流程继续使用。"""
    return [TOOL_REGISTRY[n]["function_schema"] for n in tool_names if n in TOOL_REGISTRY]


# 说明：Common schema builders

def _search_schema(name: str, desc: str) -> dict:
    """搜索模式相关信息，供当前流程继续使用。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "the original user's question."},
                    "keywords": {"type": "string", "description": "the keywords used for searching split by space or ','."},
                },
                "required": ["query"],
            },
        },
    }


def _navigate_schema(name: str, desc: str) -> dict:
    """处理 `_navigate_schema` 的内部逻辑，围绕 navigate、模式 完成当前步骤需要的转换或编排。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "navigate by topic"},
                },
                "required": ["topic"],
            },
        },
    }


def _inspector_schema(name: str, desc: str, props: dict = None) -> dict:
    """处理 `_inspector_schema` 的内部逻辑，围绕 inspector、模式 完成当前步骤需要的转换或编排。"""
    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props
                or {
                    "chunk_id": {"type": "string", "description": "chunk ID"},
                },
                "required": list((props or {"chunk_id": {}}).keys()),
            },
        },
    }
    return schema


def _think_schema() -> dict:
    """处理 `_think_schema` 的内部逻辑，围绕 think、模式 完成当前步骤需要的转换或编排。"""
    return {
        "type": "function",
        "function": {
            "name": "think_tool",
            "description": "Internal reasoning. Analyze the collected results and plan the next step. Do not output final user-facing content while reasoning.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Reasoning content: what has been found, what is still missing, and what to do next.",
                    },
                },
                "required": ["reasoning"],
            },
        },
    }


def _generate_report_schema() -> dict:
    """处理 `_generate_report_schema` 的内部逻辑，围绕 generate、报告、模式 完成当前步骤需要的转换或编排。"""
    return {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Call when the research is complete. Output the research report and claim-level verification results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "report": {"type": "string", "description": "Research result report, factual and unformatted."},
                    "is_verified": {"type": "boolean", "description": "Whether sufficient evidence was found."},
                    "confidence": {"type": "number", "description": "Confidence from 0 to 1."},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Referenced chunk IDs.",
                    },
                    "gaps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Information that was not found.",
                    },
                    "discovered_claims": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "New research directions discovered during research.",
                    },
                },
                "required": ["report", "is_verified", "confidence"],
            },
        },
    }
