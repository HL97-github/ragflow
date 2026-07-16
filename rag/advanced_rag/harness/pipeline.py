"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `pipeline` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import time
import logging
from typing import Any

from rag.advanced_rag.harness.types import ToolResult
from rag.advanced_rag.harness.tools.registry import TOOL_REGISTRY

_LOG = logging.getLogger(__name__)


class Pipeline:
    """封装 pipeline 相关能力，作为当前模块的核心对象之一。"""

    def __init__(self, rag_tools, compilation_map: dict[str, set[str]] | None = None):
        """初始化 `Pipeline` 实例，保存后续执行所需的配置、依赖与运行状态。"""
        self.tools = rag_tools
        self.compilation_map = compilation_map or {}
        self.trace: list[dict] = []

    async def execute(self, tool_name: str, **kwargs) -> ToolResult:
        """处理 `execute` 的内部逻辑，围绕 execute 完成当前步骤需要的转换或编排。"""
        tool = TOOL_REGISTRY.get(tool_name)
        if not tool:
            return ToolResult(chunks=[], metadata={}, error=f"Unknown tool: {tool_name}")

        fn = tool.get("fn")
        if not fn:
            return ToolResult(chunks=[], metadata={}, error=f"Tool {tool_name} has no executor")

        start = time.time()
        try:
            raw = await fn(self.tools, **kwargs)
            elapsed = time.time() - start
            self.trace.append({"tool": tool_name, "args": kwargs, "elapsed": elapsed, "success": True})
            result = self._normalize(raw)
            # 说明：Feed the shared citation pool: agent searches go through the
            # 说明：pipeline, so without this their evidence never reaches kbinfos and
            # 说明：the final answer has nothing to cite.
            self._merge_into_kbinfos(result)
            return result
        except Exception as e:
            elapsed = time.time() - start
            _LOG.exception("Pipeline.execute(%s) failed", tool_name)
            self.trace.append({"tool": tool_name, "args": kwargs, "elapsed": elapsed, "success": False, "error": str(e)})
            return ToolResult(chunks=[], metadata={}, error=str(e))

    def available_tools(self, mode_tools: list[str]) -> list[dict]:
        """处理 `available_tools` 的内部逻辑，围绕 available、tools 完成当前步骤需要的转换或编排。"""
        names = filter_available_tools(mode_tools, self.compilation_map)
        defs = []
        for name in names:
            tool = TOOL_REGISTRY.get(name)
            if tool and tool.get("function_schema"):
                defs.append(tool["function_schema"])
        return defs

    def get_chunks(self, evidence_ids: list[int]) -> dict[int, dict]:
        """获取分块相关信息，供当前流程继续使用。"""
        result = {}
        chunks = self.tools.kbinfos.get("chunks", [])
        for eid in evidence_ids:
            if 0 <= eid < len(chunks):
                result[eid] = chunks[eid]
        return result

    def get_trace(self) -> list[dict]:
        """获取trace相关信息，供当前流程继续使用。"""
        return list(self.trace)

    # 说明：── Private ──

    def _merge_into_kbinfos(self, result: ToolResult) -> None:
        """合并into、kbinfos相关内容，服务当前模块的内部流程。"""
        if not result or not result.chunks:
            return
        kb = self.tools.kbinfos
        seen = {c.get("chunk_id") or c.get("id") or id(c) for c in kb.get("chunks", [])}
        for c in result.chunks:
            k = c.get("chunk_id") or c.get("id") or id(c)
            if k in seen:
                continue
            seen.add(k)
            kb.setdefault("chunks", []).append(c)
        aggs = result.metadata.get("aggs") if isinstance(result.metadata, dict) else None
        if aggs:
            dseen = {d.get("doc_id") for d in kb.get("doc_aggs", [])}
            for d in aggs:
                if d.get("doc_id") in dseen:
                    continue
                dseen.add(d.get("doc_id"))
                kb.setdefault("doc_aggs", []).append(d)

    @staticmethod
    def _normalize(raw: Any) -> ToolResult:
        """处理 `_normalize` 的内部逻辑，围绕 normalize 完成当前步骤需要的转换或编排。"""
        if isinstance(raw, ToolResult):
            return raw
        if isinstance(raw, dict):
            return ToolResult(
                chunks=raw.get("chunks", []),
                metadata={"aggs": raw.get("doc_aggs", []), "answer": raw.get("answer", "")},
            )
        if isinstance(raw, list):
            return ToolResult(chunks=raw, metadata={})
        return ToolResult(chunks=[], metadata={"raw": str(raw)})


def filter_available_tools(tool_names: list[str], compilation_map: dict[str, set[str]]) -> list[str]:
    """处理 `filter_available_tools` 的内部逻辑，围绕 过滤、available、tools 完成当前步骤需要的转换或编排。"""
    available = []
    for name in tool_names:
        tool = TOOL_REGISTRY.get(name)
        if not tool:
            continue
        if tool.get("requires_compilation"):
            comp_type = tool.get("compilation_type")
            if comp_type and not any(comp_type in comps for comps in compilation_map.values()):
                continue
        available.append(name)
    return available
