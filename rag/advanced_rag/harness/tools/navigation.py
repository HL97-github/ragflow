"""
================================================================================
功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用…
================================================================================

【这个文件是干什么的？】
  功能概述：负责高级 RAG harness 编排能力，服务路由、规划、工具调用与证据组织流程。
  核心流程：主要流程围绕工作流计划、执行策略、工具注册与上下文汇总展开。
  关键对象：关键对象通常包括 `navigation` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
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

_LOG = logging.getLogger(__name__)


async def toc_navigate(tools, topic: str, doc_scope: list[str] | None = None) -> dict:
    """处理 `toc_navigate` 的内部逻辑，围绕 toc、navigate 完成当前步骤需要的转换或编排。"""
    _LOG.info("toc_navigate called for topic=%s", topic)
    # 说明：TODO: replace with actual TOC navigation when compilation layer is ready
    # 说明：For now, fallback to hybrid search
    from rag.advanced_rag.harness.tools.search import hybrid_search

    return await hybrid_search(tools, query=topic, doc_scope=doc_scope)


async def page_index_navigate(tools, topic: str, kb_ids: list[str] | None = None) -> dict:
    """处理 `page_index_navigate` 的内部逻辑，围绕 页面、index、navigate 完成当前步骤需要的转换或编排。"""
    _LOG.info("page_index_navigate called for topic=%s", topic)
    from rag.advanced_rag.harness.tools.search import hybrid_search

    return await hybrid_search(tools, query=topic, kb_ids=kb_ids)


async def mindmap_navigate(tools, concept: str, kb_ids: list[str] | None = None) -> dict:
    """处理 `mindmap_navigate` 的内部逻辑，围绕 mindmap、navigate 完成当前步骤需要的转换或编排。"""
    _LOG.info("mindmap_navigate called for concept=%s", concept)
    from rag.advanced_rag.harness.tools.search import hybrid_search

    return await hybrid_search(tools, query=concept, kb_ids=kb_ids)
