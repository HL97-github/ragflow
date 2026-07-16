#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
  关键对象：关键对象通常包括 `__init__` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from .tree_structured_query_decomposition_retrieval import TreeStructuredQueryDecompositionRetrieval as DeepResearcher
from .harness.config import THINKING_MODES, get_mode
from .harness.types import RouteDecision, ExecutionStrategy, ClaimTarget, WorkflowPlan, SufficiencyVerdict


__all__ = [
    "DeepResearcher",
    "THINKING_MODES",
    "get_mode",
    "RouteDecision",
    "ExecutionStrategy",
    "ClaimTarget",
    "WorkflowPlan",
    "SufficiencyVerdict",
]
