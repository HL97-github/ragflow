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
  关键对象：关键对象通常包括 `think_log` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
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

import contextvars
import logging
from typing import Callable

# 按请求隔离的输出接收器: a callable(str) that forwards one log line, or None when no
# 说明：agentic turn is streaming in the current context.
_think_log_sink: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "think_log_sink", default=None
)

# 只转发这些日志命名空间中带方括号标签的 INFO 日志。
_SCOPED_PREFIXES = ("rag.advanced_rag", "rag.llm.chat_model", "rag.llm.tool_decorator")

_installed = False


class ThinkLogHandler(logging.Handler):
    """封装 think、log、handler 相关能力，作为当前模块的核心对象之一。"""

    def emit(self, record: logging.LogRecord) -> None:
        """输出``相关内容，服务当前模块的内部流程。"""
        sink = _think_log_sink.get()
        if sink is None:
            return
        name = record.name or ""
        if not name.startswith(_SCOPED_PREFIXES):
            return
        try:
            msg = record.getMessage()
        except Exception:
            return
        # 只处理带方括号标签的进度日志 ("[Hybrid search] ...").
        if not msg or not msg.lstrip().startswith("["):
            return
        try:
            sink("<br>"+msg.strip())
        except Exception:
            # 绝不能让思考日志转发破坏请求流程或日志系统
            # 本身的稳定性。
            pass


def install_think_log_handler() -> None:
    """处理 `install_think_log_handler` 的内部逻辑，围绕 install、think、log、handler 完成当前步骤需要的转换或编排。"""
    global _installed
    if _installed:
        return
    handler = ThinkLogHandler(level=logging.INFO)
    logging.getLogger().addHandler(handler)
    _installed = True


def set_think_log_sink(sink: Callable[[str], None] | None):
    """设置think、log、sink相关数据，保持当前流程状态与存储结果一致。"""
    return _think_log_sink.set(sink)


def reset_think_log_sink(token) -> None:
    """处理 `reset_think_log_sink` 的内部逻辑，围绕 reset、think、log、sink 完成当前步骤需要的转换或编排。"""
    try:
        _think_log_sink.reset(token)
    except Exception:
        pass
