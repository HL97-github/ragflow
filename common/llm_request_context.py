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
LLM 请求上下文（把会话 / 用户标识透传给上游模型提供方）
================================================================================

【这个文件是干什么的？】
  用 `ContextVar` 保存当前请求对应的 `session_id`、`user_id`，
  让下游 LLM 调用层能把这些标识转发给 OpenAI / OpenRouter 等提供方。

【在项目中的角色】
  - 充当“当前这次模型请求属于谁”的轻量上下文存储。
  - 便于把上游供应商侧的调用记录，关联回 RAGFlow 自己的会话或用户。

【几个初学者需要知道的概念】
  - `contextvars.ContextVar` 适合保存“与当前协程 / 任务相关”的上下文数据。
  - OpenAI 标准请求体里常有 `user` 字段，可用于上游侧的审计和关联。
  - `token` 是 `ContextVar.set()` 返回的回滚凭证，之后可用来 reset。

【谁调用它？】
  - Agent run、聊天模型封装层、需要向上游 LLM 透传终端用户标识的流程。
================================================================================
"""

import contextvars
import logging

llm_request_context: contextvars.ContextVar = contextvars.ContextVar("ragflow_llm_request_context", default=None)


def set_llm_request_context(session_id: str | None = None, user_id: str | None = None):
    """
    安装当前请求标识，并返回可用于回滚的 token。

    通常应在 `finally` 中调用 `reset_llm_request_context(token)`，
    以免上下文泄漏到后续请求。
    """
    ctx = {}
    if session_id:
        ctx["session_id"] = str(session_id)[:128]
    if user_id:
        ctx["user_id"] = str(user_id)[:128]
    # 日志只记录“是否存在”，不直接打印原始标识。
    logging.debug("Installing LLM request context (session=%s, user=%s)", bool(session_id), bool(user_id))
    return llm_request_context.set(ctx or None)


def reset_llm_request_context(token) -> None:
    """按 token 回滚上下文；若回滚失败，则直接清空当前值。"""
    try:
        llm_request_context.reset(token)
    except (ValueError, RuntimeError):
        # 可能发生在不同上下文回滚，或 token 已被消费过时。
        logging.debug("LLM request context reset failed; clearing active context", exc_info=True)
        llm_request_context.set(None)


def current_llm_user() -> str | None:
    """
    返回应转发给上游 provider `user` 字段的标识。

    优先使用 `session_id`，因为它能更精确地关联到具体聊天会话；
    若没有，再回退到 `user_id`。
    """
    ctx = llm_request_context.get()
    if not ctx:
        return None
    return ctx.get("session_id") or ctx.get("user_id") or None
