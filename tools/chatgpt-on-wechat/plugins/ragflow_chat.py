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
模块名称：chatgpt-on-wechat 的 RAGFlow 对话插件模块。
================================================================================

【这个文件是干什么的？】
  模块名称：chatgpt-on-wechat 的 RAGFlow 对话插件模块。
  主要职责：监听文本消息事件，把用户输入转发到 RAGFlow API，并将返回答案封装为插件回复。
  关键组成：模块包含插件类 `RAGFlowChat`，其内部维护用户会话与 RAGFlow conversation 的映射关系。
  使用说明：在 chatgpt-on-wechat 的插件系统中注册本模块后，文本消息会自动走向 RAGFlow 完成问答。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import logging
import requests
from bridge.context import ContextType  # 导入上下文类型枚举，用于筛选文本消息。
from bridge.reply import Reply, ReplyType  # 导入回复对象与回复类型。
from plugins import Plugin, register  # 导入插件基类和注册装饰器。
from plugins.event import Event, EventContext, EventAction  # 导入事件、事件上下文和事件动作定义。


@register(name="RAGFlowChat", desc="Use RAGFlow API to chat", version="1.0", author="Your Name")
class RAGFlowChat(Plugin):
    """把 chatgpt-on-wechat 的文本对话桥接到 RAGFlow API。"""

    def __init__(self):
        """初始化插件配置、事件处理器与会话缓存。"""
        super().__init__()
        # 读取插件配置，后续调用 RAGFlow API 时需要使用其中的鉴权与地址信息。
        self.cfg = self.load_config()
        # 绑定文本消息处理函数，使收到消息时会进入本插件逻辑。
        self.handlers[Event.ON_HANDLE_CONTEXT] = self.on_handle_context
        # 按用户保存 conversation_id，避免每条消息都创建新会话。
        self.conversations = {}
        logging.info("[RAGFlowChat] Plugin initialized")

    def on_handle_context(self, e_context: EventContext):
        """处理文本消息事件，并把回复写回事件上下文。"""
        context = e_context["context"]
        if context.type != ContextType.TEXT:
            return  # 仅处理文本消息，其他类型直接忽略。

        user_input = context.content.strip()
        session_id = context["session_id"]

        # 调用 RAGFlow API 获取回复内容。
        reply_text = self.get_ragflow_reply(user_input, session_id)
        if reply_text:
            reply = Reply()
            reply.type = ReplyType.TEXT
            reply.content = reply_text
            e_context["reply"] = reply
            e_context.action = EventAction.BREAK_PASS  # 拦截默认处理流程，直接使用本插件返回结果。
        else:
            # 如果没有拿到有效回复，则继续交给后续插件或默认逻辑处理。
            e_context.action = EventAction.CONTINUE

    def get_ragflow_reply(self, user_input, session_id):
        """调用 RAGFlow API 创建或复用会话，并获取回答文本。"""
        # 从插件配置中读取 API key 与 RAGFlow 服务地址。
        api_key = self.cfg.get("api_key")
        host_address = self.cfg.get("host_address")
        user_id = session_id  # 直接复用 session_id 作为用户标识，保证同一会话命中同一个 conversation。

        if not api_key or not host_address:
            logging.error("[RAGFlowChat] Missing configuration")
            return "The plugin configuration is incomplete. Please check the configuration."

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        # 第一步：先查找已有 conversation_id，没有则向 RAGFlow 新建会话。
        conversation_id = self.conversations.get(user_id)
        if not conversation_id:
            # 当前用户还没有会话记录，因此先向后端申请新的 conversation。
            url_new_conversation = f"http://{host_address}/v1/api/new_conversation"
            params_new_conversation = {"user_id": user_id}
            try:
                response = requests.get(url_new_conversation, headers=headers, params=params_new_conversation)
                logging.debug(f"[RAGFlowChat] New conversation response: {response.text}")
                if response.status_code == 200:
                    data = response.json()
                    if data.get("code") == 0:
                        conversation_id = data["data"]["id"]
                        self.conversations[user_id] = conversation_id
                    else:
                        logging.error(f"[RAGFlowChat] Failed to create conversation: {data.get('message')}")
                        return f"Sorry, unable to create a conversation: {data.get('message')}"
                else:
                    logging.error(f"[RAGFlowChat] HTTP error when creating conversation: {response.status_code}")
                    return f"Sorry, unable to connect to RAGFlow API (create conversation). HTTP status code: {response.status_code}"
            except Exception as e:
                logging.exception("[RAGFlowChat] Exception when creating conversation")
                return f"Sorry, an internal error occurred: {str(e)}"

        # 第二步：把用户消息发送到已有会话中，并读取模型回答。
        url_completion = f"http://{host_address}/v1/api/completion"
        payload_completion = {"conversation_id": conversation_id, "messages": [{"role": "user", "content": user_input}], "quote": False, "stream": False}

        try:
            response = requests.post(url_completion, headers=headers, json=payload_completion)
            logging.debug(f"[RAGFlowChat] Completion response: {response.text}")
            if response.status_code == 200:
                data = response.json()
                if data.get("code") == 0:
                    answer = data["data"]["answer"]
                    return answer
                else:
                    logging.error(f"[RAGFlowChat] Failed to get answer: {data.get('message')}")
                    return f"Sorry, unable to get a reply: {data.get('message')}"
            else:
                logging.error(f"[RAGFlowChat] HTTP error when getting answer: {response.status_code}")
                return f"Sorry, unable to connect to RAGFlow API (get reply). HTTP status code: {response.status_code}"
        except Exception as e:
            logging.exception("[RAGFlowChat] Exception when getting answer")
            return f"Sorry, an internal error occurred: {str(e)}"
