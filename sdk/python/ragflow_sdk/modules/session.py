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
定义会话与消息资源对象，封装聊天/智能体问答请求、流式响应解析和会话更新能力
================================================================================

【这个文件是干什么的？】
    定义会话与消息资源对象，封装聊天/智能体问答请求、流式响应解析和会话更新能力。

    提供 `Session` 与 `Message` 两个类，处理聊天会话、智能体会话以及响应内容的结构化包装。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    调用方通常先通过 `Chat.create_session()` 或 `Agent.create_session()` 获取 `Session`，再调用 `ask()` 发起对话。

    流式模式下会逐行解析 SSE 响应；若响应内容不是合法 JSON，本模块会直接跳过该行继续处理。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

import json
import logging

from .base import Base

logger = logging.getLogger(__name__)


class Session(Base):
    """表示聊天助手或智能体的一次对话会话。"""

    def __init__(self, rag, res_dict):
        """初始化会话对象，并根据字段判断会话类型。"""
        self.id = None
        self.name = "New session"
        self.messages = [{"role": "assistant", "content": "Hi! I am your assistant, can I help you?"}]
        for key, value in res_dict.items():
            if key == "chat_id" and value is not None:
                self.chat_id = None
                self.__session_type = "chat"
            if key == "agent_id" and value is not None:
                self.agent_id = None
                self.__session_type = "agent"
        super().__init__(rag, res_dict)

    def ask(
        self,
        question="",
        stream=False,
        inputs=None,
        release=None,
        return_trace=None,
        **kwargs,
    ):
        """
        功能概述：
            向当前会话发送问题，并以生成器形式返回消息对象。

        参数说明：
            `question` 为提问内容；`stream` 控制是否使用流式响应；`inputs`、`release`、`return_trace` 主要用于智能体会话。

        返回结果：
            非流式模式下返回一次完整回答；流式模式下逐步产出 `Message` 对象，直到服务端结束输出。

        注意事项：
            `inputs` 需遵循 Begin 组件变量结构；当响应中出现非 JSON 行时会自动跳过，不影响后续解析。
        """
        if inputs is not None:
            kwargs["inputs"] = inputs
        if release is not None:
            kwargs["release"] = release
        if return_trace is not None:
            kwargs["return_trace"] = return_trace

        if inputs is not None or release is not None or return_trace is not None:
            logger.debug(
                "Session.ask explicit-params session_type=%s session_id=%s input_keys=%s release=%s return_trace=%s",
                self.__session_type,
                getattr(self, "id", None),
                list(inputs.keys()) if isinstance(inputs, dict) else None,
                release,
                return_trace,
            )

        if self.__session_type == "agent":
            res = self._ask_agent(question, stream, **kwargs)
        elif self.__session_type == "chat":
            res = self._ask_chat(question, stream, **kwargs)
        else:
            raise Exception(f"Unknown session type: {self.__session_type}")

        if stream:
            for line in res.iter_lines(decode_unicode=True):
                if not line:
                    continue  # 跳过空白行。
                line = line.strip()
                if line.startswith("data:"):
                    content = line[len("data:") :].strip()
                    if content == "[DONE]":
                        break  # 流式输出已结束。
                else:
                    content = line

                try:
                    json_data = json.loads(content)
                except json.JSONDecodeError:
                    continue  # 跳过无法解析为 JSON 的行。

                event = json_data.get("event", None)
                if event and event != "message":
                    continue

                if (self.__session_type == "agent" and event == "message_end") or (self.__session_type == "chat" and json_data.get("data") is True):
                    return
                if self.__session_type == "agent":
                    yield self._structure_answer(json_data)
                else:
                    yield self._structure_answer(json_data["data"])
        else:
            try:
                json_data = res.json()
            except ValueError:
                raise Exception(f"Invalid response {res}")
            yield self._structure_answer(json_data["data"])

    def _structure_answer(self, json_data):
        """将响应字典转换为统一的 `Message` 对象。"""
        answer = ""
        if self.__session_type == "agent":
            answer = json_data["data"]["content"]
        elif self.__session_type == "chat":
            answer = json_data["answer"]
        reference = json_data.get("reference", {})
        temp_dict = {"content": answer, "role": "assistant"}
        if reference and "chunks" in reference:
            chunks = reference["chunks"]
            temp_dict["reference"] = chunks
        message = Message(self.rag, temp_dict)
        return message

    def _ask_chat(self, question: str, stream: bool, **kwargs):
        """向聊天助手会话发送问答请求。"""
        json_data = {"question": question, "stream": stream, "session_id": self.id}
        json_data.update(kwargs)
        res = self.post(f"/chats/{self.chat_id}/completions", json_data, stream=stream)
        return res

    def _ask_agent(self, question: str, stream: bool, **kwargs):
        """向智能体会话发送问答请求。"""
        json_data = {
            "agent_id": self.agent_id,
            "query": question,
            "stream": stream,
            "session_id": self.id,
            "openai-compatible": False,
        }
        json_data.update(kwargs)
        res = self.post("/agents/chat/completions", json_data, stream=stream)
        return res

    def update(self, update_message):
        """更新聊天会话的可编辑字段。"""
        res = self.patch(f"/chats/{self.chat_id}/sessions/{self.id}", update_message)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res.get("message"))


class Message(Base):
    """表示一次回答中的单条消息。"""

    def __init__(self, rag, res_dict):
        """初始化消息对象并填充默认属性。"""
        self.content = "Hi! I am your assistant, can I help you?"
        self.reference = None
        self.role = "assistant"
        self.prompt = None
        self.id = None
        super().__init__(rag, res_dict)
