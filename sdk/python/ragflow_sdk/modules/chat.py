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
定义聊天助手资源对象，封装助手配置更新与会话管理能力
================================================================================

【这个文件是干什么的？】
    定义聊天助手资源对象，封装助手配置更新与会话管理能力。

    提供 `Chat` 类，通过 SDK 客户端访问聊天助手相关接口，并将返回结果包装为会话对象。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    通常由 `RAGFlow.create_chat()` 或 `RAGFlow.get_chat()` 返回，再调用实例方法创建、查询或删除会话。

    本模块只负责请求封装与结果映射；接口调用失败时会直接抛出异常。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

from .base import Base
from .session import Session


class Chat(Base):
    """表示一个聊天助手资源。"""

    def __init__(self, rag, res_dict):
        """初始化聊天助手对象并填充默认属性。"""
        self.id = ""
        self.name = "assistant"
        self.icon = ""
        self.dataset_ids = []
        self.llm_id = None
        self.llm_setting = {}
        self.prompt_config = {}
        self.similarity_threshold = 0.2
        self.vector_similarity_weight = 0.3
        self.top_n = 6
        self.top_k = 1024
        self.rerank_id = ""
        super().__init__(rag, res_dict)

    def update(self, update_message: dict):
        """更新当前聊天助手的配置。"""
        if not isinstance(update_message, dict):
            raise Exception("ValueError('`update_message` must be a dict')")
        res = self.patch(f"/chats/{self.id}", update_message)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])

    def create_session(self, name: str = "New session") -> Session:
        """为当前聊天助手创建新会话。"""
        res = self.post(f"/chats/{self.id}/sessions", {"name": name})
        res = res.json()
        if res.get("code") == 0:
            return Session(self.rag, res["data"])
        raise Exception(res.get("message"))

    def list_sessions(self, page: int = 1, page_size: int = 30, orderby: str = "create_time", desc: bool = True, id: str = None, name: str = None, user_id: str = None) -> list[Session]:
        """分页列出当前聊天助手下的会话。"""
        res = self.get(f"/chats/{self.id}/sessions", {"page": page, "page_size": page_size, "orderby": orderby, "desc": desc, "id": id, "name": name, "user_id": user_id})
        res = res.json()
        if res.get("code") == 0:
            result_list = []
            for data in res["data"]:
                result_list.append(Session(self.rag, data))
            return result_list
        raise Exception(res["message"])

    def delete_sessions(self, ids: list[str] | None = None, delete_all: bool = False):
        """删除指定会话，或按标志删除全部会话。"""
        res = self.rm(f"/chats/{self.id}/sessions", {"ids": ids, "delete_all": delete_all})
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res.get("message"))
