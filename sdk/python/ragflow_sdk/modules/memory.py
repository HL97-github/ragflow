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
定义记忆体资源对象，封装记忆配置读取、消息列表查询和消息状态维护能力
================================================================================

【这个文件是干什么的？】
    定义记忆体资源对象，封装记忆配置读取、消息列表查询和消息状态维护能力。

    提供 `Memory` 类，通过 SDK 客户端访问记忆体与消息相关接口，并将响应结果映射为对象属性。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    通常由 `RAGFlow.create_memory()` 或 `RAGFlow.list_memory()` 返回，再通过实例方法查询配置或维护消息。

    本模块返回的消息列表和内容保持服务端原始结构，调用方需根据业务自行解释字段含义。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

from .base import Base


class Memory(Base):
    """表示一个记忆体资源。"""

    def __init__(self, rag, res_dict):
        """初始化记忆体对象并填充默认属性。"""
        self.id = ""
        self.name = ""
        self.avatar = None
        self.tenant_id = None
        self.owner_name = ""
        self.memory_type = ["raw"]
        self.storage_type = "table"
        self.embd_id = ""
        self.llm_id = ""
        self.permissions = "me"
        self.description = ""
        self.memory_size = 5 * 1024 * 1024
        self.forgetting_policy = "FIFO"
        self.temperature = (0.5,)
        self.system_prompt = ""
        self.user_prompt = ""
        for k in list(res_dict.keys()):
            if k not in self.__dict__:
                res_dict.pop(k)
        super().__init__(rag, res_dict)

    def update(self, update_dict: dict):
        """更新当前记忆体的配置。"""
        res = self.put(f"/memories/{self.id}", update_dict)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        self._update_from_dict(self.rag, res.get("data", {}))
        return self

    def get_config(self):
        """获取并刷新当前记忆体的详细配置。"""
        res = self.get(f"/memories/{self.id}/config")
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        self._update_from_dict(self.rag, res.get("data", {}))
        return self

    def list_memory_messages(self, agent_id: str | list[str] = None, keywords: str = None, page: int = 1, page_size: int = 50):
        """分页查询当前记忆体中的消息。"""
        params = {"agent_id": agent_id, "keywords": keywords, "page": page, "page_size": page_size}
        res = self.get(f"/memories/{self.id}", params)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        return res["data"]

    def forget_message(self, message_id: int):
        """删除指定记忆消息。"""
        res = self.rm(f"/messages/{self.id}:{message_id}", {})
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        return True

    def update_message_status(self, message_id: int, status: bool):
        """更新指定记忆消息的启用状态。"""
        update_message = {"status": status}
        res = self.put(f"/messages/{self.id}:{message_id}", update_message)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        return True

    def get_message_content(self, message_id: int) -> dict:
        """获取指定记忆消息的完整内容。"""
        res = self.get(f"/messages/{self.id}:{message_id}/content")
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])
        return res["data"]
