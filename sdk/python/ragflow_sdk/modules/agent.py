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
定义智能体资源对象，封装智能体会话的创建、查询和删除能力
================================================================================

【这个文件是干什么的？】
    定义智能体资源对象，封装智能体会话的创建、查询和删除能力。

    提供 `Agent` 类及其内部 `Dsl` 类型，用于承载智能体基础信息与 DSL 配置结构。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    通常由 `RAGFlow.list_agents()`、`RAGFlow.get_agent()` 等接口返回，再通过实例方法管理会话。

    `Dsl` 仅用于结构化保存智能体画布配置，本模块不对 DSL 语义做额外校验。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

from .base import Base
from .session import Session


class Agent(Base):
    """表示一个智能体资源。"""

    def __init__(self, rag, res_dict):
        """初始化智能体对象并填充默认属性。"""
        self.id = None
        self.avatar = None
        self.canvas_type = None
        self.description = None
        self.dsl = None
        super().__init__(rag, res_dict)

    class Dsl(Base):
        """表示智能体的 DSL 配置结构。"""

        def __init__(self, rag, res_dict):
            """初始化 DSL 对象并填充默认画布结构。"""
            self.answer = []
            self.components = {"begin": {"downstream": ["Answer:China"], "obj": {"component_name": "Begin", "params": {}}, "upstream": []}}
            self.graph = {
                "edges": [],
                "nodes": [{"data": {"label": "Begin", "name": "begin"}, "id": "begin", "position": {"x": 50, "y": 200}, "sourcePosition": "left", "targetPosition": "right", "type": "beginNode"}],
            }
            self.history = []
            self.messages = []
            self.path = []
            self.reference = []
            super().__init__(rag, res_dict)

    def create_session(self, **kwargs) -> Session:
        """为当前智能体创建新会话。"""
        res = self.post(f"/agents/{self.id}/sessions", json=kwargs)
        res = res.json()
        if res.get("code") == 0:
            return Session(self.rag, res.get("data"))
        raise Exception(res.get("message"))

    def list_sessions(self, page: int = 1, page_size: int = 30, orderby: str = "create_time", desc: bool = True, id: str = None) -> list[Session]:
        """分页列出当前智能体下的会话。"""
        res = self.get(f"/agents/{self.id}/sessions", {"page": page, "page_size": page_size, "orderby": orderby, "desc": desc, "id": id})
        res = res.json()
        if res.get("code") == 0:
            result_list = []
            for data in res.get("data"):
                temp_agent = Session(self.rag, data)
                result_list.append(temp_agent)
            return result_list
        raise Exception(res.get("message"))

    def delete_sessions(self, ids: list[str] | None = None, delete_all: bool = False):
        """删除指定会话，或按标志删除当前智能体的全部会话。"""
        payload = {"ids": ids}
        if delete_all:
            payload["delete_all"] = True
        res = self.rm(f"/agents/{self.id}/sessions", payload)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res.get("message"))
