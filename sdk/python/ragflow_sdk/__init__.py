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
暴露 RAGFlow Python SDK 的对外入口与常用资源类型
================================================================================

【这个文件是干什么的？】
    暴露 RAGFlow Python SDK 的对外入口与常用资源类型。

    初始化包级类型检查能力，并导出 `RAGFlow`、数据集、会话、文档、分块、智能体和记忆体等核心类。

【在项目中的角色】
  - 作为 Python SDK 包入口，集中导出外部最常用的客户端与资源类型。

【几个初学者需要知道的概念】
    业务代码通常通过 `import ragflow_sdk` 或 `from ragflow_sdk import RAGFlow` 的形式使用本包。

    `__version__` 会从已安装包元数据中读取，因此需在可解析包信息的环境下访问。

【谁调用它？】
  - 由 SDK 使用者通过 `from ragflow_sdk import ...` 直接导入。
================================================================================
"""

from beartype.claw import beartype_this_package

beartype_this_package()

import importlib.metadata

from .ragflow import RAGFlow
from .modules.dataset import DataSet
from .modules.chat import Chat
from .modules.session import Session
from .modules.document import Document
from .modules.chunk import Chunk
from .modules.agent import Agent
from .modules.memory import Memory

__version__ = importlib.metadata.version("ragflow_sdk")

__all__ = ["RAGFlow", "DataSet", "Chat", "Session", "Document", "Chunk", "Agent", "Memory"]
