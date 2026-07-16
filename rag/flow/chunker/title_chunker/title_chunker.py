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

"""
================================================================================
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  标题切块节点的入口实现。
  核心对象：
  定义流水线节点、参数模型或上下游数据结构，并协调组件间的数据传递。
  处理流程：
  通常先读取上游输出，再完成解析、切块、抽取或编排处理，最后写回统一结果。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  该文件位于 rag/flow 流水线层，本次仅补中文学习注释，不调整任何业务逻辑。
================================================================================
"""

from rag.flow.base import ProcessBase
from rag.flow.chunker.title_chunker.group_chunker import GroupTitleChunker
from rag.flow.chunker.title_chunker.hierarchy_chunker import HierarchyTitleChunker
from rag.flow.chunker.title_chunker.schema import TitleChunkerFromUpstream


class TitleChunker(ProcessBase):
    """
    封装 TitleChunker 相关的处理逻辑。
    """
    component_name = "TitleChunker"

    async def _invoke(self, **kwargs):
        """
        执行当前组件的内部处理流程。
        """
        try:
            from_upstream = TitleChunkerFromUpstream.model_validate(kwargs)
        except Exception as e:
            self.set_output("_ERROR", f"Input error: {str(e)}")
            return

        if self._param.method == "hierarchy":
            await HierarchyTitleChunker(self, from_upstream).invoke()
            return

        if self._param.method == "group":
            await GroupTitleChunker(self, from_upstream).invoke()
            return

        self.set_output("_ERROR", f"Unsupported TitleChunker method: {self._param.method}")
