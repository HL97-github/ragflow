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
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  文件读取节点的参数与执行逻辑。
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

from api.db.services.document_service import DocumentService
from rag.flow.base import ProcessBase, ProcessParamBase


class FileParam(ProcessParamBase):
    """
    定义 FileParam 的参数集合与校验约束。
    """
    def __init__(self):
        """
        初始化FileParam并准备运行所需状态。
        """
        super().__init__()

    def check(self):
        """
        校验当前参数配置是否合法。
        """
        pass

    def get_input_form(self) -> dict[str, dict]:
        """
        返回当前组件的输入表单定义。
        """
        return {}


class File(ProcessBase):
    """
    封装 File 相关的处理逻辑。
    """
    component_name = "File"

    async def _invoke(self, **kwargs):
        """
        执行当前组件的内部处理流程。
        """
        if self._canvas._doc_id:
            e, doc = DocumentService.get_by_id(self._canvas._doc_id)
            if not e:
                self.set_output("_ERROR", f"Document({self._canvas._doc_id}) not found!")
                return

            # b, n = File2DocumentService.get_storage_address(doc_id=self._canvas._doc_id)
            # self.set_output("blob", STORAGE_IMPL.get(b, n))
            self.set_output("name", doc.name)
        else:
            file = kwargs.get("file")[0]
            self.set_output("name", file["name"])
            self.set_output("file", file)
            # self.set_output("blob", FileService.get_blob(file["created_by"], file["id"]))

        self.callback(1, "File fetched.")
