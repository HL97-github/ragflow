#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
Iteration 列表迭代入口组件
================================================================================

【这个文件是干什么的？】
  定义 `Iteration` 节点。它本身不逐项执行业务，而是声明“要遍历哪一个数组变量”，并把
  实际逐项推进交给子节点 `IterationItem` 完成。

【在项目中的角色】
  - 它是列表循环结构的父节点。
  - Canvas 在遇到 `Iteration` 时会进入对应的子循环体，再由 `IterationItem`
    一项一项产出 `item/index/result`。

【几个初学者需要知道的概念】
  - `items_ref` 必须引用一个数组变量。
  - `Iteration` 更像循环容器，真正“下一项”的状态保存在 `IterationItem`。

【谁调用它？】
  - `agent.canvas.Canvas` 在路径推进到迭代节点时调用。
================================================================================
"""
from abc import ABC
from agent.component.base import ComponentBase, ComponentParamBase

"""
class VariableModel(BaseModel):
    data_type: Annotated[Literal["string", "number", "Object", "Boolean", "Array<string>", "Array<number>", "Array<object>", "Array<boolean>"], Field(default="Array<string>")]
    input_mode: Annotated[Literal["constant", "variable"], Field(default="constant")]
    value: Annotated[Any, Field(default=None)]
    model_config = ConfigDict(extra="forbid")
"""


class IterationParam(ComponentParamBase):
    """
    Iteration 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.items_ref = ""
        self.variable = {}

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"items": {"type": "json", "name": "Items"}}

    def check(self):
        """处理 `check` 相关逻辑。"""
        return True


class Iteration(ComponentBase, ABC):
    """列表迭代父节点，负责校验被遍历变量是否合法。"""
    component_name = "Iteration"

    def get_start(self):
        """获取`start`。"""
        for cid in self._canvas.components.keys():
            if self._canvas.get_component(cid)["obj"].component_name.lower() != "iterationitem":
                continue
            if self._canvas.get_component(cid)["parent_id"] == self._id:
                return cid

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Iteration processing"):
            return

        arr = self._canvas.get_variable_value(self._param.items_ref)
        if not isinstance(arr, list):
            self.set_output("_ERROR", self._param.items_ref + " must be an array, but its type is " + str(type(arr)))

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Need to process {} items.".format(len(self._canvas.get_variable_value(self._param.items_ref)))
