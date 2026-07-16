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
Loop 通用循环入口组件
================================================================================

【这个文件是干什么的？】
  定义 `Loop` 节点。它不像 `Iteration` 那样只遍历数组，而是支持先初始化一组循环变量，
  再结合终止条件和最大循环次数，把循环控制权交给子节点 `LoopItem`。

【在项目中的角色】
  - 它是通用循环结构的父节点，适合“反复执行直到条件满足”的工作流。
  - 进入循环前，这里会先把所有 loop variables 初始化到组件输出里。

【几个初学者需要知道的概念】
  - `loop_variables` 是循环体中会反复更新的状态变量。
  - `maximum_loop_count` 是防止死循环的硬上限。
  - 真正判断“是否结束本轮循环”的逻辑，主要在 `LoopItem.end()` 中完成。

【谁调用它？】
  - `agent.canvas.Canvas` 在路径推进到 Loop 节点时调用。
================================================================================
"""
from abc import ABC
from agent.component.base import ComponentBase, ComponentParamBase


class LoopParam(ComponentParamBase):
    """
    Loop 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.loop_variables = []
        self.loop_termination_condition = []
        self.maximum_loop_count = 0

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"items": {"type": "json", "name": "Items"}}

    def check(self):
        """处理 `check` 相关逻辑。"""
        return True


class Loop(ComponentBase, ABC):
    """初始化循环变量，并作为通用循环结构的父节点。"""
    component_name = "Loop"

    @staticmethod
    def _is_missing_required_field(value):
        """判断`missing required field`。"""
        if value is None:
            return True
        if isinstance(value, str):
            return value == ""
        return False

    @classmethod
    def _is_incomplete_loop_variable(cls, item):
        """判断`incomplete loop variable`。"""
        if any(
            [
                cls._is_missing_required_field(item.get("variable")),
                cls._is_missing_required_field(item.get("input_mode")),
                cls._is_missing_required_field(item.get("type")),
            ]
        ):
            return True

        input_mode = item.get("input_mode")
        if input_mode == "variable":
            return cls._is_missing_required_field(item.get("value"))
        if input_mode == "constant":
            return item.get("value") is None
        return True

    def get_start(self):
        """获取`start`。"""
        for cid in self._canvas.components.keys():
            if self._canvas.get_component(cid)["obj"].component_name.lower() != "loopitem":
                continue
            if self._canvas.get_component(cid)["parent_id"] == self._id:
                return cid

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Loop processing"):
            return

        for item in self._param.loop_variables:
            if self._is_incomplete_loop_variable(item):
                raise ValueError("Loop Variable is not complete.")
            if item["input_mode"] == "variable":
                self.set_output(item["variable"], self._canvas.get_variable_value(item["value"]))
            elif item["input_mode"] == "constant":
                self.set_output(item["variable"], item["value"])
            else:
                if item["type"] == "number":
                    self.set_output(item["variable"], 0)
                elif item["type"] == "string":
                    self.set_output(item["variable"], "")
                elif item["type"] == "boolean":
                    self.set_output(item["variable"], False)
                elif item["type"].startswith("object"):
                    self.set_output(item["variable"], {})
                elif item["type"].startswith("array"):
                    self.set_output(item["variable"], [])
                else:
                    self.set_output(item["variable"], "")

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Loop from canvas."
