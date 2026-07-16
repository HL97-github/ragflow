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
LoopItem 通用循环子节点
================================================================================

【这个文件是干什么的？】
  定义 `LoopItem` 节点。它维护当前循环轮次，检查最大次数和终止条件，并决定本轮结束后
  是否继续回到循环体起点。

【在项目中的角色】
  - 它是 `Loop` 的执行子节点，类似传统编程里的 loop body controller。
  - Canvas 会在每轮执行后调用 `end()` 判断是否退出循环。

【几个初学者需要知道的概念】
  - `_idx` 记录当前已经进入第几轮。
  - `evaluate_condition()` 支持字符串、布尔、数字、字典、列表等不同类型判断。

【谁调用它？】
  - `agent.canvas.Canvas` 在 Loop 路径中调用。
================================================================================
"""
from abc import ABC
from agent.component.base import ComponentBase, ComponentParamBase


class LoopItemParam(ComponentParamBase):
    """
    LoopItem 组件的参数定义。
    """

    def check(self):
        """处理 `check` 相关逻辑。"""
        return True


class LoopItem(ComponentBase, ABC):
    """维护循环轮次，并判断何时退出通用循环。"""
    component_name = "LoopItem"

    def __init__(self, canvas, id, param: ComponentParamBase):
        """初始化实例并准备运行所需状态。"""
        super().__init__(canvas, id, param)
        self._idx = 0

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("LoopItem processing"):
            return
        parent = self.get_parent()
        maximum_loop_count = parent._param.maximum_loop_count
        if self._idx >= maximum_loop_count:
            self._idx = -1
            return
        if self._idx > 0:
            if self.check_if_canceled("LoopItem processing"):
                return
        self._idx += 1

    def evaluate_condition(self, var, operator, value):
        """处理 `evaluate_condition` 相关逻辑。"""
        if isinstance(var, str):
            if operator == "contains":
                return value in var
            elif operator == "not contains":
                return value not in var
            elif operator == "start with":
                return var.startswith(value)
            elif operator == "end with":
                return var.endswith(value)
            elif operator == "is":
                return var == value
            elif operator == "is not":
                return var != value
            elif operator == "empty":
                return var == ""
            elif operator == "not empty":
                return var != ""

        elif isinstance(var, bool):
            if operator == "is":
                return var is value
            elif operator == "is not":
                return var is not value
            elif operator == "empty":
                return var is None
            elif operator == "not empty":
                return var is not None

        elif isinstance(var, (int, float)):
            if operator == "=":
                return var == value
            elif operator == "≠":
                return var != value
            elif operator == ">":
                return var > value
            elif operator == "<":
                return var < value
            elif operator == "≥":
                return var >= value
            elif operator == "≤":
                return var <= value
            elif operator == "empty":
                return var is None
            elif operator == "not empty":
                return var is not None

        elif isinstance(var, dict):
            if operator == "empty":
                return len(var) == 0
            elif operator == "not empty":
                return len(var) > 0

        elif isinstance(var, list):
            if operator == "contains":
                return value in var
            elif operator == "not contains":
                return value not in var

            elif operator == "is":
                return var == value
            elif operator == "is not":
                return var != value

            elif operator == "empty":
                return len(var) == 0
            elif operator == "not empty":
                return len(var) > 0
        elif var is None:
            if operator == "empty":
                return True
            return False

        raise Exception(f"Invalid operator: {operator}")

    def end(self):
        """处理 `end` 相关逻辑。"""
        if self._idx == -1:
            return True
        parent = self.get_parent()
        logical_operator = parent._param.logical_operator if hasattr(parent._param, "logical_operator") else "and"
        conditions = []
        for item in parent._param.loop_termination_condition:
            if not item.get("variable") or not item.get("operator"):
                raise ValueError("Loop condition is incomplete.")
            var = self._canvas.get_variable_value(item["variable"])
            operator = item["operator"]
            input_mode = item.get("input_mode", "constant")

            if input_mode == "variable":
                value = self._canvas.get_variable_value(item.get("value", ""))
            elif input_mode == "constant":
                value = item.get("value", "")
            else:
                raise ValueError("Invalid input mode.")
            conditions.append(self.evaluate_condition(var, operator, value))
        should_end = all(conditions) if logical_operator == "and" else any(conditions) if logical_operator == "or" else None
        if should_end is None:
            raise ValueError("Invalid logical operator,should be 'and' or 'or'.")

        if should_end:
            self._idx = -1
            return True

        return False

    def next(self):
        """处理 `next` 相关逻辑。"""
        if self._idx == -1:
            self._idx = 0
        else:
            self._idx += 1
            if self._idx >= len(self._items):
                self._idx = -1
        return False

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Next turn..."
