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
VariableAssigner 组件（对画布变量做覆盖、清空、追加、扩展和数值运算）
================================================================================

【这个文件是干什么的？】
  定义 VariableAssigner 节点。它按配置遍历多个变量操作项，对指定变量执行覆盖、清空、
  赋值、追加、扩展、删除首尾元素，以及 `+=`、`-=`、`*=`、`/=` 等运算。

【在项目中的角色】
  - 它是 Agent 工作流里的“变量写入器”，和只读处理类组件不同，这个组件会直接修改画布
    上保存的变量值。
  - 常见用途包括：在循环里累积结果、重置状态、把临时结果写回共享变量，或做简单计数。

【几个初学者需要知道的概念】
  - `_canvas.get_variable_value()` / `_canvas.set_variable_value()`：分别用于读写画布上下文中的变量。
  - `_NO_PARAMETER_OPERATORS`：这些操作不需要额外参数，例如 `clear`、`remove_first`。
  - 对列表操作时会做基本类型检查；对数值运算时会排除 `bool`，避免把 `True/False`
    当成 `1/0` 参与计算。

【谁调用它？】
  - 由 Agent 画布运行时调用 `_invoke()`。
  - 上游通常只负责提供配置好的变量操作列表；下游读取被改写后的画布变量继续执行。
================================================================================
"""

from abc import ABC
import os
import numbers
from agent.component.base import ComponentBase, ComponentParamBase
from api.utils.api_utils import timeout


class VariableAssignerParam(ComponentParamBase):
    """
    Variable Assigner 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.variables = []

    def check(self):
        """处理 `check` 相关逻辑。"""
        return True

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"items": {"type": "json", "name": "Items"}}


class VariableAssigner(ComponentBase, ABC):
    """实现 `VariableAssigner` 相关功能。"""
    component_name = "VariableAssigner"
    _NO_PARAMETER_OPERATORS = {"clear", "remove_first", "remove_last"}

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if not isinstance(self._param.variables, list):
            return
        else:
            for item in self._param.variables:
                variable = item.get("variable")
                operator = item.get("operator")
                parameter = item.get("parameter")

                if any([not variable, not operator]):
                    raise ValueError("Variable is not complete.")
                if operator not in self._NO_PARAMETER_OPERATORS and parameter is None:
                    raise ValueError("Variable is not complete.")
                variable_value = self._canvas.get_variable_value(variable)
                new_variable = self._operate(variable_value, operator, parameter)
                self._canvas.set_variable_value(variable, new_variable)

    def _operate(self, variable, operator, parameter):
        """处理 `_operate` 相关逻辑。"""
        if operator == "overwrite":
            return self._overwrite(parameter)
        elif operator == "clear":
            return self._clear(variable)
        elif operator == "set":
            return self._set(variable, parameter)
        elif operator == "append":
            return self._append(variable, parameter)
        elif operator == "extend":
            return self._extend(variable, parameter)
        elif operator == "remove_first":
            return self._remove_first(variable)
        elif operator == "remove_last":
            return self._remove_last(variable)
        elif operator == "+=":
            return self._add(variable, parameter)
        elif operator == "-=":
            return self._subtract(variable, parameter)
        elif operator == "*=":
            return self._multiply(variable, parameter)
        elif operator == "/=":
            return self._divide(variable, parameter)
        else:
            return

    def _overwrite(self, parameter):
        """处理 `_overwrite` 相关逻辑。"""
        return self._canvas.get_variable_value(parameter)

    def _clear(self, variable):
        """处理 `_clear` 相关逻辑。"""
        if isinstance(variable, list):
            return []
        elif isinstance(variable, str):
            return ""
        elif isinstance(variable, dict):
            return {}
        elif isinstance(variable, bool):
            return False
        elif isinstance(variable, int):
            return 0
        elif isinstance(variable, float):
            return 0.0
        else:
            return None

    def _set(self, variable, parameter):
        """处理 `_set` 相关逻辑。"""
        if variable is None:
            return self._canvas.get_value_with_variable(parameter)
        elif isinstance(variable, str):
            return self._canvas.get_value_with_variable(parameter)
        elif isinstance(variable, bool):
            return parameter
        elif isinstance(variable, int):
            return parameter
        elif isinstance(variable, float):
            return parameter
        else:
            return parameter

    def _append(self, variable, parameter):
        """处理 `_append` 相关逻辑。"""
        parameter = self._canvas.get_variable_value(parameter)
        if variable is None:
            variable = []
        if not isinstance(variable, list):
            return "ERROR:VARIABLE_NOT_LIST"
        elif len(variable) != 0 and not isinstance(parameter, type(variable[0])):
            return "ERROR:PARAMETER_NOT_LIST_ELEMENT_TYPE"
        else:
            variable.append(parameter)
            return variable

    def _extend(self, variable, parameter):
        """处理 `_extend` 相关逻辑。"""
        parameter = self._canvas.get_variable_value(parameter)
        if variable is None:
            variable = []
        if not isinstance(variable, list):
            return "ERROR:VARIABLE_NOT_LIST"
        elif not isinstance(parameter, list):
            return "ERROR:PARAMETER_NOT_LIST"
        elif len(variable) != 0 and len(parameter) != 0 and not isinstance(parameter[0], type(variable[0])):
            return "ERROR:PARAMETER_NOT_LIST_ELEMENT_TYPE"
        else:
            return variable + parameter

    def _remove_first(self, variable):
        """移除`first`。"""
        if not isinstance(variable, list):
            return "ERROR:VARIABLE_NOT_LIST"
        if len(variable) == 0:
            return variable
        return variable[1:]

    def _remove_last(self, variable):
        """移除`last`。"""
        if not isinstance(variable, list):
            return "ERROR:VARIABLE_NOT_LIST"
        if len(variable) == 0:
            return variable
        return variable[:-1]

    def is_number(self, value):
        """判断 `number` 是否满足条件。"""
        if isinstance(value, bool):
            return False
        return isinstance(value, numbers.Number)

    def _add(self, variable, parameter):
        """处理 `_add` 相关逻辑。"""
        if self.is_number(variable) and self.is_number(parameter):
            return variable + parameter
        else:
            return "ERROR:VARIABLE_NOT_NUMBER or PARAMETER_NOT_NUMBER"

    def _subtract(self, variable, parameter):
        """处理 `_subtract` 相关逻辑。"""
        if self.is_number(variable) and self.is_number(parameter):
            return variable - parameter
        else:
            return "ERROR:VARIABLE_NOT_NUMBER or PARAMETER_NOT_NUMBER"

    def _multiply(self, variable, parameter):
        """处理 `_multiply` 相关逻辑。"""
        if self.is_number(variable) and self.is_number(parameter):
            return variable * parameter
        else:
            return "ERROR:VARIABLE_NOT_NUMBER or PARAMETER_NOT_NUMBER"

    def _divide(self, variable, parameter):
        """处理 `_divide` 相关逻辑。"""
        if self.is_number(variable) and self.is_number(parameter):
            if parameter == 0:
                return "ERROR:DIVIDE_BY_ZERO"
            else:
                return variable / parameter
        else:
            return "ERROR:VARIABLE_NOT_NUMBER or PARAMETER_NOT_NUMBER"

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Assign variables from canvas."
