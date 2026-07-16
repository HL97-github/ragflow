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

"""
================================================================================
VariableAggregator 组件（按分组从多个候选变量里挑出第一个可用值）
================================================================================

【这个文件是干什么的？】
  定义 VariableAggregator 节点。它接收若干分组配置，每组里列出多个候选变量选择器，
  运行时按顺序查找，遇到第一个“有值”的变量就把它作为该组输出。

【在项目中的角色】
  - 它是 Agent 工作流中的“兜底/择优取值”组件，适合把多个来源的数据统一收束到一个输出名。
  - 常见场景是：不同节点可能产出同语义的变量，但字段名或来源不同，需要在下游前先归一。

【几个初学者需要知道的概念】
  - `groups`：分组配置列表。每组至少要有 `group_name` 和候选 `variables`。
  - “第一个可用值”这里依赖 Python 的真值判断，所以空字符串、空列表、`0`、`False`
    都会被当作“不可用”跳过。
  - `set_input_value()` 这里只是记录输入痕迹，便于运行态观察，不会改变原始变量。

【谁调用它？】
  - 由 Agent 画布运行时调用 `_invoke()`。
  - 上游提供多个候选变量，下游读取按组名输出的聚合结果。
================================================================================
"""

from typing import Any
import os

from common.connection_utils import timeout
from agent.component.base import ComponentBase, ComponentParamBase


class VariableAggregatorParam(ComponentParamBase):
    """
    VariableAggregator 的参数定义。

    - `groups`：形如 `{"group_name": str, "variables": [变量选择器]}` 的字典列表。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        # 每个分组都应形如：{"group_name": str, "variables": List[str]}
        self.groups = []

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_empty(self.groups, "[VariableAggregator] groups")
        for g in self.groups:
            if not g.get("group_name"):
                raise ValueError("[VariableAggregator] group_name can not be empty!")
            if not g.get("variables"):
                raise ValueError(f"[VariableAggregator] variables of group `{g.get('group_name')}` can not be empty")
            if not isinstance(g.get("variables"), list):
                raise ValueError(f"[VariableAggregator] variables of group `{g.get('group_name')}` should be a list of strings")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {
            "variables": {
                "name": "Variables",
                "type": "list",
            }
        }


class VariableAggregator(ComponentBase):
    """实现 `VariableAggregator` 相关功能。"""
    component_name = "VariableAggregator"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 3)))
    def _invoke(self, **kwargs):
        # 分组模式：每个分组依次尝试候选变量，取第一个有值的结果。
        """处理 `_invoke` 相关逻辑。"""
        for group in self._param.groups:
            gname = group.get("group_name")

            # 记录当前分组配置过的候选选择器，便于在运行态观察。
            self.set_input_value(f"{gname}.variables", list(group.get("variables", [])))
            for selector in group.get("variables", []):
                val = self._canvas.get_variable_value(selector["value"])
                if val:
                    self.set_output(gname, val)
                    break

    @staticmethod
    def _to_object(value: Any) -> Any:
        # 如果对象实现了 `to_object()`，尽量转成可序列化结构。
        """处理 `_to_object` 相关逻辑。"""
        try:
            return value.to_object()  # type: ignore[attr-defined]
        except Exception:
            return value

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Aggregating variables from canvas and grouping as configured."
