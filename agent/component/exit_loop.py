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
ExitLoop 提前退出循环组件
================================================================================

【这个文件是干什么的？】
  定义 `ExitLoop` 节点。它本身没有复杂执行逻辑，主要充当一个显式的“退出循环”标记，
  让 Canvas 在特定分支命中后跳出 `Loop` 结构并继续执行循环外的下游节点。

【在项目中的角色】
  - 它是 Loop 控制流中的语义节点。
  - 运行时真正的跳转行为由 `agent.canvas.Canvas` 根据组件类型判断后处理。

【几个初学者需要知道的概念】
  - 有些控制流节点的业务逻辑不在自身 `_invoke()`，而在 Canvas 的调度规则里。
  - `ExitLoop` 就属于这种“语义上重要、实现上很轻”的节点。

【谁调用它？】
  - `agent.canvas.Canvas` 在循环流程中调度该节点，并在后处理阶段识别退出逻辑。
================================================================================
"""
from abc import ABC
from agent.component.base import ComponentBase, ComponentParamBase


class ExitLoopParam(ComponentParamBase, ABC):
    """ExitLoop 组件的参数定义。"""
    def check(self):
        """处理 `check` 相关逻辑。"""
        return True


class ExitLoop(ComponentBase, ABC):
    """循环中的显式退出标记节点。"""
    component_name = "ExitLoop"

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        pass

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return ""
