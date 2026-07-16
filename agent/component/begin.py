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
Begin 入口组件
================================================================================

【这个文件是干什么的？】
  定义工作流的入口节点 `Begin`。它负责接收运行时传入的输入、解析文件等外部数据，
  并把这些初始值写入画布变量，供后续节点继续消费。

【在项目中的角色】
  - 它通常是每个 Agent Canvas 的起点。
  - 在运行时既像“输入表单”，又像“上下文装配器”。

【几个初学者需要知道的概念】
  - Begin 继承自 `UserFillUp`，因此两者共享“表单输入 + 变量解析”的能力。
  - `mode` 用来区分对话模式、任务模式和 Webhook 模式。

【谁调用它？】
  - `agent.canvas.Canvas._run_impl()` 在流程开始时优先执行 Begin。
================================================================================
"""
from agent.component.fillup import UserFillUpParam, UserFillUp


class BeginParam(UserFillUpParam):
    """
    Begin 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.mode = "conversational"
        self.prologue = "Hi! I'm your smart assistant. What can I do for you?"

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.mode, "The 'mode' should be either `conversational` or `task`", ["conversational", "task", "Webhook"])

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return getattr(self, "inputs")


class Begin(UserFillUp):
    """工作流入口节点，把本轮输入整理为后续节点可引用的输出。"""
    component_name = "Begin"

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Begin processing"):
            return

        layout_recognize = self._param.layout_recognize or None
        merged_inputs = self._merge_runtime_inputs(kwargs.get("inputs", {}))
        for k, v in merged_inputs.items():
            if self.check_if_canceled("Begin processing"):
                return
            v = self._resolve_input_value(v, layout_recognize)
            self.set_output(k, v)
            self.set_input_value(k, v)

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return ""
