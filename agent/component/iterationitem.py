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
IterationItem 列表迭代子节点
================================================================================

【这个文件是干什么的？】
  定义 `IterationItem` 节点。它负责在一次迭代循环中逐个取出数组元素，并把当前项、
  当前索引以及兼容别名 `result` 暴露给循环体中的其他节点引用。

【在项目中的角色】
  - 它是 `Iteration` 的实际执行子节点。
  - 每次进入循环体时，它会推进内部索引，并在结束时负责回收/汇总子节点输出。

【几个初学者需要知道的概念】
  - `item` 是当前元素，`index` 是当前下标，`result` 是历史兼容别名。
  - `end()` 返回 `True` 表示整个列表已经遍历完成。

【谁调用它？】
  - `agent.canvas.Canvas` 在处理 `Iteration` 分支时调用。
================================================================================
"""
from abc import ABC

from agent.component.base import ComponentBase, ComponentParamBase


class IterationItemParam(ComponentParamBase):
    """
    IterationItem 组件的参数定义。
    """

    def check(self):
        """处理 `check` 相关逻辑。"""
        return True


class IterationItem(ComponentBase, ABC):
    """逐项产出数组元素，并维护迭代进度。"""
    component_name = "IterationItem"

    def __init__(self, canvas, id, param: ComponentParamBase):
        """初始化实例并准备运行所需状态。"""
        super().__init__(canvas, id, param)
        self._idx = 0

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("IterationItem processing"):
            return

        parent = self.get_parent()
        arr = self._canvas.get_variable_value(parent._param.items_ref)
        if not isinstance(arr, list):
            self._idx = -1
            raise Exception(parent._param.items_ref + " must be an array, but its type is " + str(type(arr)))

        if self._idx > 0:
            if self.check_if_canceled("IterationItem processing"):
                return
            self.output_collation()

        if self._idx >= len(arr):
            self._idx = -1
            return

        if self.check_if_canceled("IterationItem processing"):
            return

        current_item = arr[self._idx]
        self.set_output("item", current_item)
        # `result` 作为兼容别名继续保留，因为现有 DSL 示例和下游引用可能仍会使用这个输出字段。
        self.set_output("result", current_item)
        self.set_output("index", self._idx)

        self._idx += 1

    def output_collation(self):
        """处理 `output_collation` 相关逻辑。"""
        pid = self.get_parent()._id
        for cid in self._canvas.components.keys():
            obj = self._canvas.get_component_obj(cid)
            p = obj.get_parent()
            if not p:
                continue
            if p._id != pid:
                continue

            if p.component_name.lower() in ["categorize", "message", "switch", "userfillup", "iterationitem"]:
                continue

            for k, o in p._param.outputs.items():
                if "ref" not in o:
                    continue
                # 这里只切一次，避免输出键名里合法出现 `@` 时被错误拆分。
                # `_cid` 是系统生成的组件 ID，不会包含 `@`。
                _cid, var = o["ref"].split("@", 1)
                if _cid != cid:
                    continue
                res = p.output(k)
                if not res:
                    res = []
                res.append(obj.output(var))
                p.set_output(k, res)

    def end(self):
        """处理 `end` 相关逻辑。"""
        return self._idx == -1

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Next turn..."
