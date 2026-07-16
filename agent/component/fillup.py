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
UserFillUp 组件（向用户追问表单输入，并把回答写回工作流变量）
================================================================================

【这个文件是干什么的？】
  定义 UserFillUp 节点：根据配置生成待填写字段、提示文本和文件输入要求；当运行时收到
  用户回答后，把这些输入解析成普通值、对象或文件列表，再作为节点输出提供给下游使用。

【在项目中的角色】
  - 它是 Agent 工作流里负责“人机交互补全”的组件，常和等待响应、循环、表单收集场景
    搭配使用。
  - 与只处理已有变量的组件不同，它承担的是“暂停流程并等待用户补资料”的职责。

【几个初学者需要知道的概念】
  - `runtime_inputs`：本次进入节点时，外部真正传进来的用户回答。
  - `sys.query`：系统级初始输入；当表单只有一个字段时，可以直接拿它作为首轮默认回答。
  - `layout_recognize`：文件类输入读取时附带的版面识别选项，会影响拿到的文件内容结构。
  - `_clear_form_values()`：如果本轮没有新回答，需要把旧值清空，强制流程再次等待用户输入。

【谁调用它？】
  - 由 Agent 画布运行时在需要用户补充信息时调用 `_invoke()`。
  - 上游可能传入初始用户问题或表单回答，下游节点读取它输出的字段值继续执行。
================================================================================
"""

import json
import re
from functools import partial

from agent.component.base import ComponentParamBase, ComponentBase
from api.db.services.file_service import FileService


_INITIAL_USER_INPUT_CONSUMED_KEY = "sys.__initial_user_input_consumed__"


class UserFillUpParam(ComponentParamBase):
    """定义 `UserFillUpParam` 的参数结构。"""
    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.enable_tips = True
        self.tips = "Please fill up the form"
        self.layout_recognize = ""

    def check(self) -> bool:
        """处理 `check` 相关逻辑。"""
        return True


class UserFillUp(ComponentBase):
    """实现 `UserFillUp` 相关功能。"""
    component_name = "UserFillUp"

    def _merge_runtime_inputs(self, runtime_inputs):
        """合并`runtime inputs`。"""
        if runtime_inputs:
            return runtime_inputs

        fields = self.get_input_elements()
        if not fields:
            return {}

        if self._canvas.globals.get(_INITIAL_USER_INPUT_CONSUMED_KEY):
            return {}

        query = self._canvas.globals.get("sys.query")
        if query is None or query == "":
            return {}

        if isinstance(query, dict):
            matched = {key: value if isinstance(value, dict) else {"value": value} for key, value in query.items() if key in fields}
            if matched:
                self._canvas.globals[_INITIAL_USER_INPUT_CONSUMED_KEY] = True
            return matched

        if len(fields) == 1:
            field_name = next(iter(fields))
            self._canvas.globals[_INITIAL_USER_INPUT_CONSUMED_KEY] = True
            return {field_name: {"value": query}}

        return {}

    def _resolve_input_value(self, value, layout_recognize):
        """解析内部依赖或引用关系。"""
        if isinstance(value, dict) and value.get("type", "").lower().find("file") >= 0:
            if value.get("optional") and value.get("value", None) is None:
                return None

            file_value = value["value"]
            files = file_value if isinstance(file_value, list) else [file_value]
            return FileService.get_files(files, layout_recognize=layout_recognize)

        if isinstance(value, dict):
            raw = value.get("value")
            if value.get("type") == "object" and isinstance(raw, str) and raw.strip():
                try:
                    return json.loads(raw)
                except Exception:
                    return raw
            return raw

        return value

    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("UserFillUp processing"):
            return

        if self._param.enable_tips:
            content = self._param.tips
            for k, v in self.get_input_elements_from_text(self._param.tips).items():
                v = v["value"]
                ans = ""
                if isinstance(v, partial):
                    for t in v():
                        ans += t
                elif isinstance(v, list):
                    ans = ",".join([str(vv) for vv in v])
                elif not isinstance(v, str):
                    try:
                        ans = json.dumps(v, ensure_ascii=False)
                    except Exception:
                        pass
                else:
                    ans = v
                if not ans:
                    ans = ""
                content = re.sub(r"\{%s\}" % k, ans, content)

            self.set_output("tips", content)
        layout_recognize = self._param.layout_recognize or None
        merged_inputs = self._merge_runtime_inputs(kwargs.get("inputs", {}))
        if not merged_inputs:
            # 本次进入节点时没有收到新的用户回答。
            # 这里需要清掉上一次残留的表单值，让画布的等待检查把当前表单视为“未满足”，
            # 从而再次暂停并等待输入。否则 Loop 里的 Await Response 只会在第一次迭代暂停，
            # 后续会静默复用之前的回答。
            self._clear_form_values()
        for k, v in merged_inputs.items():
            if self.check_if_canceled("UserFillUp processing"):
                return
            resolved = self._resolve_input_value(v, layout_recognize)
            self.set_output(k, resolved)
            self.set_input_value(k, resolved)

    def _clear_form_values(self):
        """清空`form values`。"""
        for field in self.get_input_elements().values():
            if not isinstance(field, dict):
                continue
            field_type = str(field.get("type", "")).lower()
            # 可选文件输入在为空时本来就会被视为“已满足”
            # （见 `Canvas._is_input_field_satisfied`），因此把它清空并不会触发重新追问，
            # 只会把之前上传过的文件丢掉。这里保留原值，避免意外的数据丢失。
            if "file" in field_type and field.get("optional"):
                continue
            field["value"] = None

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Waiting for your input..."
