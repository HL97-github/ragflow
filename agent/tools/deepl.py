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
DeepL 翻译工具
================================================================================

【这个文件是干什么的？】
这个文件封装了 DeepL 翻译接口，用于把上游文本按指定源语言和目标语言做机器翻译。
【在项目中的角色】
它属于语言处理工具，常用于跨语言问答、内容转写和翻译辅助。
【几个初学者需要知道的概念】
- DeepL 是常见的高质量机器翻译服务。
- 这个模块使用较早的 `ComponentBase` 运行接口，而不是新的 `ToolBase`。
- 输入通常来自上游节点的 `content` 字段。
【谁调用它？】
通常由工作流中的翻译节点或 Agent 编排逻辑调用，把前面节点产出的文本继续加工。
================================================================================
"""

from abc import ABC
from agent.component.base import ComponentBase, ComponentParamBase
import deepl


class DeepLParam(ComponentParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.auth_key = "xxx"
        self.parameters = []
        self.source_lang = "ZH"
        self.target_lang = "EN-GB"

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(
            self.source_lang,
            "Source language",
            ["AR", "BG", "CS", "DA", "DE", "EL", "EN", "ES", "ET", "FI", "FR", "HU", "ID", "IT", "JA", "KO", "LT", "LV", "NB", "NL", "PL", "PT", "RO", "RU", "SK", "SL", "SV", "TR", "UK", "ZH"],
        )
        self.check_valid_value(
            self.target_lang,
            "Target language",
            [
                "AR",
                "BG",
                "CS",
                "DA",
                "DE",
                "EL",
                "EN-GB",
                "EN-US",
                "ES",
                "ET",
                "FI",
                "FR",
                "HU",
                "ID",
                "IT",
                "JA",
                "KO",
                "LT",
                "LV",
                "NB",
                "NL",
                "PL",
                "PT-BR",
                "PT-PT",
                "RO",
                "RU",
                "SK",
                "SL",
                "SV",
                "TR",
                "UK",
                "ZH",
            ],
        )


class DeepL(ComponentBase, ABC):
    """实现 `DeepL` 相关功能。"""
    component_name = "DeepL"

    def _run(self, history, **kwargs):
        """执行内部运行流程。"""
        if self.check_if_canceled("DeepL processing"):
            return
        ans = self.get_input()
        ans = " - ".join(ans["content"]) if "content" in ans else ""
        if not ans:
            return DeepL.be_output("")

        if self.check_if_canceled("DeepL processing"):
            return

        try:
            translator = deepl.Translator(self._param.auth_key)
            result = translator.translate_text(ans, source_lang=self._param.source_lang, target_lang=self._param.target_lang)

            return DeepL.be_output(result.text)
        except Exception as e:
            if self.check_if_canceled("DeepL processing"):
                return
            return DeepL.be_output("**Error**:" + str(e))
