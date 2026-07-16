#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
解析器配置规范化工具（把前端传来的模型名整理成后端可识别形式）
================================================================================

【这个文件是干什么的？】
  根据布局识别器（layout recognizer）的原始配置值，拆出“显示名称”和“具体模型名”。

【在项目中的角色】
  - 充当前后端配置格式之间的适配层。
  - 某些 provider 会把模型名编码成 `xxx@provider` 或三段式字符串，这里负责规范化。

【几个初学者需要知道的概念】
  - `layout_recognizer` 通常表示文档版面分析器，比如 MinerU、PaddleOCR。
  - 这里的“规范化”不是改业务语义，而是把不同写法收敛到统一表示。

【谁调用它？】
  - 需要读取解析器配置、并根据 provider/实例名选择模型配置的后端逻辑。
================================================================================
"""

from typing import Any


def normalize_layout_recognizer(layout_recognizer_raw: Any) -> tuple[Any, str | None]:
    """
    规范化布局识别器配置，并在需要时保留原始模型名。

    返回值是 `(layout_recognizer, parser_model_name)`：
    - `layout_recognizer` 用于后续按产品类型分支。
    - `parser_model_name` 保留原始模型标识，便于继续解析 provider/实例信息。
    """
    parser_model_name: str | None = None
    layout_recognizer = layout_recognizer_raw

    if isinstance(layout_recognizer_raw, str):
        lowered = layout_recognizer_raw.lower()
        if lowered.endswith("@mineru"):
            parser_model_name = layout_recognizer_raw
            layout_recognizer = "MinerU"
        elif lowered.endswith("@paddleocr"):
            parser_model_name = layout_recognizer_raw
            layout_recognizer = "PaddleOCR"
        elif lowered.endswith("@opendataloader"):
            parser_model_name = layout_recognizer_raw
            layout_recognizer = "OpenDataLoader"
        elif lowered.endswith("@somark"):
            # 保留完整的三段式 ``<llm_name>@<instance_name>@<provider>``，
            # 因为后续定位 provider/instance 记录时需要依赖全部片段。
            parser_model_name = layout_recognizer_raw
            layout_recognizer = "SoMark"

    return layout_recognizer, parser_model_name
