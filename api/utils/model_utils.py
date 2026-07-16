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
模型类型工具
================================================================================

【这个文件是干什么的？】
这个模块提供模型类型的转换工具，
用于在位掩码整数和可读字符串列表之间做来回映射。

【在项目中的角色】
它属于 API 通用工具层，给租户模型管理、模型筛选和数据库查询提供统一的类型转换逻辑。

【几个初学者需要知道的概念】
1. `ModelTypeBinary` 是一个枚举，每个成员的值都代表一位二进制标记。
2. 多个模型能力可以通过按位或组合到同一个整数里。
3. 老版本里有少量历史别名，例如 `speech2text`，这里会统一折算到当前名称。

【谁调用它？】
通常由模型服务层、模型管理接口和任何需要解析模型能力类型的逻辑调用。
================================================================================
"""

from typing import List

from common.constants import ModelTypeBinary


def get_model_type_human(model_type: int) -> List[str]:
    """把位掩码形式的模型类型转换成人类可读的字符串列表。"""
    return [mt.name.lower() for mt in ModelTypeBinary if model_type & mt.value]


_LEGACY_MODEL_TYPE_ALIASES = {
    "speech2text": "asr",
    "image2text": "vision",
}


def calculate_model_type(model_type_name_list: List[str] | str) -> int:
    """把字符串类型名或类型名列表转换成位掩码整数。"""
    model_type = 0
    if isinstance(model_type_name_list, str):
        model_type_name_list = [model_type_name_list]
    type_value_map = {mt.name.lower(): mt.value for mt in ModelTypeBinary}
    for mt in model_type_name_list:
        normalized_mt = _LEGACY_MODEL_TYPE_ALIASES.get(mt, mt)
        if normalized_mt in type_value_map:
            model_type |= type_value_map[normalized_mt]
    return model_type
