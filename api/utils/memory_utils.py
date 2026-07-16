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
Memory（记忆）功能：数据整形与类型位运算
================================================================================

【这个文件是干什么的？】
  1. 把 ORM/对象上的 memory 字段整理成前端友好的 dict；
  2. 在「整型位标志 memory_type」与「字符串类型名列表」之间互转。

【在项目中的角色】
  - Memory 相关 REST API 返回列表/详情时调用 format_ret_data_from_memory；
  - 创建/更新时用 calculate_memory_type 把用户多选类型压成一个整数。

【几个初学者需要知道的概念】
  - 位标志 (bit flags)：用一个 int 的各个 bit 表示多种类型是否开启，
    例如 type_a | type_b；判断用 ``value & flag``。
  - MemoryType：枚举，每个成员有 name 与 value（通常是 2 的幂）。

【谁调用它？】
  - memory 相关 API / Service。
================================================================================
"""
from typing import List
from common.constants import MemoryType


def format_ret_data_from_memory(memory):
    """把 memory 对象转成 API 响应用的字典（含可读的 memory_type 名列表）。"""
    return {
        "id": memory.id,
        "name": memory.name,
        "avatar": memory.avatar,
        "tenant_id": memory.tenant_id,
        "owner_name": memory.owner_name if hasattr(memory, "owner_name") else None,
        "memory_type": get_memory_type_human(memory.memory_type),
        "storage_type": memory.storage_type,
        "embd_id": memory.embd_id,
        "llm_id": memory.llm_id,
        "permissions": memory.permissions,
        "description": memory.description,
        "memory_size": memory.memory_size,
        "forgetting_policy": memory.forgetting_policy,
        "temperature": memory.temperature,
        "system_prompt": memory.system_prompt,
        "user_prompt": memory.user_prompt,
        "create_time": memory.create_time,
        "create_date": memory.create_date,
        "update_time": memory.update_time,
        "update_date": memory.update_date,
    }


def get_memory_type_human(memory_type: int) -> List[str]:
    """
    把整型位标志展开为小写类型名列表。

    例：若某类型 value=1、另一类型 value=2，则 memory_type=3 会得到两个名字。
    """
    return [mem_type.name.lower() for mem_type in MemoryType if memory_type & mem_type.value]


def calculate_memory_type(memory_type_name_list: List[str]) -> int:
    """把类型名列表用按位或合并成一个整数；未知名字会被忽略。"""
    memory_type = 0
    type_value_map = {mem_type.name.lower(): mem_type.value for mem_type in MemoryType}
    for mem_type in memory_type_name_list:
        if mem_type in type_value_map:
            memory_type |= type_value_map[mem_type]
    return memory_type
