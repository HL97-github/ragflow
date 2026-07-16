#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use it except in compliance with the License.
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
【这个文件是干什么的？】
这个文件提供搜索结果聚合辅助函数，用来把消息列表按指定字段归并成计数结果。
=====
【在项目中的角色】
它属于轻量级工具模块，避免高层代码重复写字段统计逻辑。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. 输入既可能是原始消息，也可能是已经聚合好的行；2. 这里不会依赖重型存储组件；3. 返回结果是 `(值, 计数)` 元组列表。
=====
【谁调用它？】
通常由各类存储连接器在整理搜索结果时调用。
"""


def aggregate_by_field(messages: list | None, field_name: str) -> list[tuple[str, int]]:
    """
    把消息结果按指定字段聚合成计数列表。
    """
    if not messages:
        return []

    counts: dict[str, int] = {}
    result: list[tuple[str, int]] = []

    for doc in messages:
        if "value" in doc and "count" in doc:
            result.append((doc["value"], doc["count"]))
            continue

        if field_name not in doc:
            continue

        v = doc[field_name]
        if isinstance(v, list):
            for vv in v:
                if isinstance(vv, str):
                    key = vv.strip()
                    if key:
                        counts[key] = counts.get(key, 0) + 1
        elif isinstance(v, str):
            key = v.strip()
            if key:
                counts[key] = counts.get(key, 0) + 1

    if counts:
        for k, v in counts.items():
            result.append((k, v))

    return result
