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
浮点数辅助函数（把“不规范输入”尽量稳妥地变成数值）
================================================================================

【这个文件是干什么的？】
  提供少量和浮点数转换、百分比归一化有关的帮助函数。

【在项目中的角色】
  - 上层业务经常会收到字符串、空值、非法值，这里负责把它们整理成可比较的数值。
  - 避免在排序、配置解析、阈值比较时因为异常输入直接抛错。

【几个初学者需要知道的概念】
  - `float("-inf")` 表示负无穷，常用于“无法解析时给一个极小默认值”。
  - “归一化”就是把输入统一转换到约定范围内，便于后续逻辑处理。

【谁调用它？】
  - 需要做数值解析、相似度阈值处理、重叠百分比处理的通用逻辑。
================================================================================
"""


def get_float(v):
    """
    把输入尽量转换为浮点数；如果是 `None` 或无法转换，则返回负无穷。

    这样做的好处是：上层在排序或比较时，不必为坏数据额外写一堆异常处理。
    """
    if v is None:
        return float("-inf")
    try:
        return float(v)
    except Exception:
        return float("-inf")


def normalize_overlapped_percent(overlapped_percent):
    """
    把重叠百分比统一规范到 `0` 到 `90` 的整数区间。

    - 若输入是 `0~1` 之间的小数，则按比例乘以 100。
    - 最终结果会被夹紧到 `[0, 90]`，避免出现过大的重叠比例。
    """
    try:
        value = float(overlapped_percent)
    except (TypeError, ValueError):
        return 0
    if 0 < value < 1:
        value *= 100
    value = int(value)
    return max(0, min(value, 90))
