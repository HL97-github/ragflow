#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
标签特征解析工具（把 tag score 映射整理成干净结构）
================================================================================

【这个文件是干什么的？】
  负责解析和校验标签特征（tag features），也就是“标签名 -> 分数”的映射结构。

【在项目中的角色】
  - 上游传来的特征数据可能是 dict、JSON 字符串，甚至是 Python literal 字符串；
    这里统一把它们整理成安全、可计算的结构。
  - 校验阶段会过滤掉空键、布尔值、非有限数值等脏数据。

【几个初学者需要知道的概念】
  - finite number 指不是 `NaN`、`inf`、`-inf` 的正常数字。
  - 解析（parse）和校验（validate）是两个阶段：前者尽量接受输入，后者严格约束格式。

【谁调用它？】
  - 需要接收标签权重、做标签检索或打分融合的模块。
================================================================================
"""

import ast
import json
import math


def parse_tag_features(raw, *, allow_json_string=True, allow_python_literal=False):
    """
    尽量把原始输入解析成 `{tag: score}` 字典。

    若解析失败，或结果不是字典，则返回空字典。
    """
    if raw is None:
        return {}

    parsed = raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        parsed = None
        if allow_json_string:
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = None
        if parsed is None and allow_python_literal:
            try:
                parsed = ast.literal_eval(raw)
            except Exception:
                parsed = None
        if parsed is None:
            return {}
    elif not isinstance(raw, dict):
        return {}

    if not isinstance(parsed, dict):
        return {}

    cleaned = {}
    for key, value in parsed.items():
        if not isinstance(key, str):
            continue
        key = key.strip()
        if not key:
            continue
        # 布尔值虽然在 Python 里是 int 的子类，但这里不应被当成分数。
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            cleaned[key] = float(value)
    return cleaned


def validate_tag_features(raw):
    """
    严格校验标签特征结构，并返回清洗后的结果。

    要求：
    - key 必须是非空字符串
    - value 必须是大于 0 的有限数字
    """
    if raw is None:
        return None

    if not isinstance(raw, dict):
        raise ValueError("must be an object mapping string tags to finite numeric scores")

    cleaned = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError("keys must be strings")
        key = key.strip()
        if not key:
            raise ValueError("keys must be non-empty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("values must be finite numbers greater than 0")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError("values must be finite numbers greater than 0")
        cleaned[key] = numeric

    return cleaned
