"""
【这个文件是干什么的？】
处理模型密钥配置的规范化转换。

=====
【在项目中的角色】
它是小型工具模块，负责把字符串或 JSON 形式的密钥载荷整理成统一格式。

=====
【几个初学者需要知道的概念】
1. 有些模型配置在 UI 和后端之间会以 JSON 字符串传递。
2. 规范化密钥格式有利于下游 provider 复用。
3. 工具函数虽然小，但能减少重复解析代码。

=====
【谁调用它？】
`rag.llm` 下多个 provider 适配类会调用它。
"""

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
import json


def _normalize_replicate_key(key):
    """
    做什么：
    - 对输入数据执行 `_normalize_replicate_key` 对应的整理或转换。

    关键参数：
    - `key`：模型密钥或认证配置。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    if isinstance(key, dict):
        if "api_key" in key:
            return key.get("api_key")
        return json.dumps(key)
    if isinstance(key, str):
        try:
            payload = json.loads(key)
            if isinstance(payload, dict) and "api_key" in payload:
                return payload.get("api_key")
        except (json.JSONDecodeError, TypeError):
            pass
    return key


__all__ = ["_normalize_replicate_key"]
