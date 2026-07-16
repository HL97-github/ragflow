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
【这个文件是干什么的？】
这个文件提供消息处理小工具，目前主要负责从 LLM 返回文本中提取 JSON 结果。
=====
【在项目中的角色】
它在项目中承担轻量解析辅助角色，避免解析逻辑散落在业务代码里。
=====
【几个初学者需要知道的概念】
初学者需要知道：1. LLM 常把 JSON 包在 Markdown 代码块里；2. 解析时要先做清洗；3. 解析失败时这里返回空字典而不是抛异常。
=====
【谁调用它？】
通常由调用大模型并期望得到结构化结果的记忆流程调用。
"""

import json


def get_json_result_from_llm_response(response_str: str) -> dict:
    """
    从大模型返回文本中清洗并解析 JSON 结果。
    """
    try:
        clean_str = response_str.strip()
        if clean_str.startswith("```json"):
            clean_str = clean_str[7:]  # Remove the starting ```json
        if clean_str.endswith("```"):
            clean_str = clean_str[:-3]  # Remove the ending ```

        return json.loads(clean_str.strip())
    except (ValueError, json.JSONDecodeError):
        return {}
