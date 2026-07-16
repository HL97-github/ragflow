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
生成参数提取辅助工具
================================================================================

【这个文件是干什么的？】
  这个模块负责从请求体中提取、移除和合并生成参数，例如温度、top_p、
  惩罚项和最大 token 数。它本身不处理 HTTP，只给 REST API 层提供可复用
  的小工具函数。

【在项目中的角色】
  - 统一管理与 LLM 生成参数相关的键名。
  - 避免各个接口重复写参数拷贝和合并逻辑。
  - 让对话/机器人配置更新时的参数处理更清晰。

【几个初学者需要知道的概念】
  - 生成参数：控制模型输出风格与长度的配置项。
  - `req`：通常是解析后的请求字典。
  - `dialog.llm_setting`：对话对象上保存的模型配置。

【谁调用它？】
  - `api/apps/restful_apis/` 下处理对话、机器人和模型配置的接口模块。
================================================================================
"""


from copy import deepcopy

GENERATION_CONFIG_KEYS = ("temperature", "top_p", "frequency_penalty", "presence_penalty", "max_tokens")


def extract_generation_config(req):
    """从请求字典中提取本次显式传入的生成参数。"""
    return {key: req[key] for key in GENERATION_CONFIG_KEYS if key in req and req[key] is not None}


def pop_generation_config(req):
    """提取生成参数后，顺手从原请求字典中删除这些键。"""
    generation_config = extract_generation_config(req)
    for key in GENERATION_CONFIG_KEYS:
        req.pop(key, None)
    return generation_config


def merge_generation_config(dialog, generation_config):
    """把生成参数合并回对话对象的 `llm_setting` 配置中。"""
    if not generation_config:
        return
    llm_setting = deepcopy(getattr(dialog, "llm_setting", None) or {})
    llm_setting.update(generation_config)
    dialog.llm_setting = llm_setting
