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
api.utils 包初始化：反序列化钩子
================================================================================

【这个文件是干什么的？】
  作为 `api.utils` 包的入口，并提供 `from_dict_hook`：
  在 JSON 反序列化时，若遇到带 type/module/data 结构的字典，尝试动态 import
  对应类并调用构造函数还原对象。

【在项目中的角色】
  - 常配合 `json.loads(..., object_hook=from_dict_hook)` 使用。
  - 与 `api/utils/json_encode.py` 里的 `to_dict_with_type` 成对：一边带类型写出，一边还原。

【几个初学者需要知道的概念】
  - object_hook：json.loads 解析每一个 dict 时都会调用的回调。
  - importlib.import_module：运行时按字符串导入模块（动态反射）。
  - getattr(module, "ClassName")：从模块里取出类对象。

【谁调用它？】
  - 需要把「带类型信息的 JSON」还原成 Python 对象的代码路径。
================================================================================
"""
import importlib


def from_dict_hook(in_dict: dict):
    """
    JSON object_hook：把 ``{"type","module","data"}`` 结构还原成对象实例。

    - 若没有 type/data 键：原样返回字典。
    - 若 module 为 None：直接返回 data（不再实例化类）。
    - 否则：import 模块，取 type 对应类，用 data 作关键字参数构造实例。
    """
    if "type" in in_dict and "data" in in_dict:
        if in_dict["module"] is None:
            return in_dict["data"]
        else:
            # 动态导入：例如 module="api.xxx", type="SomeClass"
            return getattr(importlib.import_module(
                in_dict["module"]), in_dict["type"])(**in_dict["data"])
    else:
        return in_dict
