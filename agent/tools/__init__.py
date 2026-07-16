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
Tools 包自动注册入口
================================================================================

【这个文件是干什么的？】
这个文件负责扫描 `agent/tools/` 目录下的 Python 模块，自动导入每个工具模块，并把其中可公开的工具类注册到当前包命名空间。
【在项目中的角色】
它相当于工具层的总装配入口，让上层代码不需要手工逐个 import 工具类，就能统一发现 Agent 可调用的外部工具。
【几个初学者需要知道的概念】
- Python 包的 `__init__.py` 会在包被导入时执行。
- `importlib.import_module()` 可以按模块名动态导入文件。
- `inspect.getmembers()` 可以反射式地找出模块里定义的类。
【谁调用它？】
通常由加载工具目录的初始化流程、`AgentWithTools` 的装配逻辑或其他需要拿到工具类列表的注册代码调用。
================================================================================
"""

import os
import importlib
import inspect
from types import ModuleType
from typing import Dict, Type

_package_path = os.path.dirname(__file__)
__all_classes: Dict[str, Type] = {}


def _import_submodules() -> None:
    """遍历当前目录并导入子模块，把其中的公开工具类注册出来。"""
    for filename in os.listdir(_package_path):  # noqa: F821
        if filename.startswith("__") or not filename.endswith(".py") or filename.startswith("base"):
            continue
        module_name = filename[:-3]

        try:
            module = importlib.import_module(f".{module_name}", package=__name__)
            _extract_classes_from_module(module)  # noqa: F821
        except ImportError as e:
            print(f"Warning: Failed to import module {module_name}: {str(e)}")


def _extract_classes_from_module(module: ModuleType) -> None:
    """从模块对象中提取当前模块定义的公开类。"""
    for name, obj in inspect.getmembers(module):
        if inspect.isclass(obj) and obj.__module__ == module.__name__ and not name.startswith("_"):
            __all_classes[name] = obj
            globals()[name] = obj


_import_submodules()

__all__ = list(__all_classes.keys()) + ["__all_classes"]

del _package_path, _import_submodules, _extract_classes_from_module
