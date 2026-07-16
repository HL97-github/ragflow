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
Component 组件注册与动态导入
================================================================================

【这个文件是干什么的？】
  自动扫描 `agent/component/` 目录下的组件模块，把里面公开的类注册到包级命名空间，
  这样 Canvas 只靠字符串类名就能动态拿到对应的参数类和组件类。

【在项目中的角色】
  - 它是 Component 运行时的“注册表入口”。
  - `component_class()` 会在工作流加载时，把 DSL 里的 `component_name` 解析成
    真正的 Python 类对象。

【几个初学者需要知道的概念】
  - 动态导入（dynamic import）指运行时根据文件名或字符串决定导入哪个模块。
  - 组件目录里通常会成对出现 `XxxParam` 与 `Xxx`，前者描述参数，后者负责执行。

【谁调用它？】
  - `agent.canvas.Graph.load()`
  - `agent.component.agent_with_tools.Agent._load_tool_obj()`
  - 其他需要按类名查找组件实现的代码路径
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
    """导入组件目录下的公开模块，并提取其中的公开类。"""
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
    """把模块内定义的公开类挂到当前包命名空间并写入注册表。"""
    for name, obj in inspect.getmembers(module):
        if inspect.isclass(obj) and obj.__module__ == module.__name__ and not name.startswith("_"):
            __all_classes[name] = obj
            globals()[name] = obj


_import_submodules()

__all__ = list(__all_classes.keys()) + ["__all_classes"]

del _package_path, _import_submodules, _extract_classes_from_module


def component_class(class_name):
    """按类名查找并返回组件/工具/流程相关类。"""
    for module_name in ["agent.component", "agent.tools", "rag.flow"]:
        try:
            return getattr(importlib.import_module(module_name), class_name)
        except Exception:
            # 这里故意静默尝试多个命名空间；最终统一在末尾抛出断言错误。
            pass
    assert False, f"Can't import {class_name}"
