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
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  rag.flow 解析流水线包。
  核心对象：
  定义流水线节点、参数模型或上下游数据结构，并协调组件间的数据传递。
  处理流程：
  通常先读取上游输出，再完成解析、切块、抽取或编排处理，最后写回统一结果。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  该文件位于 rag/flow 流水线层，本次仅补中文学习注释，不调整任何业务逻辑。
================================================================================
"""

import importlib
import inspect
import pkgutil
from pathlib import Path
from types import ModuleType
from typing import Dict, Type

__all_classes: Dict[str, Type] = {}

_pkg_dir = Path(__file__).resolve().parent
_pkg_name = __name__


def _should_skip_module(mod_name: str) -> bool:
    """
    判断是否需要skipmodule。
    """
    leaf = mod_name.rsplit(".", 1)[-1]
    return leaf in {"__init__"} or leaf.startswith("__") or leaf.startswith("_") or leaf.startswith("base")


def _import_submodules() -> None:
    """
    处理importsubmodules。
    """
    for modinfo in pkgutil.walk_packages([str(_pkg_dir)], prefix=_pkg_name + "."):  # noqa: F821
        mod_name = modinfo.name
        if _should_skip_module(mod_name):  # noqa: F821
            continue
        try:
            module = importlib.import_module(mod_name)
            _extract_classes_from_module(module)  # noqa: F821
        except ImportError as e:
            print(f"Warning: Failed to import module {mod_name}: {e}")


def _extract_classes_from_module(module: ModuleType) -> None:
    """
    提取classesfrommodule。
    """
    for name, obj in inspect.getmembers(module):
        if inspect.isclass(obj) and obj.__module__ == module.__name__ and not name.startswith("_"):
            __all_classes[name] = obj
            globals()[name] = obj


_import_submodules()

__all__ = list(__all_classes.keys()) + ["__all_classes"]

del _pkg_dir, _pkg_name, _import_submodules, _extract_classes_from_module
