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
文件路径工具（你可以把它理解成“项目根目录定位器”）
================================================================================

【这个文件是干什么的？】
  提供和项目目录结构有关的基础工具，例如获取仓库根目录、遍历文件树。

【在项目中的角色】
  - 许多配置、日志、依赖缓存都会先通过这里定位项目根目录，再拼出绝对路径。
  - 避免各模块自己手写一套“往上跳几层目录”的逻辑。

【几个初学者需要知道的概念】
  - `os.path.abspath()` 用来把路径规范成绝对路径。
  - 环境变量 `RAG_PROJECT_BASE` / `RAG_DEPLOY_BASE` 可以覆盖默认根目录。
  - `yield` 表示这是一个生成器函数，会按需逐个产出结果。

【谁调用它？】
  - 配置加载、日志初始化、token 缓存、版本读取等所有需要项目根路径的模块。
================================================================================
"""

import os

PROJECT_BASE = None


def _default_project_base_directory():
    """推导默认项目根目录：即 `common/` 的上一层目录。"""
    return os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            os.pardir,
        )
    )


def get_project_base_directory(*args):
    """返回项目根目录；若传入子路径片段，则自动拼接成完整路径。"""
    global PROJECT_BASE

    project_base = os.getenv("RAG_PROJECT_BASE") or os.getenv("RAG_DEPLOY_BASE")
    if not project_base:
        if PROJECT_BASE is None:
            PROJECT_BASE = _default_project_base_directory()
        project_base = PROJECT_BASE

    if args:
        return os.path.join(project_base, *args)
    return project_base


def traversal_files(base):
    """递归遍历目录下的所有文件，并逐个返回绝对路径。"""
    for root, ds, fs in os.walk(base):
        for f in fs:
            fullname = os.path.join(root, f)
            yield fullname
