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
api 包初始化文件（你可以把整个 api/ 目录理解成「后端业务层」）
================================================================================

【这个文件是干什么的？】
  Python 里，目录下放一个 `__init__.py`，这个目录就会变成「包」(package)，
  别人才能写 `import api` 或 `from api.xxx import yyy`。
  本文件几乎是空的：目前故意不在这里放很多初始化逻辑，避免 import api 时
  拖慢启动、或引入不必要的依赖。

【在项目中的角色】
  - `api/` 是 RAGFlow 后端的入口包：路由、数据库服务、工具函数等都在这里。
  - 真正干活的子模块在：apps/（HTTP 接口）、db/（数据访问）、utils/（工具）等。
  - 主程序 `api/ragflow_server.py` 启动时会 import 这些子模块，而不是依赖本文件。

【几个初学者需要知道的概念】
  - 包 (package)：带 `__init__.py` 的文件夹，可被 import。
  - 下面被注释掉的 beartype：是一种运行时类型检查库；开启后会检查函数参数类型。
    开发时可选，生产环境通常关掉以免影响性能。

【谁会碰到这个文件？】
  - 几乎所有 `from api...` 的代码都会经过「包 api」，但未必执行这里的业务代码。
  - 你阅读源码时，把它当成「api 包的名片」即可。
================================================================================
"""

# from beartype.claw import beartype_this_package
# beartype_this_package()
# ↑ 若取消注释：整个 api 包内带类型注解的函数会在运行时被 beartype 检查参数类型。
