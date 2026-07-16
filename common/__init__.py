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
common 包初始化文件（你可以把它理解成“通用工具箱的入口”）
================================================================================

【这个文件是干什么的？】
  让 `common/` 目录成为一个可被 Python import 的包。
  这个文件本身几乎不放运行逻辑，主要承担“包声明”和总览说明的作用。

【在项目中的角色】
  - `common/` 放的是后端各层都会复用的基础工具：配置、日志、时间、字符串、HTTP 等。
  - 其他模块可以通过 `from common.xxx import yyy` 直接引用这些通用能力。

【几个初学者需要知道的概念】
  - `__init__.py` 的存在，会让当前目录被 Python 识别为 package（包）。
  - 初始化文件可以很轻量；如果这里塞太多逻辑，`import common` 时就会额外执行很多代码。

【谁调用它？】
  - 几乎所有 `import common...` 的代码都会先经过这个包层级。
================================================================================
"""
