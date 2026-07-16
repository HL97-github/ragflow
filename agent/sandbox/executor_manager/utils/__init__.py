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
这个文件用于标记 `utils` 目录是一个 Python 包。

【在项目中的角色】
`utils` 包放的是体量较小、通用性较强的辅助函数；这个文件本身没有逻辑，主要负责包结构声明。

【几个初学者需要知道的概念】
1. utils：通常表示一些可复用的小工具模块。
2. 包结构：让其他模块可以用 `utils.common` 这样的路径来导入工具函数。
3. 与 service 的区别：utils 更偏“通用工具”，service 更偏“业务流程”。

【谁调用它？】
不会被直接调用，而是在导入 `utils.common` 时由 Python 自动参与包加载。
"""
