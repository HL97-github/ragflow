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

# from beartype.claw import beartype_this_package
# beartype_this_package()
"""
【这个文件是干什么的？】
作为 `rag` 包的入口文件，承接检索增强生成相关子模块的包级初始化。

=====
【在项目中的角色】
它位于检索增强核心命名空间的最外层，通常只保留轻量初始化逻辑，避免导入时产生额外副作用。

=====
【几个初学者需要知道的概念】
1. 包初始化文件主要负责暴露命名空间，而不是承载复杂业务。
2. 这里可以放可选的包级钩子，例如类型检查或运行时校验开关。
3. 导入 `rag.xxx` 时，Python 会先执行这个文件。

=====
【谁调用它？】
Python 导入系统，以及仓库里所有通过 `import rag` 或 `from rag ...` 间接触发包加载的模块。
"""

