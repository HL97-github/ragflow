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
这个文件用于标记 `core` 目录是一个 Python 包，本身没有额外业务逻辑。

【在项目中的角色】
`core` 包集中放置 executor_manager 的底层公共能力，例如配置初始化、容器池管理和日志对象；这个 `__init__.py` 负责让这些模块能以包形式被导入。

【几个初学者需要知道的概念】
1. core 层：通常存放跨模块复用的底层基础设施代码。
2. `__init__.py`：目录成为包后，模块间导入路径会更稳定。
3. 包导入：例如 `from core.config import init` 依赖的就是这个包结构。

【谁调用它？】
不会被直接调用，而是在其他模块导入 `core.config`、`core.container`、`core.logger` 时自动参与加载。
"""
