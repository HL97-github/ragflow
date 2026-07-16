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
这个文件用于标记 `services` 目录是一个 Python 包。

【在项目中的角色】
`services` 包承载 executor_manager 的核心业务服务，例如执行代码、限流和安全分析；这个文件本身不写业务逻辑，只负责包组织。

【几个初学者需要知道的概念】
1. service 层：通常放“真正做事”的业务逻辑。
2. 包结构：把同类职责模块聚合起来，方便 API 层调用。
3. 与 core 的区别：`core` 更偏基础设施，`services` 更偏业务流程。

【谁调用它？】
不会被直接调用，而是在其他模块导入 `services.execution`、`services.limiter`、`services.security` 时自动参与加载。
"""
