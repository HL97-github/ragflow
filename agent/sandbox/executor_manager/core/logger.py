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
这个文件集中创建 executor_manager 使用的日志对象。

【在项目中的角色】
它提供统一的 `logger`，让 API、容器管理、安全分析、代码执行等模块都能输出风格一致的日志，便于排查线上问题。

【几个初学者需要知道的概念】
1. logger：Python 标准日志对象，用来记录运行时信息、警告和错误。
2. `basicConfig`：快速设置全局日志级别等基础行为。
3. 统一日志入口：多个模块共享同一个 logger，排查问题时更容易按名字过滤。

【谁调用它？】
几乎整个 executor_manager 子系统都会导入这里的 `logger` 来写日志，例如 `api.handlers`、`core.container`、`services.execution` 和 `services.security`。
"""
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sandbox")
