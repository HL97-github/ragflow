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
Agent 包入口与画布运行时总览
================================================================================

【这个文件是干什么的？】
  这个包初始化文件本身几乎不放业务逻辑，主要用于标记 `agent/` 是一个可导入的
  Python 包，让外部模块可以通过 `agent.xxx` 访问画布、Component 与 DSL 相关实现。

【在项目中的角色】
  - 作为 Agent 画布运行时的包入口，承载 `agent.canvas`、`agent.component`、
    `agent.dsl_migration` 等核心子模块。
  - 帮助工作流执行器、API 层和测试代码以统一路径导入 Agent 相关能力。

【几个初学者需要知道的概念】
  - `agent/` 这里说的 Agent，不只是大模型本身，更是“节点化工作流运行时”。
  - 画布（Canvas）会把 DSL 描述的节点图加载成 Python 对象后再逐个执行。

【谁调用它？】
  - Python 导入系统。
  - 仓库中所有通过 `import agent...` 使用 Agent 运行时的模块。
================================================================================
"""
