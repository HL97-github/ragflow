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
汇总 RAGFlow Python SDK 中各类资源模块
================================================================================

【这个文件是干什么的？】
    汇总 RAGFlow Python SDK 中各类资源模块。

    当前目录包含数据集、文档、分块、会话、聊天助手、智能体和记忆体等对象定义。

【在项目中的角色】
  - 作为 SDK 子包入口，统一汇总各资源模块，方便按模块导入。

【几个初学者需要知道的概念】
    一般由 `ragflow_sdk` 包内部导入使用，业务侧通常无需直接依赖本模块。

    本文件主要承担包级说明职责，不包含运行逻辑。

【谁调用它？】
  - 由 `ragflow_sdk` 包入口或需要按模块导入的调用方使用。
================================================================================
"""
