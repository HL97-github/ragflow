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
模块名称：chatgpt-on-wechat 插件导出模块。
================================================================================

【这个文件是干什么的？】
  模块名称：chatgpt-on-wechat 插件导出模块。
  主要职责：在插件包初始化时启用运行期类型检查，并统一导出 RAGFlow 聊天插件主类。
  关键组成：模块负责调用 `beartype_this_package()`，同时从子模块中引入 `RAGFlowChat` 并设置公开导出列表。
  使用说明：外部插件加载器通常只需要导入本包，即可完成类型检查初始化并获取主要插件类。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

from beartype.claw import beartype_this_package

beartype_this_package()

from .ragflow_chat import RAGFlowChat

__all__ = ["RAGFlowChat"]
