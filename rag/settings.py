#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
为 `rag` 包预留独立配置入口，便于后续把检索增强相关设置集中管理。

=====
【在项目中的角色】
它是包内配置层的占位文件，用来保持命名稳定，避免配置散落在业务模块中。

=====
【几个初学者需要知道的概念】
1. 空的配置模块也有价值，因为它先把导入路径固定下来。
2. 项目里同时存在全局配置与子系统配置时，子系统配置模块可以降低耦合。
3. 后续如果补充常量或配置解析逻辑，通常会先落到这里。

=====
【谁调用它？】
当前主要由维护者和后续扩展代码按需导入；现阶段更像一个稳定的配置挂载点。
"""

