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
这个文件用于标记 `models` 目录是一个 Python 包。

【在项目中的角色】
`models` 包集中放置 executor_manager 的数据结构定义，例如枚举和值对象；这个文件本身不承载逻辑，只负责包层级组织。

【几个初学者需要知道的概念】
1. model：描述请求、响应或内部状态的数据结构。
2. 枚举：一组有限且固定的取值，适合表示状态、语言类型等。
3. 包结构：把模型定义集中放在一起，便于接口层和服务层共享。

【谁调用它？】
通常不会直接调用，而是在导入 `models.enums`、`models.schemas` 时自动参与包加载。
"""
