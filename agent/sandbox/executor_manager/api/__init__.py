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
这个文件用于标记 `api` 目录是一个 Python 包，本身不承载具体业务逻辑。

【在项目中的角色】
它让 executor_manager 的接口层代码可以按包结构组织，便于 `main.py`、路由模块和处理函数模块之间互相导入。

【几个初学者需要知道的概念】
1. `__init__.py`：告诉 Python 这个目录可以当作包来导入。
2. 包：把相关模块放在一起的目录结构，方便按职责分层。
3. API 层：专门处理 HTTP 路由、请求和响应的代码区域。

【谁调用它？】
通常不会被业务代码显式调用，而是在 Python 导入 `api.routes`、`api.handlers` 等模块时自动参与包加载。
"""
