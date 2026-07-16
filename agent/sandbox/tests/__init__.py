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
Sandbox 测试包入口（归档 provider 与安全相关测试）
================================================================================

【这个文件是干什么的？】
  标记 `agent.sandbox.tests` 为一个 Python 测试包，并作为这组 Sandbox 测试文件的入口说明。

【在项目中的角色】
  - 它本身几乎不承载逻辑，但能帮助读代码的人快速理解这一组测试覆盖什么主题。
  - 这些测试主要覆盖 provider 抽象层、执行协议、安全检查和阿里云集成。

【几个初学者需要知道的概念】
  - 测试包和业务包一样，也可以有模块级 docstring。
  - `__init__.py` 的存在能让 Python 把目录识别成可导入包。
  - 这里不是测试入口脚本，真正执行测试通常还是通过 `pytest`。

【谁调用它？】
  - `pytest`
  - 需要以包路径导入测试工具的开发者
================================================================================
"""
