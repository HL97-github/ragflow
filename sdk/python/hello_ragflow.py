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
演示如何读取并打印已安装 `ragflow_sdk` 包的版本号
================================================================================

【这个文件是干什么的？】
    演示如何读取并打印已安装 `ragflow_sdk` 包的版本号。

    导入 SDK 包并输出其 `__version__` 字段，适合作为最小可运行示例。

【在项目中的角色】
  - 作为最小化安装验证脚本，用来确认 `ragflow_sdk` 已正确安装并可被导入。

【几个初学者需要知道的概念】
    在已安装 `ragflow_sdk` 的环境中直接执行本脚本即可查看版本信息。

    若包未正确安装或元数据不可用，访问 `__version__` 可能抛出异常。

【谁调用它？】
  - 由开发者手动运行，快速检查 SDK 是否安装成功以及当前版本号。
================================================================================
"""

import ragflow_sdk

print(ragflow_sdk.__version__)
