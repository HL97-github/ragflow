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
# distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

"""
================================================================================
Sandbox providers 包入口（集中导出所有执行后端）
================================================================================

【这个文件是干什么的？】
  统一导出 Sandbox provider 相关的抽象、管理器和具体实现，外部模块只需从
  `agent.sandbox.providers` import，即可拿到当前支持的执行后端类型。

【在项目中的角色】
  - 它是 provider 子包的门面文件，减少调用方对内部文件布局的直接依赖。
  - 它把“本地执行、E2B、SSH、自托管、阿里云”等后端收敛到同一个命名空间下。

【几个初学者需要知道的概念】
  - provider 可以理解为“代码执行后端适配器”，负责把统一接口翻译成具体平台调用。
  - `__all__` 用来声明这个包对外公开导出的符号。
  - 这里不负责执行代码，只负责组织导入关系。

【谁调用它？】
  - `agent/sandbox/client.py`
  - 需要枚举或实例化 provider 的其他模块与测试
================================================================================
"""

from .base import SandboxProvider, SandboxInstance, ExecutionResult, SandboxProviderConfigError
from .manager import ProviderManager
from .self_managed import SelfManagedProvider
from .aliyun_codeinterpreter import AliyunCodeInterpreterProvider
from .e2b import E2BProvider
from .local import LocalProvider
from .ssh import SSHProvider

__all__ = [
    "SandboxProvider",
    "SandboxInstance",
    "ExecutionResult",
    "SandboxProviderConfigError",
    "ProviderManager",
    "SelfManagedProvider",
    "AliyunCodeInterpreterProvider",
    "E2BProvider",
    "LocalProvider",
    "SSHProvider",
]
