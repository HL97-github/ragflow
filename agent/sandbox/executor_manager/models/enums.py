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
这个文件定义 executor_manager 共用的枚举类型，例如支持的语言、执行结果状态、资源限制类型和未授权访问类型。

【在项目中的角色】
它为整个子系统提供统一的“有限取值集合”，避免不同模块各自用随意字符串表示状态，从而降低拼写错误和分支判断混乱的风险。

【几个初学者需要知道的概念】
1. 枚举（Enum）：把一组固定值收拢成具名类型。
2. 状态码语义：执行成功、程序错误、资源超限等状态会在多个层面重复使用。
3. 强类型约束：相比裸字符串，枚举更适合被 Pydantic 和 IDE 检查。

【谁调用它？】
`api.handlers`、`core.container`、`services.execution`、`services.security` 和 `models.schemas` 都会导入这里的枚举来表达语言和执行结果。
"""
from enum import Enum


class SupportLanguage(str, Enum):
    """实现 `SupportLanguage` 相关功能。"""
    PYTHON = "python"
    NODEJS = "nodejs"


class ResultStatus(str, Enum):
    """实现 `ResultStatus` 相关功能。"""
    SUCCESS = "success"
    PROGRAM_ERROR = "program_error"
    RESOURCE_LIMIT_EXCEEDED = "resource_limit_exceeded"
    UNAUTHORIZED_ACCESS = "unauthorized_access"
    RUNTIME_ERROR = "runtime_error"
    PROGRAM_RUNNER_ERROR = "program_runner_error"


class ResourceLimitType(str, Enum):
    """实现 `ResourceLimitType` 相关功能。"""
    TIME = "time"
    MEMORY = "memory"
    OUTPUT = "output"


class UnauthorizedAccessType(str, Enum):
    """实现 `UnauthorizedAccessType` 相关功能。"""
    DISALLOWED_SYSCALL = "disallowed_syscall"
    FILE_ACCESS = "file_access"
    NETWORK_ACCESS = "network_access"


class RuntimeErrorType(str, Enum):
    """实现 `RuntimeErrorType` 相关功能。"""
    SIGNALLED = "signalled"
    NONZERO_EXIT = "nonzero_exit"
