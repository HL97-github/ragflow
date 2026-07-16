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
这个文件定义 executor_manager 的请求与响应数据模型，包括执行请求、执行结果、结构化返回值以及产物文件信息。

【在项目中的角色】
它位于接口层和服务层之间，负责约束输入输出的数据形状，让 FastAPI、Pydantic 与下游执行逻辑之间有统一的契约。

【几个初学者需要知道的概念】
1. Pydantic 模型：用 Python 类描述 JSON 结构，并自动完成校验与序列化。
2. schema：接口收什么、回什么，都可以通过模型清楚表达。
3. base64：这里既用于传入源码，也用于传回二进制文件内容。
4. 结构化结果：除了标准输出外，执行代码还可以通过 `main()` 返回一个 JSON 兼容值。

【谁调用它？】
`api.handlers` 用它接收请求和返回响应，`services.execution` 用它构造执行结果，限流与错误处理逻辑也会复用这里的响应模型。
"""
import base64
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from models.enums import ResourceLimitType, ResultStatus, RuntimeErrorType, SupportLanguage, UnauthorizedAccessType


class ArtifactItem(BaseModel):
    """实现 `ArtifactItem` 相关功能。"""
    name: str
    mime_type: str
    size: int
    content_b64: str


class ExecutionStructuredResult(BaseModel):
    """封装 `ExecutionStructuredResult` 的结果数据。"""
    present: bool
    value: Any = None
    type: str = "json"


class CodeExecutionResult(BaseModel):
    """封装 `CodeExecutionResult` 的结果数据。"""
    status: ResultStatus
    stdout: str
    stderr: str
    exit_code: int
    detail: Optional[str] = None

    # 记录代码执行期间采集到的资源使用情况。
    time_used_ms: Optional[float] = None
    memory_used_kb: Optional[float] = None

    # 细分错误原因，便于前端或调用方做更精确的展示与处理。
    resource_limit_type: Optional[ResourceLimitType] = None
    unauthorized_access_type: Optional[UnauthorizedAccessType] = None
    runtime_error_type: Optional[RuntimeErrorType] = None

    # 保存代码执行生成的文件产物，例如图片、PDF、CSV 等。
    artifacts: list[ArtifactItem] = []

    # 保存 `main()` 的结构化返回值，与 stdout 这种纯文本输出区分开。
    result: Optional[ExecutionStructuredResult] = None


class CodeExecutionRequest(BaseModel):
    """实现 `CodeExecutionRequest` 相关功能。"""
    code_b64: str = Field(..., description="Base64 encoded code string")
    language: SupportLanguage = Field(default=SupportLanguage.PYTHON, description="Programming language")
    arguments: Optional[dict] = Field(default={}, description="Arguments")

    @field_validator("code_b64")
    @classmethod
    def validate_base64(cls, v: str) -> str:
        """校验`base64`。"""
        try:
            base64.b64decode(v, validate=True)
            return v
        except Exception as e:
            raise ValueError(f"Invalid base64 encoding: {str(e)}")
