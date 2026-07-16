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
这个文件负责创建请求限流器，并定义超出限流时返回给客户端的统一响应。

【在项目中的角色】
它属于 executor_manager 的防护层。因为代码执行请求比较消耗资源，所以需要先在入口处做频率限制，避免短时间内大量请求把容器池和宿主机压垮。

【几个初学者需要知道的概念】
1. 限流：限制单位时间内允许通过的请求数量。
2. `Limiter`：`slowapi` 提供的限流核心对象。
3. 异常转响应：当请求超限时，框架会抛异常，这里把它转换成统一的数据结构。

【谁调用它？】
`api.handlers` 会使用这里的 `limiter` 装饰 `run_code_handler()`；`main.py` 会注册这里的 `rate_limit_exceeded_handler()` 作为异常处理器。
"""
from fastapi import Request
from fastapi.responses import JSONResponse
from models.enums import ResultStatus
from models.schemas import CodeExecutionResult
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)


async def rate_limit_exceeded_handler(request: Request, exc: Exception) -> JSONResponse:
    """把限流异常转换成统一的 JSON 响应结构。"""
    if isinstance(exc, RateLimitExceeded):
        return JSONResponse(
            content=CodeExecutionResult(
                status=ResultStatus.PROGRAM_RUNNER_ERROR,
                stdout="",
                stderr="Too many requests, please try again later",
                exit_code=-429,
                detail="Too many requests, please try again later",
            ).model_dump(),
        )
    raise exc
