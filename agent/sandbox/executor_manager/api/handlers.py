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
这个文件实现 executor_manager 的 HTTP 处理函数，包括健康检查接口和代码执行接口。

【在项目中的角色】
它位于 API 层和服务层之间：一方面接收 FastAPI 解析好的请求对象，另一方面调用安全检查、容器执行等下层服务，并把结果整理成统一响应模型。

【几个初学者需要知道的概念】
1. handler：收到 HTTP 请求后真正执行逻辑的函数。
2. base64：这里用它传递源码文本，避免直接在 JSON 中嵌入多行代码时出现转义问题。
3. 信号量：用于限制同一时刻能并发占用多少个执行容器。
4. 安全扫描：在真正运行代码前，先做一次静态检测，阻止明显危险的代码进入容器。

【谁调用它？】
`api.routes` 会把这些函数注册为路由处理器；当客户端请求 `/`、`/healthz` 或 `/run` 时，FastAPI 最终会调用这里的函数。
"""
import base64

from core.container import _CONTAINER_EXECUTION_SEMAPHORES
from core.logger import logger
from fastapi import Request
from models.enums import ResultStatus, SupportLanguage
from models.schemas import CodeExecutionRequest, CodeExecutionResult
from services.execution import execute_code
from services.limiter import limiter
from services.security import analyze_code_security


async def healthz_handler():
    """返回最简单的存活状态，供健康检查使用。"""
    return {"status": "ok"}


@limiter.limit("5/second")
async def run_code_handler(req: CodeExecutionRequest, request: Request):
    """接收执行请求，先做安全与并发控制，再把代码交给执行服务。"""
    logger.info("🟢 Received /run request")

    async with _CONTAINER_EXECUTION_SEMAPHORES[req.language]:
        code = base64.b64decode(req.code_b64).decode("utf-8")
        if req.language == SupportLanguage.NODEJS:
            # Node.js 代码需要显式导出 `main`，这样 runner 才能稳定找到入口函数。
            code += "\n\nmodule.exports = { main };"
            req.code_b64 = base64.b64encode(code.encode("utf-8")).decode("utf-8")
        is_safe, issues = analyze_code_security(code, language=req.language)
        if not is_safe:
            issue_details = "\n".join([f"Line {lineno}: {issue}" for issue, lineno in issues])
            return CodeExecutionResult(status=ResultStatus.PROGRAM_RUNNER_ERROR, stdout="", stderr=issue_details, exit_code=-999, detail="Code is unsafe")

        try:
            return await execute_code(req)
        except Exception as e:
            return CodeExecutionResult(status=ResultStatus.PROGRAM_RUNNER_ERROR, stdout="", stderr=str(e), exit_code=-999, detail="unhandled_exception")
