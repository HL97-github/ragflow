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
这个文件是 executor_manager 服务的 FastAPI 入口，负责创建应用对象、挂载路由，并把限流器和异常处理器接到应用上。

【在项目中的角色】
它相当于这个子服务的启动装配层：真正的代码执行、容器池管理和安全检测分别在其他模块里完成，这里只负责把这些能力组装成一个可以对外提供 HTTP 接口的服务。

【几个初学者需要知道的概念】
1. FastAPI 应用对象：用于承载路由、中间状态和生命周期钩子。
2. lifespan：应用启动和关闭时会执行的异步初始化/清理逻辑，这里会去初始化容器池。
3. limiter：用于限制请求频率，避免代码执行接口被瞬时打爆。
4. exception handler：把特定异常统一转换成结构化 HTTP 响应。

【谁调用它？】
通常由 Uvicorn、容器启动命令或上层部署脚本导入 `app` 来启动服务；运行后的 HTTP 请求则会进一步进入 `api.routes` 里注册的处理函数。
"""
from api.routes import router as api_router
from core.config import init
from fastapi import FastAPI
from services.limiter import limiter, rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

app = FastAPI(lifespan=init())
app.include_router(api_router)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
