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
这个文件负责定义 executor_manager 对外暴露的 HTTP 路由，并把 URL 路径绑定到具体的处理函数上。

【在项目中的角色】
它是 API 层里的“路由表”，把外部请求分发给 `api.handlers` 中真正执行业务逻辑的函数。

【几个初学者需要知道的概念】
1. 路由：URL 路径和处理函数之间的映射关系。
2. `APIRouter`：FastAPI 用来集中管理一组路由的对象。
3. 健康检查：像 `/healthz` 这种接口，通常用于让部署系统判断服务是否存活。
4. 代码执行入口：`/run` 是这个服务最核心的对外接口。

【谁调用它？】
`main.py` 会导入这里的 `router` 并挂载到 FastAPI 应用上；随后所有进入该服务的 HTTP 请求都会先经过这里的路由分发。
"""
from fastapi import APIRouter

from api.handlers import healthz_handler, run_code_handler

router = APIRouter()

router.get("/")(healthz_handler)
router.get("/healthz")(healthz_handler)
router.post("/run")(run_code_handler)
