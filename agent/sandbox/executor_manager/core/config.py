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
这个文件负责读取 executor_manager 的关键环境配置，并提供 FastAPI 生命周期初始化逻辑。

【在项目中的角色】
它是服务启动阶段的配置与装配中心：既决定全局超时等运行参数，也负责在应用启动时初始化容器池、在应用关闭时回收容器资源。

【几个初学者需要知道的概念】
1. 生命周期管理：服务启动和停止时要做的准备与清理动作。
2. 容器池：预先准备好一组可复用的沙箱容器，减少每次执行代码的启动开销。
3. 环境变量配置：这里把字符串配置转换成真正的数值超时。
4. `asynccontextmanager`：一种把“进入/退出”逻辑写成异步上下文管理器的方式。

【谁调用它？】
`main.py` 会调用 `init()` 把这里返回的 lifespan 挂到 FastAPI 应用上；其中又会进一步调用 `core.container` 中的容器初始化与销毁逻辑。
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from util import format_timeout_duration, parse_timeout_duration

from core.container import init_containers, teardown_containers
from core.logger import logger

TIMEOUT = parse_timeout_duration(os.getenv("SANDBOX_TIMEOUT", "10s"))


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """管理服务启动和关闭时的异步生命周期逻辑。"""
    size = int(os.getenv("SANDBOX_EXECUTOR_MANAGER_POOL_SIZE", 1))

    success_count, total_task_count = await init_containers(size)
    logger.info(f"\n📊 Container pool initialization complete: {success_count}/{total_task_count} available")

    yield

    await teardown_containers()


def init():
    """返回给 FastAPI 使用的生命周期函数，并顺带输出当前全局超时配置。"""
    logger.info(f"Global timeout: {format_timeout_duration(TIMEOUT)}")
    return _lifespan
