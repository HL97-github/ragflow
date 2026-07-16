#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
Asyncio 循环级并发工具（你可以把它理解成“按事件循环隔离的信号量”）
================================================================================

【这个文件是干什么的？】
  提供一个适配 asyncio 的轻量并发控制工具 `LoopLocalSemaphore`。
  它不会只维护一个全局 `Semaphore`，而是为每个正在运行的事件循环分别维护一个。

【在项目中的角色】
  - 当同一个模块可能在多个事件循环里运行时，用它来做并发限流更安全。
  - 避免把绑定到 A 循环的 asyncio 同步原语，误用到 B 循环里。

【几个初学者需要知道的概念】
  - 事件循环（event loop）是 asyncio 调度协程的核心对象。
  - `asyncio.Semaphore` 会和当前等待它的事件循环关联，不能随意跨循环复用。
  - `WeakKeyDictionary` 可在循环对象失效后自动释放缓存，避免内存泄漏。

【谁调用它？】
  - 需要在异步路径里限制并发数量、又可能跨多个事件循环运行的工具模块。
================================================================================
"""

import asyncio
import weakref


class LoopLocalSemaphore:
    """
    为每个运行中的事件循环维护独立的 `Semaphore`。

    因为 asyncio 的同步原语会绑定到等待它的事件循环，所以模块级限流器
    不能简单地全局只放一个 `Semaphore`；这里按循环拆开缓存。
    """

    def __init__(self, value: int):
        self._value = int(value)
        self._semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()

    def _get(self) -> asyncio.Semaphore:
        """返回当前事件循环对应的信号量，并清理已关闭循环的缓存。"""
        loop = asyncio.get_running_loop()
        for cached_loop in list(self._semaphores):
            if cached_loop.is_closed():
                self._semaphores.pop(cached_loop, None)
        sem = self._semaphores.get(loop)
        if sem is None:
            # 每个事件循环单独创建一个信号量，避免跨循环复用。
            sem = asyncio.Semaphore(self._value)
            self._semaphores[loop] = sem
        return sem

    async def acquire(self) -> bool:
        """获取当前循环下的一个信号量许可。"""
        return await self._get().acquire()

    def release(self) -> None:
        """释放当前循环下的一个信号量许可。"""
        self._get().release()

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.release()
        return False
