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
通用装饰器工具（单例、耗时统计）
================================================================================

【这个文件是干什么的？】
  提供若干可复用装饰器，包括按进程单例化的 `singleton` 和记录函数耗时的 `timing`。

【在项目中的角色】
  - 把“只初始化一次”和“顺手埋点耗时”这类横切逻辑从业务代码里抽出来。
  - 便于后续统一调试性能或控制对象创建次数。

【几个初学者需要知道的概念】
  - 装饰器本质上是“接收函数并返回新函数”的高阶函数。
  - 单例这里是“同一进程内一个类只保留一个实例”，而不是跨进程全局唯一。
  - `time.perf_counter()` 适合做精确耗时统计。

【谁调用它？】
  - 需要做运行时埋点、缓存实例、性能记录的通用模块或服务对象。
================================================================================
"""

import functools
import inspect
import logging
import os
import time


def singleton(cls, *args, **kw):
    """把类包装成“每个进程只创建一次实例”的单例工厂。"""
    instances = {}

    def _singleton():
        key = str(cls) + str(os.getpid())
        if key not in instances:
            instances[key] = cls(*args, **kw)
        return instances[key]

    return _singleton


def timing(func=None, *, name=None, context=None):
    """
    记录函数执行耗时的装饰器。

    可直接写成 `@timing`，也可写成 `@timing(name="xxx", context=ctx)`。
    若提供 `context`，则会把耗时记录到 `"{name}_time"` 这个键中。
    """
    if func is None:
        return functools.partial(timing, name=name, context=context)

    func_name = name or func.__name__
    log = logging.getLogger(__name__)

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                elapsed = time.perf_counter() - start
                log.debug(f"[TIMING] {func_name} took {elapsed:.3f}s")
                if context is not None:
                    context.record(f"{func_name}_time", elapsed)

        return async_wrapper
    else:

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                elapsed = time.perf_counter() - start
                log.debug(f"[TIMING] {func_name} took {elapsed:.3f}s")
                if context is not None:
                    context.record(f"{func_name}_time", elapsed)

        return sync_wrapper
