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
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  流水线处理组件的公共基类与参数基类。
  核心对象：
  定义流水线节点、参数模型或上下游数据结构，并协调组件间的数据传递。
  处理流程：
  通常先读取上游输出，再完成解析、切块、抽取或编排处理，最后写回统一结果。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  该文件位于 rag/flow 流水线层，本次仅补中文学习注释，不调整任何业务逻辑。
================================================================================
"""

import asyncio
import logging
import os
import time
from functools import partial
from typing import Any
from agent.component.base import ComponentBase, ComponentParamBase
from common.connection_utils import timeout


class ProcessParamBase(ComponentParamBase):
    """
    封装 ProcessParamBase 相关的处理逻辑。
    """
    def __init__(self):
        """
        初始化ProcessParamBase并准备运行所需状态。
        """
        super().__init__()
        self.timeout = 100000000
        self.persist_logs = True


class ProcessBase(ComponentBase):
    """
    封装 ProcessBase 相关的处理逻辑。
    """
    def __init__(self, pipeline, id, param: ProcessParamBase):
        """
        初始化ProcessBase并准备运行所需状态。
        """
        super().__init__(pipeline, id, param)
        if hasattr(self._canvas, "callback"):
            self.callback = partial(self._canvas.callback, id)
        else:
            self.callback = partial(lambda *args, **kwargs: None, id)

    async def invoke(self, **kwargs) -> dict[str, Any]:
        """
        触发当前组件运行并写入输出。
        """
        self.set_output("_created_time", time.perf_counter())
        for k, v in kwargs.items():
            self.set_output(k, v)
        try:
            await asyncio.wait_for(self._invoke(**kwargs), timeout=self._param.timeout)
            self.callback(1, "Done")
        except Exception as e:
            if self.get_exception_default_value():
                self.set_exception_default_value()
            else:
                self.set_output("_ERROR", str(e))
            logging.exception(e)
            self.callback(-1, str(e))
        self.set_output("_elapsed_time", time.perf_counter() - self.output("_created_time"))
        return self.output()

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    async def _invoke(self, **kwargs):
        """
        执行当前组件的内部处理流程。
        """
        raise NotImplementedError()
