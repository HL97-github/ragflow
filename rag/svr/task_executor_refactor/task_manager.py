#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明重构版任务执行器中与 `task_manager` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`TaskManager`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
from typing import Any, Optional

from rag.svr.task_executor_refactor.comparator import ContextComparator
from rag.svr.task_executor_refactor.task_context import TaskCallbacks, TaskDict, TaskLimiters
from rag.svr.task_executor_refactor.dataflow_service import BillingHook
from rag.svr.task_executor_refactor.recording_context import (
    BaseRecordingContext,
    RecordingContext,
    _NULL_RECORDING_CONTEXT,
    set_recording_context,
    recording_context_manager,
)
from rag.svr.task_executor_refactor.task_context import TaskContext
from rag.svr.task_executor_refactor.task_handler import TaskHandler
from rag.svr.task_executor_refactor.write_operation_interceptor import (
    WriteOperationInterceptor,
)


class TaskManager:
    """
    概述：
        封装类 `TaskManager` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    @classmethod
    async def run_refactored_task(
        cls,
        task: dict,
        chat_limiter: Any,
        minio_limiter: Any,
        chunk_limiter: Any,
        embed_limiter: Any,
        kg_limiter: Any,
        set_progress: Any,
        has_canceled: Any,
        billing_hook: Optional[BillingHook] = None,
    ) -> None:
        """
        概述：
            执行`TaskManager.run_refactored_task`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `task`：任务字典或任务上下文。
        - `chat_limiter`：参数 `chat_limiter`，含义以当前调用链约定为准。
        - `minio_limiter`：参数 `minio_limiter`，含义以当前调用链约定为准。
        - `chunk_limiter`：参数 `chunk_limiter`，含义以当前调用链约定为准。
        - `embed_limiter`：参数 `embed_limiter`，含义以当前调用链约定为准。
        - `kg_limiter`：参数 `kg_limiter`，含义以当前调用链约定为准。
        - `set_progress`：参数 `set_progress`，含义以当前调用链约定为准。
        - `has_canceled`：布尔开关 `has_canceled`。
        - `billing_hook`：参数 `billing_hook`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        with recording_context_manager(_NULL_RECORDING_CONTEXT):
            # 生产环境使用 `NullRecordingContext`，避免额外内存分配。
            set_recording_context(_NULL_RECORDING_CONTEXT)

            # 用全部执行资源构造 `TaskContext`。
            task_context = TaskContext(
                task=task,
                limiters=TaskLimiters(
                    chat=chat_limiter,
                    minio=minio_limiter,
                    chunk=chunk_limiter,
                    embed=embed_limiter,
                    kg=kg_limiter,
                ),
                callbacks=TaskCallbacks(
                    progress=set_progress,
                    has_canceled=has_canceled,
                ),
                recording_context=_NULL_RECORDING_CONTEXT,
            )

            # 交由 `TaskHandler` 执行。
            handler = TaskHandler(ctx=task_context, billing_hook=billing_hook)
            await handler.handle_task()

    @classmethod
    async def dry_run_task(
        cls,
        task: TaskDict,
        recording_ctx1: BaseRecordingContext,
        chat_limiter: Any,
        minio_limiter: Any,
        chunk_limiter: Any,
        embed_limiter: Any,
        kg_limiter: Any,
        set_progress: Any,
        has_canceled: Any,
    ) -> None:
        """
        概述：
            异步执行`TaskManager.dry_run_task`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `task`：任务字典或任务上下文。
        - `recording_ctx1`：参数 `recording_ctx1`，含义以当前调用链约定为准。
        - `chat_limiter`：参数 `chat_limiter`，含义以当前调用链约定为准。
        - `minio_limiter`：参数 `minio_limiter`，含义以当前调用链约定为准。
        - `chunk_limiter`：参数 `chunk_limiter`，含义以当前调用链约定为准。
        - `embed_limiter`：参数 `embed_limiter`，含义以当前调用链约定为准。
        - `kg_limiter`：参数 `kg_limiter`，含义以当前调用链约定为准。
        - `set_progress`：参数 `set_progress`，含义以当前调用链约定为准。
        - `has_canceled`：布尔开关 `has_canceled`。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        interceptor = WriteOperationInterceptor(recording_ctx1.get_all_func_return_values())
        recording_ctx2 = RecordingContext()

        with recording_context_manager(recording_ctx2):
            set_recording_context(recording_ctx2)

            # 用全部执行资源构造 `TaskContext`。
            task_context = TaskContext(
                task=task,
                limiters=TaskLimiters(
                    chat=chat_limiter,
                    minio=minio_limiter,
                    chunk=chunk_limiter,
                    embed=embed_limiter,
                    kg=kg_limiter,
                ),
                callbacks=TaskCallbacks(
                    progress=set_progress,
                    has_canceled=has_canceled,
                ),
                write_interceptor=interceptor,
                recording_context=recording_ctx2,
            )

            # 交由 `TaskHandler` 执行。
            handler = TaskHandler(ctx=task_context)
            await handler.handle_task()

            # 比较执行结果。
            comp: ContextComparator = ContextComparator()
            comp_result = comp.compare(task_context.id, recording_ctx1, recording_ctx2)
            logging.info(f"-------{task_context.name}, compare result:{comp_result.to_markdown()}")
            if interceptor.remaining_values_count() > 0 or comp_result.mismatched_keys > 0:
                logging.info(
                    f"------task:{task_context.id} {task_context.name} differs, "
                    f"interceptor.remaining_values_count():{interceptor.remaining_values_count()}, "
                    f"mismatched_keys:{comp_result.mismatched_keys}"
                )
                if interceptor.remaining_values_count() > 0:
                    logging.info(f"------task:{task_context.id}, remaining values:{interceptor.remaining_values()}")
                if comp_result.mismatched_keys > 0:
                    logging.info(f"-------compare result:{comp_result.details}")
            else:
                logging.info(f"------task:{task_context.id} {task_context.name} same result for prod and dry run ")
