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
  说明重构版任务执行器中与 `post_processor` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`PostProcessor`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
from typing import Dict, List, Optional

from api.db.services.document_service import DocumentService
from api.db.services.doc_metadata_service import DocMetadataService
from common.metadata_utils import update_metadata_to
from rag.svr.task_executor_refactor.task_context import TaskContext
from rag.utils.table_es_metadata import (
    aggregate_table_doc_metadata,
    merge_table_parser_config_from_kb,
    table_parser_strip_doc_metadata_keys,
)


class PostProcessor:
    """
    概述：
        封装类 `PostProcessor` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(
        self,
        ctx: TaskContext,
    ):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `ctx`：执行上下文对象。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self._task_context = ctx

    async def process_table_parser_metadata(
        self,
        task_doc_id: str,
        chunks: List[Dict],
    ) -> None:
        """
        概述：
            异步执行`PostProcessor.process_table_parser_metadata`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_doc_id`：`task_doc_id` 对应的标识符。
        - `chunks`：分块列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        if ctx.parser_id.lower() != "table":
            return

        eff_pc = merge_table_parser_config_from_kb(ctx.raw_task)
        logging.debug(f"[TABLE_META_DEBUG] table post-index: table_column_mode={eff_pc.get('table_column_mode')!r}")

        try:
            agg = aggregate_table_doc_metadata(chunks, ctx.raw_task)
            logging.debug(f"[TABLE_META_DEBUG] aggregated metadata: {agg}")

            strip_keys = table_parser_strip_doc_metadata_keys(eff_pc)
            existing = DocMetadataService.get_document_metadata(task_doc_id)
            existing = existing if isinstance(existing, dict) else {}

            preserved = {k: v for k, v in existing.items() if k not in strip_keys}
            merged = update_metadata_to(dict(preserved), agg)

            logging.debug(
                f"[TABLE_META_DEBUG] calling update_document_metadata for doc_id={task_doc_id}, "
                f"meta_fields keys={list(merged.keys())}, "
                f"table_strip_key_count={len(strip_keys)}, agg_keys={list(agg.keys())}"
            )

            try:
                if self._task_context.write_interceptor:
                    self._task_context.write_interceptor.intercept("DocMetadataService.update_document_metadata")
                else:
                    DocMetadataService.update_document_metadata(task_doc_id, merged)
                logging.debug("[TABLE_META_DEBUG] update_document_metadata succeeded")
            except Exception as ue:
                logging.error(
                    "update_document_metadata failed (table parser, doc_id=%s): %s",
                    task_doc_id,
                    ue,
                    exc_info=True,
                )
        except Exception as e:
            logging.exception(
                "Table parser document metadata aggregation failed (doc_id=%s): %s",
                task_doc_id,
                e,
            )

    async def insert_toc_chunk(
        self,
        toc_chunk: Optional[Dict],
        chunk_service,
    ) -> bool:
        """
        概述：
            插入`PostProcessor.insert_toc_chunk`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `toc_chunk`：参数 `toc_chunk`，含义以当前调用链约定为准。
        - `chunk_service`：参数 `chunk_service`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        if toc_chunk is None:
            return False

        if self._task_context.has_canceled_func(ctx.id):
            self._task_context.progress_cb(-1, msg="Task has been canceled.")
            return False

        insert_result = await chunk_service.insert_chunks(ctx.id, ctx.tenant_id, ctx.kb_id, [toc_chunk])

        if not insert_result:
            self._task_context.recording_context.record("toc_inserted", False)
            return False

        self._task_context.recording_context.record("toc_inserted", True)

        if self._task_context.write_interceptor:
            self._task_context.write_interceptor.intercept("DocumentService.increment_chunk_num")
        else:
            DocumentService.increment_chunk_num(ctx.doc_id, ctx.kb_id, 0, 1, 0)

        return True

    def _progress(self, prog=None, msg=None):
        """
        概述：
            执行`PostProcessor._progress`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `prog`：参数 `prog`，含义以当前调用链约定为准。
        - `msg`：参数 `msg`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if prog is not None or msg is not None:
            self._task_context.progress_cb(prog=prog, msg=msg)
