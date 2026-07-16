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
  说明重构版任务执行器中与 `chunk_service` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`ChunkService`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import asyncio
import copy
import logging
from datetime import datetime
from functools import partial
from timeit import default_timer as timer
from typing import Any, Dict, List

import xxhash
from common import settings
from common.connection_utils import timeout
from common.constants import PAGERANK_FLD, TAG_FLD
from common.misc_utils import thread_pool_exec
from common.float_utils import normalize_overlapped_percent
from rag.nlp import search
from rag.svr.task_executor_refactor.task_context import TaskContext
from rag.utils.base64_image import image2id

from api.db.services.task_service import TaskService
from rag.svr.task_executor_refactor.constants import GRAPH_RAPTOR_FAKE_DOC_ID

# 为兼容旧调用路径而重新导出。
from rag.svr.task_executor_refactor.chunk_builder import (
    get_parser,
    run_chunking,
    extract_outline,
)
from rag.svr.task_executor_refactor.chunk_post_processor import (
    extract_keywords,
    generate_questions,
    generate_metadata,
    apply_built_in_metadata,
    apply_tags,
)


class ChunkService:
    """
    概述：
        封装类 `ChunkService` 的相关职责。
    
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

    @timeout(60 * 80, 1)
    async def build_chunks(
        self,
        storage_binary: bytes,
    ) -> List[Dict[str, Any]]:
        """
        概述：
            构建`ChunkService.build_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `storage_binary`：参数 `storage_binary`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        # 校验文件大小。
        if ctx.size > settings.DOC_MAXIMUM_SIZE:
            self._progress(prog=-1, msg="File size exceeds( <= %dMb )" % (int(settings.DOC_MAXIMUM_SIZE / 1024 / 1024)))
            self._task_context.recording_context.record("file_size_exceeded", True)
            return []
        ctx.recording_context.record("file_size_exceeded", False)
        ctx.recording_context.record("parser_id", ctx.parser_id)

        # 获取对应解析器。
        chunker = get_parser(ctx.parser_id)

        # 记录配置，供结果对比使用。
        chunk_config = {
            "parser_id": ctx.parser_id,
            "chunk_token_num": ctx.parser_config.get("chunk_token_num", 128),
            "overlapped_percent": normalize_overlapped_percent(ctx.parser_config.get("overlapped_percent", 0)),
            "delimiter": ctx.parser_config.get("delimiter", "\n!?。；！？"),
            "from_page": ctx.from_page,
            "to_page": ctx.to_page,
            "language": ctx.language,
            "layout_recognizer": ctx.parser_config.get("layout_recognizer"),
        }
        ctx.recording_context.record("chunk_config", chunk_config)

        # 执行切块流程（委托给下层实现）。
        cks = await run_chunking(chunker, storage_binary, ctx)

        # 记录原始分块。
        self._task_context.recording_context.record("raw_chunks", cks)

        # 提取大纲（委托给下层实现）。
        await extract_outline(cks, ctx)

        # 准备文档分块并上传到 MinIO。
        docs = await self._prepare_docs_and_upload(cks)

        # 说明：记录文档 after prep。
        self._task_context.recording_context.record("docs_after_prep", docs)

        # 执行后处理（委托给 chunk_post_processor）。
        if ctx.parser_config.get("auto_keywords", 0):
            await extract_keywords(docs, ctx)
        keywords = [d for d in docs if d.get("important_kwd")]
        self._task_context.recording_context.record("keywords_extracted", keywords)

        if ctx.parser_config.get("auto_questions", 0):
            await generate_questions(docs, ctx)
        questions = [d for d in docs if d.get("question_kwd")]
        self._task_context.recording_context.record("questions_generated", questions)

        if ctx.parser_config.get("enable_metadata", False) and (ctx.parser_config.get("metadata") or ctx.parser_config.get("built_in_metadata")):
            await generate_metadata(docs, ctx)
            apply_built_in_metadata(ctx)
        metadata_list = [d for d in docs if d.get("metadata_obj")]
        self._task_context.recording_context.record("metadata_list_generated", metadata_list)

        if ctx.kb_parser_config.get("tag_kb_ids", []):
            await apply_tags(docs, ctx)
        tags_applied = [d for d in docs if d.get(TAG_FLD)]
        self._task_context.recording_context.record("tags_applied", tags_applied)

        # 记录最终分块。
        self._task_context.recording_context.record("final_chunks", docs)
        final_chunk_ids = [c.get("id") for c in docs if isinstance(c, dict) and "id" in c]
        self._task_context.recording_context.record("final_chunk_ids_count", len(final_chunk_ids))

        return docs

    async def _prepare_docs_and_upload(self, cks: List[Dict]) -> List[Dict]:
        """
        概述：
            异步执行`ChunkService._prepare_docs_and_upload`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `cks`：参数 `cks`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        docs = []
        doc = {"doc_id": ctx.doc_id, "kb_id": str(ctx.kb_id)}
        if ctx.pagerank:
            doc[PAGERANK_FLD] = int(ctx.pagerank)

        st = timer()

        @timeout(60)
        async def upload_to_minio(document, chunk):
            """
            概述：
                异步执行`ChunkService.upload_to_minio`相关逻辑。
            
            参数：
            - `document`：参数 `document`，含义以当前调用链约定为准。
            - `chunk`：单个分块对象。
            
            返回：
                返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
            
            异常：
                透传底层实现抛出的异常，供调用方按原有控制流处理。
            """

            try:
                d = copy.deepcopy(document)
                d.update(chunk)
                d["id"] = xxhash.xxh64((chunk["content_with_weight"] + str(d["doc_id"])).encode("utf-8", "surrogatepass")).hexdigest()
                d["create_time"] = str(datetime.now()).replace("T", " ")[:19]
                d["create_timestamp_flt"] = datetime.now().timestamp()

                if d.get("img_id"):
                    docs.append(d)
                    return

                if not d.get("image"):
                    _ = d.pop("image", None)
                    d["img_id"] = ""
                    docs.append(d)
                    return

                await image2id(d, partial(settings.STORAGE_IMPL.put, tenant_id=ctx.tenant_id), d["id"], ctx.kb_id)
                docs.append(d)
            except Exception:
                logging.exception("Saving image of chunk {}/{}/{} got exception".format(ctx.location, ctx.name, d["id"]))
                raise

        tasks = []
        for ck in cks:
            tasks.append(asyncio.create_task(upload_to_minio(doc, ck)))
        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as e:
            logging.error(f"MINIO PUT({ctx.name}) got exception: {e}")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        el = timer() - st
        logging.info("MINIO PUT({}) cost {:.3f} s".format(ctx.name, el))
        return docs

    def _progress(self, prog=None, msg=None):
        """
        概述：
            执行`ChunkService._progress`相关逻辑。
        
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

    # =========================================================================
    # 插入服务相关方法（由 insert_service.py 合并而来）。
    # =========================================================================

    async def insert_chunks(
        self,
        task_id: str,
        task_tenant_id: str,
        task_dataset_id: str,
        chunks: List[Dict[str, Any]],
        doc_bulk_size: int = None,
    ) -> bool:
        """
        概述：
            插入`ChunkService.insert_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `task_tenant_id`：`task_tenant_id` 对应的标识符。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        - `chunks`：分块列表。
        - `doc_bulk_size`：参数 `doc_bulk_size`，含义以当前调用链约定为准。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        doc_bulk_size = doc_bulk_size or settings.DOC_BULK_SIZE

        # 创建母分块（摘要分块）。
        mothers = self._create_mother_chunks(chunks)

        # 插入母分块。
        if not await self._insert_mother_chunks(task_id, task_tenant_id, task_dataset_id, mothers, doc_bulk_size):
            return False

        # 插入主分块。
        return await self._insert_main_chunks(task_id, task_tenant_id, task_dataset_id, chunks, doc_bulk_size)

    @classmethod
    def _create_mother_chunks(cls, chunks: List[Dict]) -> List[Dict]:
        """
        概述：
            执行`ChunkService._create_mother_chunks`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `chunks`：分块列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        mothers = []
        mother_ids = set()

        for ck in chunks:
            mom = ck.get("mom") or ck.get("mom_with_weight") or ""
            if not mom:
                continue

            mom_id = xxhash.xxh64(mom.encode("utf-8")).hexdigest()
            ck["mom_id"] = mom_id

            if mom_id in mother_ids:
                continue

            mother_ids.add(mom_id)
            mom_ck = copy.deepcopy(ck)
            mom_ck["id"] = mom_id
            mom_ck["content_with_weight"] = mom
            mom_ck["available_int"] = 0

            # 仅保留必要字段。
            allowed_fields = ["id", "content_with_weight", "doc_id", "docnm_kwd", "kb_id", "available_int", "position_int", "create_timestamp_flt", "page_num_int", "top_int"]
            for fld in list(mom_ck.keys()):
                if fld not in allowed_fields:
                    del mom_ck[fld]

            mothers.append(mom_ck)

        return mothers

    async def _insert_mother_chunks(
        self,
        task_id: str,
        task_tenant_id: str,
        task_dataset_id: str,
        mothers: List[Dict],
        doc_bulk_size: int,
    ) -> bool:
        """
        概述：
            异步执行`ChunkService._insert_mother_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `task_tenant_id`：`task_tenant_id` 对应的标识符。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        - `mothers`：参数 `mothers`，含义以当前调用链约定为准。
        - `doc_bulk_size`：参数 `doc_bulk_size`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        for b in range(0, len(mothers), doc_bulk_size):
            await self._intercept_doc_store_insert(mothers[b : b + doc_bulk_size], search.index_name(task_tenant_id), task_dataset_id)

            if self._task_context.has_canceled_func(task_id):
                self._task_context.progress_cb(-1, msg="Task has been canceled.")
                return False

        return True

    async def _intercept_doc_store_delete(self, condition: dict, index_name: str, task_dataset_id: str) -> Any:
        """
        概述：
            异步执行`ChunkService._intercept_doc_store_delete`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `condition`：查询或筛选条件。
        - `index_name`：索引名称。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if self._task_context.write_interceptor:
            return self._task_context.write_interceptor.intercept("docStoreConn.delete")
        else:
            return await thread_pool_exec(settings.docStoreConn.delete, condition, index_name, task_dataset_id)

    async def _intercept_doc_store_insert(self, chunks: list, index_name: str, task_dataset_id: str) -> Any:
        """
        概述：
            异步执行`ChunkService._intercept_doc_store_insert`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunks`：分块列表。
        - `index_name`：索引名称。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if self._task_context.write_interceptor:
            if self._task_context.doc_id == GRAPH_RAPTOR_FAKE_DOC_ID:  # RAPTOR 结果存在非确定性。
                return self._task_context.write_interceptor.intercept("docStoreConn.insert", [])
            return self._task_context.write_interceptor.intercept("docStoreConn.insert")
        else:
            return await thread_pool_exec(settings.docStoreConn.insert, chunks, index_name, task_dataset_id)

    async def _insert_main_chunks(
        self,
        task_id: str,
        task_tenant_id: str,
        task_dataset_id: str,
        chunks: List[Dict],
        doc_bulk_size: int,
    ) -> bool:
        """
        概述：
            异步执行`ChunkService._insert_main_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `task_tenant_id`：`task_tenant_id` 对应的标识符。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        - `chunks`：分块列表。
        - `doc_bulk_size`：参数 `doc_bulk_size`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        for b in range(0, len(chunks), doc_bulk_size):
            doc_store_result = await self._intercept_doc_store_insert(chunks[b : b + doc_bulk_size], search.index_name(task_tenant_id), task_dataset_id)

            if self._task_context.has_canceled_func(task_id):
                # 回滚部分写入的 RAPTOR 摘要分块。
                await self._rollback_raptor_chunks(task_id, task_tenant_id, task_dataset_id, chunks, b, doc_bulk_size)
                self._task_context.progress_cb(-1, msg="Task has been canceled.")
                return False

            if b % 128 == 0:
                self._task_context.progress_cb(prog=0.8 + 0.1 * (b + 1) / len(chunks), msg="")

            if doc_store_result:
                error_message = f"Insert chunk error: {doc_store_result}, please check log file and Elasticsearch/Infinity status!"
                self._task_context.progress_cb(-1, msg=error_message)
                raise Exception(error_message)

            # 回写任务中的 chunk ID。
            chunk_ids = [chunk["id"] for chunk in chunks[: b + doc_bulk_size]]
            if not await self._update_task_chunk_ids(task_id, chunk_ids):
                # 失败时执行回滚。
                await self._rollback_insertion(task_tenant_id, task_dataset_id, chunk_ids)
                self._task_context.progress_cb(-1, msg=f"Chunk updates failed since task {task_id} is unknown.")
                return False

        return True

    async def _rollback_raptor_chunks(
        self,
        task_id: str,
        task_tenant_id: str,
        task_dataset_id: str,
        chunks: List[Dict],
        up_to_batch: int,
        doc_bulk_size: int,
    ):
        """
        概述：
            异步执行`ChunkService._rollback_raptor_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `task_tenant_id`：`task_tenant_id` 对应的标识符。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        - `chunks`：分块列表。
        - `up_to_batch`：参数 `up_to_batch`，含义以当前调用链约定为准。
        - `doc_bulk_size`：参数 `doc_bulk_size`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        raptor_ids = [c["id"] for c in chunks[: up_to_batch + doc_bulk_size] if c.get("raptor_kwd") == "raptor"]

        if raptor_ids:
            try:
                await self._intercept_doc_store_delete({"id": raptor_ids}, search.index_name(task_tenant_id), task_dataset_id)
                logging.info(
                    "insert_chunks: rolled back %d partial RAPTOR chunks after cancellation (task=%s)",
                    len(raptor_ids),
                    task_id,
                )
            except Exception:
                logging.exception(
                    "insert_chunks: failed to roll back partial RAPTOR chunks after cancellation (task=%s)",
                    task_id,
                )

    async def _update_task_chunk_ids(self, task_id: str, chunk_ids: List[str]) -> bool:
        """
        概述：
            异步执行`ChunkService._update_task_chunk_ids`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `chunk_ids`：`chunk_ids` 对应的标识符列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        from peewee import DoesNotExist

        try:
            if self._task_context.write_interceptor:
                if self._task_context.doc_id == GRAPH_RAPTOR_FAKE_DOC_ID:
                    self._task_context.write_interceptor.intercept("TaskService.update_chunk_ids", True)
                else:
                    self._task_context.write_interceptor.intercept("TaskService.update_chunk_ids")
            else:
                TaskService.update_chunk_ids(task_id, " ".join(chunk_ids))
            return True
        except DoesNotExist:
            logging.warning(f"do_handle_task update_chunk_ids failed since task {task_id} is unknown.")
            return False

    async def _rollback_insertion(
        self,
        task_tenant_id: str,
        task_dataset_id: str,
        chunk_ids: List[str],
    ):
        """
        概述：
            异步执行`ChunkService._rollback_insertion`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_tenant_id`：`task_tenant_id` 对应的标识符。
        - `task_dataset_id`：`task_dataset_id` 对应的标识符。
        - `chunk_ids`：`chunk_ids` 对应的标识符列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        await self._intercept_doc_store_delete({"id": chunk_ids}, search.index_name(task_tenant_id), task_dataset_id)

        # 删除关联图片。
        tasks = []
        for chunk_id in chunk_ids:
            tasks.append(asyncio.create_task(self._delete_image(task_dataset_id, chunk_id)))

        try:
            await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as e:
            logging.error(f"delete_image failed: {e}")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _delete_image(self, kb_id: str, chunk_id: str):
        """
        概述：
            异步执行`ChunkService._delete_image`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `kb_id`：知识库 ID。
        - `chunk_id`：`chunk_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        try:
            async with self._task_context.minio_limiter:
                settings.STORAGE_IMPL.delete(kb_id, chunk_id)
        except Exception:
            logging.exception(f"Deleting image of chunk {chunk_id} got exception")
            raise
