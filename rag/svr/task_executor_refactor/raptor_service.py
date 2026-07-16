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
  说明重构版任务执行器中与 `raptor_service` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`_sum_tree_text_tokens`、`RaptorService`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import copy
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import xxhash

from api.db.services.document_service import DocumentService
from api.db.services.task_service import GRAPH_RAPTOR_FAKE_DOC_ID
from common import settings
from common.connection_utils import timeout
from common.constants import PAGERANK_FLD
from common.misc_utils import thread_pool_exec
from common.token_utils import num_tokens_from_string
from rag.nlp import rag_tokenizer, search
from rag.utils.raptor_utils import (
    collect_raptor_chunk_ids,
    collect_raptor_methods,
    get_raptor_clustering_method,
    get_raptor_tree_builder,
    get_skip_reason,
    make_raptor_summary_chunk_id,
    should_skip_raptor,
)
from rag.svr.task_executor_refactor.task_context import TaskContext


def _sum_tree_text_tokens(tree) -> int:
    """
    概述：
        执行`_sum_tree_text_tokens`相关逻辑。
    
    参数：
    - `tree`：参数 `tree`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not isinstance(tree, dict):
        return 0
    total = 0
    stack = [tree]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        title = node.get("title")
        if isinstance(title, str) and title:
            total += num_tokens_from_string(title)
        children = node.get("children")
        if isinstance(children, list):
            stack.extend(children)
    return total


class RaptorService:
    """
    概述：
        封装类 `RaptorService` 的相关职责。
    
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

    @timeout(3600)
    async def run_raptor_for_kb(
        self,
        kb_parser_config: Dict,
        chat_mdl,
        embd_mdl,
        vector_size: int,
        doc_ids: List[str],
    ) -> Tuple[List[Dict], int, List[Tuple[str, Optional[str]]]]:
        """
        概述：
            执行`RaptorService.run_raptor_for_kb`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `kb_parser_config`：知识库级解析配置。
        - `chat_mdl`：对话模型实例。
        - `embd_mdl`：嵌入模型实例。
        - `vector_size`：向量维度。
        - `doc_ids`：`doc_ids` 对应的标识符列表。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        raptor_config = kb_parser_config.get("raptor", {})
        tree_builder = get_raptor_tree_builder(raptor_config)
        clustering_method = get_raptor_clustering_method(raptor_config)
        vctr_nm = "q_%d_vec" % vector_size

        res = []
        tk_count = 0
        cleanup_raptor_chunks = []
        max_errors = int(os.environ.get("RAPTOR_MAX_ERRORS", 3))

        # 说明：收集文档 info。
        doc_info_by_id = self._collect_doc_info(doc_ids)

        # 说明：确定scope。
        if raptor_config.get("scope", "file") == "file":
            res, tk_count = await self._run_file_level_raptor(
                raptor_config, tree_builder, clustering_method, chat_mdl, embd_mdl, vctr_nm, doc_ids, doc_info_by_id, max_errors, res, tk_count, cleanup_raptor_chunks
            )
        else:
            res, tk_count = await self._run_dataset_level_raptor(
                raptor_config, tree_builder, clustering_method, chat_mdl, embd_mdl, vctr_nm, doc_ids, doc_info_by_id, max_errors, res, tk_count, cleanup_raptor_chunks
            )

        return res, tk_count, cleanup_raptor_chunks

    @classmethod
    def _collect_doc_info(cls, doc_ids: List[str]) -> Dict[str, Dict]:
        """
        概述：
            执行`RaptorService._collect_doc_info`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `doc_ids`：`doc_ids` 对应的标识符列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        doc_info_by_id = {}
        for doc_id in set(doc_ids):
            ok, source_doc = DocumentService.get_by_id(doc_id)
            if not ok or not source_doc:
                continue
            doc_info_by_id[doc_id] = {
                "name": getattr(source_doc, "name", ""),
                "type": getattr(source_doc, "type", ""),
                "parser_id": getattr(source_doc, "parser_id", ""),
                "parser_config": getattr(source_doc, "parser_config", {}) or {},
            }
        return doc_info_by_id

    async def _run_file_level_raptor(self, raptor_config, tree_builder, clustering_method, chat_mdl, embd_mdl, vctr_nm, doc_ids, doc_info_by_id, max_errors, res, tk_count, cleanup_raptor_chunks):
        """
        概述：
            异步执行`RaptorService._run_file_level_raptor`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        - `tree_builder`：参数 `tree_builder`，含义以当前调用链约定为准。
        - `clustering_method`：参数 `clustering_method`，含义以当前调用链约定为准。
        - `chat_mdl`：对话模型实例。
        - `embd_mdl`：嵌入模型实例。
        - `vctr_nm`：参数 `vctr_nm`，含义以当前调用链约定为准。
        - `doc_ids`：`doc_ids` 对应的标识符列表。
        - `doc_info_by_id`：`doc_info_by_id` 对应的标识符。
        - `max_errors`：参数 `max_errors`，含义以当前调用链约定为准。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `tk_count`：参数 `tk_count`，含义以当前调用链约定为准。
        - `cleanup_raptor_chunks`：参数 `cleanup_raptor_chunks`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        fake_doc_id = GRAPH_RAPTOR_FAKE_DOC_ID
        if self._task_context.write_interceptor:  # dry-run 模式。
            dataset_methods = set()
        else:
            dataset_methods = await self._get_raptor_chunk_methods(fake_doc_id, ctx.tenant_id, ctx.kb_id)
        remove_dataset_summaries = bool(dataset_methods)
        has_file_level_target = False

        if dataset_methods:
            self._task_context.progress_cb(msg="[RAPTOR] will remove dataset-level summaries after file-level summaries are available.")

        for x, doc_id in enumerate(doc_ids):
            if self._should_skip_raptor(doc_id, doc_info_by_id, raptor_config):
                self._task_context.progress_cb(prog=(x + 1.0) / len(doc_ids))
                continue
            if self._task_context.write_interceptor:
                existing_methods = set()
            else:
                existing_methods = await self._get_raptor_chunk_methods(doc_id, ctx.tenant_id, ctx.kb_id)
            if tree_builder in existing_methods:
                has_file_level_target = True
                if existing_methods != {tree_builder}:
                    self._schedule_raptor_cleanup(doc_id, tree_builder, cleanup_raptor_chunks)
                    self._task_context.progress_cb(msg=f"[RAPTOR] doc:{doc_id} will remove old RAPTOR summaries after insert.")
                self._task_context.progress_cb(msg=f"[RAPTOR] doc:{doc_id} already has {tree_builder} RAPTOR chunks, skipping.")
                self._task_context.progress_cb(prog=(x + 1.0) / len(doc_ids))
                continue

            if existing_methods:
                self._task_context.progress_cb(msg=f"[RAPTOR] doc:{doc_id} will migrate RAPTOR summaries to {tree_builder} after insert.")

            chunks = self._load_doc_chunks(doc_id, vctr_nm)
            if not chunks:
                continue

            before_generate = len(res)
            new_chunks, new_tk_count = await self._generate_raptor(chunks, doc_id, raptor_config, chat_mdl, embd_mdl, tree_builder, clustering_method, max_errors, doc_info_by_id)
            res.extend(new_chunks)
            tk_count += new_tk_count

            if len(res) > before_generate:
                has_file_level_target = True
                if existing_methods:
                    self._schedule_raptor_cleanup(doc_id, tree_builder, cleanup_raptor_chunks)
            self._task_context.progress_cb(prog=(x + 1.0) / len(doc_ids))

        if remove_dataset_summaries:
            if has_file_level_target:
                self._schedule_raptor_cleanup(fake_doc_id, None, cleanup_raptor_chunks)
            else:
                self._task_context.progress_cb(msg="[RAPTOR] kept dataset-level summaries because no file-level summaries were built.")

        return res, tk_count

    async def _run_dataset_level_raptor(self, raptor_config, tree_builder, clustering_method, chat_mdl, embd_mdl, vctr_nm, doc_ids, doc_info_by_id, max_errors, res, tk_count, cleanup_raptor_chunks):
        """
        概述：
            异步执行`RaptorService._run_dataset_level_raptor`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        - `tree_builder`：参数 `tree_builder`，含义以当前调用链约定为准。
        - `clustering_method`：参数 `clustering_method`，含义以当前调用链约定为准。
        - `chat_mdl`：对话模型实例。
        - `embd_mdl`：嵌入模型实例。
        - `vctr_nm`：参数 `vctr_nm`，含义以当前调用链约定为准。
        - `doc_ids`：`doc_ids` 对应的标识符列表。
        - `doc_info_by_id`：`doc_info_by_id` 对应的标识符。
        - `max_errors`：参数 `max_errors`，含义以当前调用链约定为准。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `tk_count`：参数 `tk_count`，含义以当前调用链约定为准。
        - `cleanup_raptor_chunks`：参数 `cleanup_raptor_chunks`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        fake_doc_id = GRAPH_RAPTOR_FAKE_DOC_ID
        migrated_file_docs = 0
        file_cleanup_doc_ids = []
        skipped_doc_ids = set()

        for doc_id in set(doc_ids):
            if self._should_skip_raptor(doc_id, doc_info_by_id, raptor_config):
                skipped_doc_ids.add(doc_id)
                continue
            if self._task_context.write_interceptor:
                existing_methods = set()
            else:
                existing_methods = await self._get_raptor_chunk_methods(doc_id, ctx.tenant_id, ctx.kb_id)
            if existing_methods:
                file_cleanup_doc_ids.append(doc_id)
                migrated_file_docs += 1

        if migrated_file_docs:
            self._task_context.progress_cb(msg=f"[RAPTOR] will remove file-level summaries for {migrated_file_docs} docs after dataset-level build succeeds.")

        if self._task_context.write_interceptor:
            existing_methods = set()
        else:
            existing_methods = await self._get_raptor_chunk_methods(fake_doc_id, ctx.tenant_id, ctx.kb_id)
        if tree_builder in existing_methods:
            if existing_methods != {tree_builder}:
                self._schedule_raptor_cleanup(fake_doc_id, tree_builder, cleanup_raptor_chunks)
                self._task_context.progress_cb(msg="[RAPTOR] will remove old dataset-level RAPTOR summaries after insert.")
            for doc_id in file_cleanup_doc_ids:
                self._schedule_raptor_cleanup(doc_id, None, cleanup_raptor_chunks)
            self._task_context.progress_cb(msg=f"[RAPTOR] dataset-level {tree_builder} summaries already exist, skipping.")
            return res, tk_count

        migrate_dataset_summaries = bool(existing_methods)
        if migrate_dataset_summaries:
            self._task_context.progress_cb(msg=f"[RAPTOR] will migrate dataset-level RAPTOR summaries to {tree_builder} after insert.")

        chunks = self._load_all_doc_chunks(doc_ids, vctr_nm, skipped_doc_ids)
        if not chunks:
            if skipped_doc_ids and len(skipped_doc_ids) == len(set(doc_ids)):
                self._task_context.progress_cb(msg="[RAPTOR] all documents were skipped by RAPTOR auto-disable rules.")
                return res, tk_count
            self._task_context.progress_cb(msg="[ERROR] No valid chunks with vectors found. Please ensure documents are parsed with the current embedding model.")
            return res, tk_count

        before_generate = len(res)
        new_chunks, new_tk_count = await self._generate_raptor(chunks, fake_doc_id, raptor_config, chat_mdl, embd_mdl, tree_builder, clustering_method, max_errors, doc_info_by_id)
        res.extend(new_chunks)
        tk_count += new_tk_count

        if len(res) > before_generate:
            for doc_id in file_cleanup_doc_ids:
                self._schedule_raptor_cleanup(doc_id, None, cleanup_raptor_chunks)
            if migrate_dataset_summaries:
                self._schedule_raptor_cleanup(fake_doc_id, tree_builder, cleanup_raptor_chunks)

        return res, tk_count

    def _should_skip_raptor(self, doc_id: str, doc_info_by_id: Dict, raptor_config: Dict) -> bool:
        """
        概述：
            执行`RaptorService._should_skip_raptor`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `doc_id`：文档 ID。
        - `doc_info_by_id`：`doc_info_by_id` 对应的标识符。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        doc_info = doc_info_by_id.get(doc_id, {})
        file_type = doc_info.get("type") or ctx.raw_task.get("type", "")
        parser_id = doc_info.get("parser_id") or ctx.parser_id
        parser_config = doc_info.get("parser_config") or ctx.parser_config

        if should_skip_raptor(file_type, parser_id, parser_config, raptor_config):
            skip_reason = get_skip_reason(file_type, parser_id, parser_config)
            doc_name = doc_info.get("name") or doc_id
            logging.info("Skipping Raptor for document %s: %s", doc_name, skip_reason)
            self._task_context.progress_cb(msg=f"[RAPTOR] doc:{doc_id} skipped: {skip_reason}")
            return True
        return False

    def _load_doc_chunks(self, doc_id: str, vctr_nm: str) -> List[Tuple[str, np.ndarray, str]]:
        """
        概述：
            执行`RaptorService._load_doc_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `doc_id`：文档 ID。
        - `vctr_nm`：参数 `vctr_nm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        chunks: List[Tuple[str, np.ndarray, str]] = []
        skipped_chunks = 0

        # ``id`` is included so the source-分块 provenance survives。
        # 说明：through summarization; the retriever otherwise drops it when。
        # ``字段`` is provided.。
        fields = ["id", "content_with_weight", vctr_nm]
        for d in settings.retriever.chunk_list(doc_id, ctx.tenant_id, [str(ctx.kb_id)], fields=fields, sort_by_position=True):
            if vctr_nm not in d or d[vctr_nm] is None:
                skipped_chunks += 1
                logging.warning(f"RAPTOR: Chunk missing vector field '{vctr_nm}' in doc {doc_id}, skipping")
                continue
            chunks.append((d["content_with_weight"], np.array(d[vctr_nm]), str(d.get("id") or "")))

        if skipped_chunks > 0:
            self._task_context.progress_cb(msg=f"[WARN] Skipped {skipped_chunks} chunks without vector field '{vctr_nm}' for doc {doc_id}.")
        if not chunks:
            logging.warning(f"RAPTOR: No valid chunks with vectors found for doc {doc_id}")
            self._task_context.progress_cb(msg=f"[WARN] No valid chunks with vectors found for doc {doc_id}, skipping")

        return chunks

    def _load_all_doc_chunks(self, doc_ids: List[str], vctr_nm: str, skipped_doc_ids: Set[str]) -> List[Tuple[str, np.ndarray, str]]:
        """
        概述：
            执行`RaptorService._load_all_doc_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `doc_ids`：`doc_ids` 对应的标识符列表。
        - `vctr_nm`：参数 `vctr_nm`，含义以当前调用链约定为准。
        - `skipped_doc_ids`：`skipped_doc_ids` 对应的标识符列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        chunks: List[Tuple[str, np.ndarray, str]] = []
        skipped_chunks = 0

        fields = ["id", "content_with_weight", vctr_nm]
        for doc_id in doc_ids:
            if doc_id in skipped_doc_ids:
                continue
            for d in settings.retriever.chunk_list(doc_id, ctx.tenant_id, [str(ctx.kb_id)], fields=fields, sort_by_position=True):
                if vctr_nm not in d or d[vctr_nm] is None:
                    skipped_chunks += 1
                    logging.warning(f"RAPTOR: Chunk missing vector field '{vctr_nm}' in doc {doc_id}, skipping")
                    continue
                chunks.append((d["content_with_weight"], np.array(d[vctr_nm]), str(d.get("id") or "")))

        if skipped_chunks > 0:
            self._task_context.progress_cb(msg=f"[WARN] Skipped {skipped_chunks} chunks without vector field '{vctr_nm}'.")

        return chunks

    async def _generate_raptor(
        self,
        chunks: List[Tuple[str, np.ndarray, str]],
        doc_id: str,
        raptor_config: Dict,
        chat_mdl,
        embd_mdl,
        tree_builder: str,
        clustering_method: str,
        max_errors: int,
        doc_info_by_id: Dict,
        is_tree: bool = False,
    ) -> Tuple[List[Dict], int]:
        """
        概述：
            异步执行`RaptorService._generate_raptor`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunks`：分块列表。
        - `doc_id`：文档 ID。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        - `chat_mdl`：对话模型实例。
        - `embd_mdl`：嵌入模型实例。
        - `tree_builder`：参数 `tree_builder`，含义以当前调用链约定为准。
        - `clustering_method`：参数 `clustering_method`，含义以当前调用链约定为准。
        - `max_errors`：参数 `max_errors`，含义以当前调用链约定为准。
        - `doc_info_by_id`：`doc_info_by_id` 对应的标识符。
        - `is_tree`：布尔开关 `is_tree`。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        from rag.advanced_rag.knowlege_compile.raptor import RecursiveAbstractiveProcessing4TreeOrganizedRetrieval as Raptor

        raptor_ext_config = raptor_config.get("ext") or {}
        assert chunks, "_generate_raptor must not be called with empty chunks"
        vctr_nm = "q_%d_vec" % len(chunks[0][1])

        raptor = Raptor(
            raptor_config.get("max_cluster", 64),
            chat_mdl,
            embd_mdl,
            raptor_config["prompt"],
            raptor_config["max_token"],
            raptor_config["threshold"],
            max_errors=max_errors,
            tree_builder=tree_builder,
            clustering_method=clustering_method,
            psi_exact_max_leaves=raptor_ext_config.get("psi_exact_max_leaves", 4096),
            psi_bucket_size=raptor_ext_config.get("psi_bucket_size", 1024),
        )

        # 说明：以种子方式初始化each leaf with its 自身 id as the start of its。
        # ``source_分块_ids`` provenance trail. The id may be 空。
        # for malformed retriever rows; ``Raptor.__call__`` 过滤器。
        # 说明：those out of the union on the inbound normalize step.。
        raptor_input = [(content, vctr, [chunk_id] if chunk_id else []) for content, vctr, chunk_id in chunks]

        effective_doc_name = ctx.name if doc_id == GRAPH_RAPTOR_FAKE_DOC_ID else doc_info_by_id.get(doc_id, {}).get("name") or ctx.name

        # 说明：默认 path: ask RAPTOR for a 单个 hierarchical tree 字典。
        # 说明：and persist it as ONE non-searchable ES row. PSI's。
        # 说明：hyperedge-driven summarization can't form a strict。
        # 说明：这里补充实现背景、兼容性约束或调用约定。
        # 说明：NotImplementedError there — catch and fall through to the。
        # 说明：legacy per-摘要 materialization below for that case.。
        original_length = len(chunks)
        try:
            processed_chunks, layers = await raptor(
                raptor_input,
                raptor_config["random_seed"],
                self._task_context.progress_cb,
                ctx.id,
                is_tree=is_tree,
            )
        except NotImplementedError:
            return await self._generate_raptor_legacy_rows(
                raptor,
                raptor_input,
                raptor_config,
                doc_id,
                effective_doc_name,
                tree_builder,
                vctr_nm,
            )

        if processed_chunks is None:
            return [], 0
        doc = {
            "doc_id": doc_id,
            "kb_id": [str(ctx.kb_id)],
            "docnm_kwd": effective_doc_name,
            "title_tks": rag_tokenizer.tokenize(effective_doc_name),
            "raptor_kwd": "raptor",
            "extra": {"raptor_method": tree_builder},
            "create_time": str(datetime.now()).replace("T", " ")[:19],
            "create_timestamp_flt": datetime.now().timestamp(),
        }
        if ctx.pagerank:
            doc[PAGERANK_FLD] = int(ctx.pagerank)

        if not is_tree:
            # 说明：构建索引→layer mapping。
            chunk_layer = {}
            for layer_idx, (layer_start, layer_end) in enumerate(layers):
                if layer_idx == 0:
                    continue
                for ci in range(layer_start, layer_end):
                    chunk_layer[ci] = layer_idx

            res = []
            tk_count = 0
            for idx, (content, vctr, _, _) in enumerate(processed_chunks[original_length:], start=original_length):
                d = copy.deepcopy(doc)
                d["id"] = make_raptor_summary_chunk_id(content, doc_id)
                d["create_time"] = str(datetime.now()).replace("T", " ")[:19]
                d["create_timestamp_flt"] = datetime.now().timestamp()
                d[vctr_nm] = vctr.tolist()
                d["content_with_weight"] = content
                d["content_ltks"] = rag_tokenizer.tokenize(content)
                d["content_sm_ltks"] = rag_tokenizer.fine_grained_tokenize(d["content_ltks"])
                d["raptor_layer_int"] = chunk_layer.get(idx, 1)
                res.append(d)
                tk_count += num_tokens_from_string(content)
            return res, tk_count

        row_id = xxhash.xxh64(
            f"raptor_tree:{doc_id}:{tree_builder}".encode("utf-8", "surrogatepass"),
        ).hexdigest()
        row = {
            **doc,
            "id": row_id,
            "raptor_kwd": "raptor_tree",
            "content_with_weight": json.dumps(processed_chunks, ensure_ascii=False),
            "available_int": 0,
        }
        return [row], _sum_tree_text_tokens(processed_chunks)

    async def build_doc_tree(
        self,
        chunks: List[Tuple[str, np.ndarray, str]],
        raptor_config: Dict,
        chat_mdl,
        embd_mdl,
        tree_builder: str,
        clustering_method: str,
        max_errors: int,
    ) -> Optional[Dict]:
        """
        概述：
            构建`RaptorService.build_doc_tree`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunks`：分块列表。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        - `chat_mdl`：对话模型实例。
        - `embd_mdl`：嵌入模型实例。
        - `tree_builder`：参数 `tree_builder`，含义以当前调用链约定为准。
        - `clustering_method`：参数 `clustering_method`，含义以当前调用链约定为准。
        - `max_errors`：参数 `max_errors`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if not chunks:
            return None
        from rag.advanced_rag.knowlege_compile.raptor import RecursiveAbstractiveProcessing4TreeOrganizedRetrieval as Raptor

        raptor_ext_config = raptor_config.get("ext") or {}
        raptor = Raptor(
            raptor_config.get("max_cluster", 64),
            chat_mdl,
            embd_mdl,
            raptor_config["prompt"],
            raptor_config["max_token"],
            raptor_config["threshold"],
            max_errors=max_errors,
            tree_builder=tree_builder,
            clustering_method=clustering_method,
            psi_exact_max_leaves=raptor_ext_config.get("psi_exact_max_leaves", 4096),
            psi_bucket_size=raptor_ext_config.get("psi_bucket_size", 1024),
        )

        raptor_input = [(content, vctr, [chunk_id] if chunk_id else []) for content, vctr, chunk_id in chunks]
        try:
            tree, _ = await raptor(
                raptor_input,
                raptor_config["random_seed"],
                self._task_context.progress_cb,
                self._task_context.id,
                is_tree=True,
            )
        except NotImplementedError:
            # 说明：PSI builder — not supported in tree mode; surface as None。
            # 说明：so the compilation-template path can 跳过 the 文档 cleanly.。
            logging.warning(
                "build_doc_tree: PSI builder doesn't support is_tree; skipping",
            )
            return None
        return tree if isinstance(tree, dict) else None

    async def _generate_raptor_legacy_rows(
        self,
        raptor,
        raptor_input,
        raptor_config,
        doc_id,
        effective_doc_name,
        tree_builder,
        vctr_nm,
    ) -> Tuple[List[Dict], int]:
        """
        概述：
            异步执行`RaptorService._generate_raptor_legacy_rows`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `raptor`：参数 `raptor`，含义以当前调用链约定为准。
        - `raptor_input`：参数 `raptor_input`，含义以当前调用链约定为准。
        - `raptor_config`：`raptor_config` 对应的配置对象。
        - `doc_id`：文档 ID。
        - `effective_doc_name`：参数 `effective_doc_name`，含义以当前调用链约定为准。
        - `tree_builder`：参数 `tree_builder`，含义以当前调用链约定为准。
        - `vctr_nm`：参数 `vctr_nm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ctx = self._task_context
        original_length = len(raptor_input)
        processed_chunks, layers = await raptor(
            raptor_input,
            raptor_config["random_seed"],
            self._task_context.progress_cb,
            ctx.id,
        )

        doc = {
            "doc_id": doc_id,
            "kb_id": [str(ctx.kb_id)],
            "docnm_kwd": effective_doc_name,
            "title_tks": rag_tokenizer.tokenize(effective_doc_name),
            "raptor_kwd": "raptor",
            "extra": {"raptor_method": tree_builder},
        }
        if ctx.pagerank:
            doc[PAGERANK_FLD] = int(ctx.pagerank)

        chunk_layer = {}
        for layer_idx, (layer_start, layer_end) in enumerate(layers):
            if layer_idx == 0:
                continue
            for ci in range(layer_start, layer_end):
                chunk_layer[ci] = layer_idx

        res = []
        tk_count = 0
        for idx, item in enumerate(processed_chunks[original_length:], start=original_length):
            if len(item) >= 3:
                content, vctr, source_chunk_ids = item[0], item[1], item[2] or []
            else:
                content, vctr = item[0], item[1]
                source_chunk_ids = []
            d = copy.deepcopy(doc)
            d["id"] = make_raptor_summary_chunk_id(content, doc_id)
            d["create_time"] = str(datetime.now()).replace("T", " ")[:19]
            d["create_timestamp_flt"] = datetime.now().timestamp()
            d[vctr_nm] = vctr.tolist()
            d["content_with_weight"] = content
            d["content_ltks"] = rag_tokenizer.tokenize(content)
            d["content_sm_ltks"] = rag_tokenizer.fine_grained_tokenize(d["content_ltks"])
            d["raptor_layer_int"] = chunk_layer.get(idx, 1)
            if source_chunk_ids:
                d["source_chunk_ids"] = list(source_chunk_ids)
            res.append(d)
            tk_count += num_tokens_from_string(content)

        return res, tk_count

    @classmethod
    def _schedule_raptor_cleanup(cls, doc_id: str, keep_method: Optional[str], cleanup_list: List):
        """
        概述：
            执行`RaptorService._schedule_raptor_cleanup`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `doc_id`：文档 ID。
        - `keep_method`：参数 `keep_method`，含义以当前调用链约定为准。
        - `cleanup_list`：参数 `cleanup_list`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        cleanup_plan = (doc_id, keep_method)
        if cleanup_plan not in cleanup_list:
            cleanup_list.append(cleanup_plan)

    @classmethod
    async def _get_raptor_chunk_methods(cls, doc_id: str, tenant_id: str, kb_id: str) -> Set[str]:
        """
        概述：
            异步执行`RaptorService._get_raptor_chunk_methods`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `doc_id`：文档 ID。
        - `tenant_id`：租户 ID。
        - `kb_id`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        from common.doc_store.doc_store_base import OrderByExpr

        async def search_fields(fields: list, condition: dict, order_by=None):
            """
            概述：
                检索`RaptorService.search_fields`相关逻辑。
            
            参数：
            - `fields`：参数 `fields`，含义以当前调用链约定为准。
            - `condition`：查询或筛选条件。
            - `order_by`：排序表达式。
            
            返回：
                返回与原实现一致的处理结果。
            
            异常：
                透传底层实现抛出的异常，供调用方按原有控制流处理。
            """

            res = await thread_pool_exec(settings.docStoreConn.search, fields, [], condition, [], order_by or OrderByExpr(), 0, 10000, search.index_name(tenant_id), [kb_id])
            return settings.docStoreConn.get_fields(res, fields)

        try:
            # 同时接受``raptor`` (legacy per-摘要 rows, PSI。
            # 说明：这里补充 RAPTOR 层级、聚类流程或旧数据兼容约束。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # 说明：accurate across the migration.。
            primary = await search_fields(
                ["raptor_kwd", "extra"],
                {"doc_id": doc_id, "raptor_kwd": ["raptor", "raptor_tree"]},
            )
            if collect_raptor_chunk_ids(primary):
                return collect_raptor_methods(primary)

            return collect_raptor_methods(
                await search_fields(
                    ["raptor_kwd", "extra"],
                    {"doc_id": doc_id},
                    OrderByExpr().desc("create_timestamp_flt"),
                )
            )
        except Exception:
            logging.exception("Failed to check RAPTOR chunks for doc %s", doc_id)
            raise

    @staticmethod
    def _build_raptor_graph(rows: List[Dict]) -> Dict:
        """
        概述：
            执行`RaptorService._build_raptor_graph`相关逻辑。
        
        参数：
        - `rows`：数据行集合。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        # 说明：构建entities. Dedup by id so two identical-content 摘要。
        # 说明：collapse to one node — the canvas can't render 多个 nodes。
        # 说明：at the same id anyway, and identical 内容 is a defensible。
        # 说明：collapse.。
        by_id: Dict[str, Dict] = {}
        by_layer: Dict[int, List[str]] = {}

        for row in rows:
            content = row.get("content_with_weight")
            if not isinstance(content, str) or not content.strip():
                continue
            try:
                layer = int(row.get("raptor_layer_int") or 0)
            except (TypeError, ValueError):
                layer = 0
            if layer <= 0:
                # 说明：Layer 0 would be the original leaf 分块; RAPTOR。
                # 说明：摘要 start at layer 1. Anything claiming layer 0。
                # 说明：here is malformed; skip.。
                continue

            name = " ".join(content.split()[:16])
            nid = xxhash.xxh128(
                content.encode("utf-8", "surrogatepass"),
            ).hexdigest()  # 说明：32-char hex。
            if nid in by_id:
                continue
            source_chunk_ids = row.get("source_chunk_ids") or []
            if not isinstance(source_chunk_ids, list):
                source_chunk_ids = []
            by_id[nid] = {
                "id": nid,
                "name": name,
                "description": content,
                "source_chunk_ids": list(source_chunk_ids),
            }
            by_layer.setdefault(layer, []).append(nid)

        # 说明：这里补充 RAPTOR 层级、聚类流程或旧数据兼容约束。
        relations: List[Dict] = []
        layers_sorted = sorted(by_layer.keys())
        for layer in layers_sorted:
            child_layer = layer - 1
            if child_layer not in by_layer:
                continue
            for parent in by_layer[layer]:
                for child in by_layer[child_layer]:
                    if parent == child:
                        continue
                    relations.append({"from": parent, "to": child})

        return {"entities": list(by_id.values()), "relations": relations}

    async def _persist_raptor_graph_to_es(self, doc_id: str) -> None:
        """
        概述：
            异步执行`RaptorService._persist_raptor_graph_to_es`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `doc_id`：文档 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        from common.doc_store.doc_store_base import OrderByExpr

        ctx = self._task_context
        tenant_id = ctx.tenant_id
        kb_id_str = str(ctx.kb_id)
        index_nm = search.index_name(tenant_id)
        select_fields = ["content_with_weight", "raptor_layer_int", "source_chunk_ids"]
        try:
            res = await thread_pool_exec(
                settings.docStoreConn.search,
                select_fields,
                [],
                {"raptor_kwd": ["raptor"], "doc_id": [doc_id]},
                [],
                OrderByExpr(),
                0,
                10000,
                index_nm,
                [kb_id_str],
            )
            field_map = settings.docStoreConn.get_fields(res, select_fields)
        except Exception:
            logging.exception(
                "raptor_graph: load failed for kb=%s doc=%s",
                kb_id_str,
                doc_id,
            )
            return

        rows = list((field_map or {}).values())
        if not rows:
            logging.info(
                "raptor_graph: no summaries to render for kb=%s doc=%s",
                kb_id_str,
                doc_id,
            )
            return

        graph = self._build_raptor_graph(rows)
        if not graph["entities"]:
            logging.info(
                "raptor_graph: projection produced no entities for kb=%s doc=%s",
                kb_id_str,
                doc_id,
            )
            return

        row_id = xxhash.xxh64(
            f"raptor_graph:{kb_id_str}:{doc_id}".encode("utf-8", "surrogatepass"),
        ).hexdigest()
        row = {
            "id": row_id,
            "kb_id": kb_id_str,
            "doc_id": doc_id,
            "compile_kwd": "raptor_graph",
            "compilation_template_kind_kwd": "raptor",
            "content_with_weight": json.dumps(graph, ensure_ascii=False),
            "available_int": 0,
        }
        try:
            await thread_pool_exec(
                settings.docStoreConn.delete,
                {"compile_kwd": "raptor_graph", "doc_id": [doc_id]},
                index_nm,
                ctx.kb_id,
            )
        except Exception:
            logging.debug(
                "raptor_graph: prior delete failed for kb=%s doc=%s; relying on id-upsert",
                kb_id_str,
                doc_id,
            )
        try:
            await thread_pool_exec(
                settings.docStoreConn.insert,
                [row],
                index_nm,
                ctx.kb_id,
            )
            logging.info(
                "raptor_graph: stored %d entities / %d relations for kb=%s doc=%s",
                len(graph["entities"]),
                len(graph["relations"]),
                kb_id_str,
                doc_id,
            )
        except Exception:
            logging.exception(
                "raptor_graph: insert failed for kb=%s doc=%s",
                kb_id_str,
                doc_id,
            )
