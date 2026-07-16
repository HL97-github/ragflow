#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
文档服务（api/db/services/document_service.py）
================================================================================

【这个文件是干什么的？】
  知识库文档元数据 CRUD、解析进度汇总、分块计数、删除联动向量库，
  以及触发解析任务入队（含 RAPTOR/GraphRAG/Mindmap）。

【在项目中的角色】
  api/db/services/；Document 表是「文档在 MySQL 侧的登记簿」，
  真实分块在 ES/Infinity，解析由 task_executor 消费 Redis 队列完成。

【几个初学者需要知道的概念】
  DocumentService 内按「查询 / 进度 / 计数 / 删除」阅读；文末 queue_* 是入队入口。

【谁调用它？】
  - document_app、知识库相关 API
  - ragflow_server.update_progress、task_executor、file_service
================================================================================
"""
import logging
import random
from datetime import datetime
from time import monotonic

import xxhash
from peewee import fn, Case, JOIN

from api.constants import IMG_BASE64_PREFIX, FILE_NAME_LEN_LIMIT
from api.db import PIPELINE_SPECIAL_PROGRESS_FREEZE_TASK_TYPES, FileType, UserTenantRole, CanvasCategory
from api.db.db_models import DB, Document, Knowledgebase, Task, Tenant, UserTenant, File2Document, File, UserCanvas, User
from api.db.db_utils import bulk_insert_into_db
from api.db.services.common_service import CommonService, retry_deadlock_operation
from api.db.services.knowledgebase_service import KnowledgebaseService
from api.db.services.doc_metadata_service import DocMetadataService

from common import settings
from common.constants import ParserType, StatusEnum, TaskStatus, SVR_CONSUMER_GROUP_NAME, MAXIMUM_TASK_PAGE_NUMBER
from common.doc_store.doc_store_base import OrderByExpr
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, get_format_time

from rag.nlp import search
from rag.utils.redis_conn import REDIS_CONN


class DocumentService(CommonService):
    model = Document

    # ----- 列表与筛选 -----
    @classmethod
    def get_cls_model_fields(cls):
        """获取cls模型fields。"""
        return [
            cls.model.id,
            cls.model.thumbnail,
            cls.model.kb_id,
            cls.model.parser_id,
            cls.model.pipeline_id,
            cls.model.parser_config,
            cls.model.source_type,
            cls.model.type,
            cls.model.created_by,
            cls.model.name,
            cls.model.location,
            cls.model.size,
            cls.model.token_num,
            cls.model.chunk_num,
            cls.model.progress,
            cls.model.progress_msg,
            cls.model.process_begin_at,
            cls.model.process_duration,
            cls.model.suffix,
            cls.model.run,
            cls.model.status,
            cls.model.create_time,
            cls.model.create_date,
            cls.model.update_time,
            cls.model.update_date,
        ]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_list(cls, kb_id, page_number, items_per_page, orderby, desc, keywords, id, name, suffix=None, run=None, doc_ids=None):
        """获取list。"""
        fields = cls.get_cls_model_fields()
        docs = (
            cls.model.select(*[*fields, UserCanvas.title])
            .join(File2Document, on=(File2Document.document_id == cls.model.id))
            .join(File, on=(File.id == File2Document.file_id))
            .join(UserCanvas, on=((cls.model.pipeline_id == UserCanvas.id) & (UserCanvas.canvas_category == CanvasCategory.DataFlow.value)), join_type=JOIN.LEFT_OUTER)
            .where(cls.model.kb_id == kb_id)
        )
        if id:
            docs = docs.where(cls.model.id == id)
        if name:
            docs = docs.where(cls.model.name == name)
        if keywords:
            docs = docs.where(fn.LOWER(cls.model.name).contains(keywords.lower()))
        if doc_ids is not None:
            docs = docs.where(cls.model.id.in_(doc_ids))
        if suffix:
            docs = docs.where(cls.model.suffix.in_(suffix))
        if run:
            docs = docs.where(cls.model.run.in_(run))
        if desc:
            docs = docs.order_by(cls.model.getter_by(orderby).desc())
        else:
            docs = docs.order_by(cls.model.getter_by(orderby).asc())

        count = docs.count()
        docs = docs.paginate(page_number, items_per_page)

        docs_list = list(docs.dicts())
        doc_ids_on_page = [doc["id"] for doc in docs_list]
        metadata_map = DocMetadataService.get_metadata_for_documents(doc_ids_on_page, kb_id) if doc_ids_on_page else {}
        for doc in docs_list:
            doc["meta_fields"] = metadata_map.get(doc["id"], {})
        return docs_list, count

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def check_doc_health(cls, tenant_id: str, filename):
        """检查文档健康状态。"""
        import os

        MAX_FILE_NUM_PER_USER = int(os.environ.get("MAX_FILE_NUM_PER_USER", 0))
        if 0 < MAX_FILE_NUM_PER_USER <= DocumentService.get_doc_count(tenant_id):
            raise RuntimeError("Exceed the maximum file number of a free user!")
        if len(filename.encode("utf-8")) > FILE_NAME_LEN_LIMIT:
            raise RuntimeError("Exceed the maximum length of file name!")
        return True

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_by_kb_id(cls, kb_id, page_number, items_per_page, orderby, desc, keywords, run_status, types, suffix, name=None, doc_ids=None, return_empty_metadata=False):
        """获取bykbid。"""
        fields = cls.get_cls_model_fields()
        if keywords:
            docs = (
                cls.model.select(*[*fields, UserCanvas.title.alias("pipeline_name"), User.nickname])
                .join(File2Document, on=(File2Document.document_id == cls.model.id))
                .join(File, on=(File.id == File2Document.file_id))
                .join(UserCanvas, on=(cls.model.pipeline_id == UserCanvas.id), join_type=JOIN.LEFT_OUTER)
                .join(User, on=(cls.model.created_by == User.id), join_type=JOIN.LEFT_OUTER)
                .where((cls.model.kb_id == kb_id), (fn.LOWER(cls.model.name).contains(keywords.lower())))
            )
        else:
            docs = (
                cls.model.select(*[*fields, UserCanvas.title.alias("pipeline_name"), User.nickname])
                .join(File2Document, on=(File2Document.document_id == cls.model.id))
                .join(UserCanvas, on=(cls.model.pipeline_id == UserCanvas.id), join_type=JOIN.LEFT_OUTER)
                .join(File, on=(File.id == File2Document.file_id))
                .join(User, on=(cls.model.created_by == User.id), join_type=JOIN.LEFT_OUTER)
                .where(cls.model.kb_id == kb_id)
            )
        if doc_ids is not None:
            docs = docs.where(cls.model.id.in_(doc_ids))
        if run_status:
            docs = docs.where(cls.model.run.in_(run_status))
        if types:
            docs = docs.where(cls.model.type.in_(types))
        if suffix:
            docs = docs.where(cls.model.suffix.in_(suffix))
        if name:
            docs = docs.where(cls.model.name == name)

        if return_empty_metadata:
            metadata_map = DocMetadataService.get_metadata_for_documents(None, kb_id)
            doc_ids_with_metadata = set(metadata_map.keys())
            if doc_ids_with_metadata:
                docs = docs.where(cls.model.id.not_in(doc_ids_with_metadata))

        count = docs.count()
        if desc:
            docs = docs.order_by(cls.model.getter_by(orderby).desc())
        else:
            docs = docs.order_by(cls.model.getter_by(orderby).asc())

        if page_number and items_per_page:
            docs = docs.paginate(page_number, items_per_page)

        docs_list = list(docs.dicts())
        if return_empty_metadata:
            for doc in docs_list:
                doc["meta_fields"] = {}
        else:
            doc_ids_on_page = [doc["id"] for doc in docs_list]
            metadata_map = DocMetadataService.get_metadata_for_documents(doc_ids_on_page, kb_id) if doc_ids_on_page else {}
            for doc in docs_list:
                doc["meta_fields"] = metadata_map.get(doc["id"], {})
        return docs_list, count

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_filter_by_kb_id(cls, kb_id, keywords, run_status, types, suffix):
        """聚合筛选项：文件后缀计数、run_status 计数、metadata 键值计数。
返回 (filters_dict, total)。run_status 键如 "1"=RUNNING, "2"=CANCEL。"""
        fields = cls.get_cls_model_fields()
        if keywords:
            query = (
                cls.model.select(*fields)
                .join(File2Document, on=(File2Document.document_id == cls.model.id))
                .join(File, on=(File.id == File2Document.file_id))
                .where((cls.model.kb_id == kb_id), (fn.LOWER(cls.model.name).contains(keywords.lower())))
            )
        else:
            query = cls.model.select(*fields).join(File2Document, on=(File2Document.document_id == cls.model.id)).join(File, on=(File.id == File2Document.file_id)).where(cls.model.kb_id == kb_id)

        if run_status:
            query = query.where(cls.model.run.in_(run_status))
        if types:
            query = query.where(cls.model.type.in_(types))
        if suffix:
            query = query.where(cls.model.suffix.in_(suffix))

        rows = query.select(cls.model.run, cls.model.suffix, cls.model.id)
        total = rows.count()

        suffix_counter = {}
        run_status_counter = {}
        metadata_counter = {}
        empty_metadata_count = 0

        doc_ids = [row.id for row in rows]
        metadata = {}
        if doc_ids:
            try:
                metadata = DocMetadataService.get_metadata_for_documents(doc_ids, kb_id)
            except Exception as e:
                logging.warning(f"Failed to fetch metadata from ES/Infinity: {e}")

        for row in rows:
            suffix_counter[row.suffix] = suffix_counter.get(row.suffix, 0) + 1
            run_status_counter[str(row.run)] = run_status_counter.get(str(row.run), 0) + 1
            meta_fields = metadata.get(row.id, {})
            if not meta_fields:
                empty_metadata_count += 1
                continue
            has_valid_meta = False
            for key, value in meta_fields.items():
                values = value if isinstance(value, list) else [value]
                for vv in values:
                    if vv is None:
                        continue
                    if isinstance(vv, str) and not vv.strip():
                        continue
                    sv = str(vv)
                    if key not in metadata_counter:
                        metadata_counter[key] = {}
                    metadata_counter[key][sv] = metadata_counter[key].get(sv, 0) + 1
                    has_valid_meta = True
            if not has_valid_meta:
                empty_metadata_count += 1

        metadata_counter["empty_metadata"] = {"true": empty_metadata_count}
        return {
            "suffix": suffix_counter,
            "run_status": run_status_counter,
            "metadata": metadata_counter,
        }, total

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_parsing_status_by_kb_ids(cls, kb_ids: list[str]) -> dict[str, dict[str, int]]:
        """按数据集（kb_id）聚合文档解析状态计数。

        对每个 `kb_id`，统计各运行状态桶中的文档数量：
            - `unstart_count`（`run == "0"`）
            - `running_count`（`run == "1"`）
            - `cancel_count`（`run == "2"`）
            - `done_count`（`run == "3"`）
            - `fail_count`（`run == "4"`）

        返回值是一个以 `kb_id` 为键的字典，例如：
            `{"kb-abc": {"unstart_count": 10, "running_count": 2, ...}, ...}`
        """
        if not kb_ids:
            return {}

        status_field_map = {
            TaskStatus.UNSTART.value: "unstart_count",
            TaskStatus.RUNNING.value: "running_count",
            TaskStatus.CANCEL.value: "cancel_count",
            TaskStatus.DONE.value: "done_count",
            TaskStatus.FAIL.value: "fail_count",
        }

        empty_status = {v: 0 for v in status_field_map.values()}
        result: dict[str, dict[str, int]] = {kb_id: dict(empty_status) for kb_id in kb_ids}

        rows = (
            cls.model.select(
                cls.model.kb_id,
                cls.model.run,
                fn.COUNT(cls.model.id).alias("cnt"),
            )
            .where(cls.model.kb_id.in_(kb_ids))
            .group_by(cls.model.kb_id, cls.model.run)
            .dicts()
        )

        for row in rows:
            kb_id = row["kb_id"]
            run_val = str(row["run"])
            field_name = status_field_map.get(run_val)
            if field_name and kb_id in result:
                result[kb_id][field_name] = int(row["cnt"])

        return result

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def count_by_kb_id(cls, kb_id, keywords, run_status, types):
        """处理countbykbid。"""
        if keywords:
            docs = cls.model.select().where((cls.model.kb_id == kb_id), (fn.LOWER(cls.model.name).contains(keywords.lower())))
        else:
            docs = cls.model.select().where(cls.model.kb_id == kb_id)

        if run_status:
            docs = docs.where(cls.model.run.in_(run_status))
        if types:
            docs = docs.where(cls.model.type.in_(types))

        count = docs.count()

        return count

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_total_size_by_kb_id(cls, kb_id, keywords="", run_status=[], types=[]):
        """获取totalsizebykbid。"""
        query = cls.model.select(fn.COALESCE(fn.SUM(cls.model.size), 0)).where(cls.model.kb_id == kb_id)

        if keywords:
            query = query.where(fn.LOWER(cls.model.name).contains(keywords.lower()))
        if run_status:
            query = query.where(cls.model.run.in_(run_status))
        if types:
            query = query.where(cls.model.type.in_(types))

        return int(query.scalar()) or 0

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_all_doc_ids_by_kb_ids(cls, kb_ids):
        """获取all文档idsbykbids。"""
        fields = [cls.model.id, cls.model.kb_id]
        docs = cls.model.select(*fields).where(cls.model.kb_id.in_(kb_ids))
        docs.order_by(cls.model.create_time.asc())
        # 深分页可能较慢，后续再优化
        offset, limit = 0, 100
        res = []
        while True:
            doc_batch = docs.offset(offset).limit(limit)
            _temp = list(doc_batch.dicts())
            if not _temp:
                break
            res.extend(_temp)
            offset += limit
        return res

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def list_doc_headers_by_kb_and_source_type(cls, kb_id, source_type, page_size=500):
        """列出文档headersbykbandsourcetype。"""
        fields = [cls.model.id, cls.model.kb_id, cls.model.source_type, cls.model.name]
        docs = (
            cls.model.select(*fields)
            .where(
                cls.model.kb_id == kb_id,
                cls.model.source_type == source_type,
            )
            .order_by(cls.model.create_time.asc())
        )
        offset = 0
        res = []
        while True:
            doc_batch = docs.offset(offset).limit(page_size)
            _temp = list(doc_batch.dicts())
            if not _temp:
                break
            res.extend(_temp)
            offset += page_size
        return res

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def list_id_content_hash_map_by_kb_and_source_type(cls, kb_id, source_type, page_size=500):
        """返回连接器现有文档的 {doc_id: content_hash} 映射。

        供“指纹绕过”路径使用，用来判断哪些键可以跳过重新抓取:
        如果连接器列表里的 fingerprint 与 `content_hash` 一致，
        说明自上次同步以来正文没有变化。

        这里按 `create_time` 排序，确保在并发写入场景下，
        `LIMIT/OFFSET` 分页仍然稳定；否则分页边界可能发生丢行或重行，
        最终得到的映射会静默漏项。
        """
        fields = [cls.model.id, cls.model.content_hash]
        docs = (
            cls.model.select(*fields)
            .where(
                cls.model.kb_id == kb_id,
                cls.model.source_type == source_type,
            )
            .order_by(cls.model.create_time.asc())
        )
        offset = 0
        result: dict[str, str] = {}
        while True:
            batch = list(docs.offset(offset).limit(page_size).dicts())
            if not batch:
                break
            for row in batch:
                result[row["id"]] = row.get("content_hash") or ""
            offset += page_size
        return result

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_all_docs_by_creator_id(cls, creator_id):
        """获取alldocsbycreatorid。"""
        fields = [cls.model.id, cls.model.kb_id, cls.model.token_num, cls.model.chunk_num, Knowledgebase.tenant_id]
        docs = cls.model.select(*fields).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(cls.model.created_by == creator_id)
        docs.order_by(cls.model.create_time.asc())
        # 深分页可能较慢，后续再优化
        offset, limit = 0, 100
        res = []
        while True:
            doc_batch = docs.offset(offset).limit(limit)
            _temp = list(doc_batch.dicts())
            if not _temp:
                break
            res.extend(_temp)
            offset += limit
        return res

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def insert(cls, doc):
        """处理insert。"""
        if not cls.save(**doc):
            raise RuntimeError("Database error (Document)!")
        if not KnowledgebaseService.atomic_increase_doc_num_by_id(doc["kb_id"]):
            raise RuntimeError("Database error (Knowledgebase)!")
        return Document(**doc)

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def remove_document(cls, doc, tenant_id):
        """移除文档。"""
        from api.db.services.task_service import TaskService, cancel_all_task_of

        if not cls.delete_document_and_update_kb_counts(doc.id):
            return True

        chunk_index_name = search.index_name(tenant_id)
        chunk_index_exists = settings.docStoreConn.index_exist(chunk_index_name, doc.kb_id)

        # 先调用 task_service.py 中的预设函数取消所有运行中的任务，并在 Redis 中打取消标记
        try:
            cancel_all_task_of(doc.id)
            logging.info(f"Cancelled all tasks for document {doc.id}")
        except Exception as e:
            logging.warning(f"Failed to cancel tasks for document {doc.id}: {e}")

        # 从数据库删除任务
        try:
            TaskService.filter_delete([Task.doc_id == doc.id])
        except Exception as e:
            logging.warning(f"Failed to delete tasks for document {doc.id}: {e}")

        # 删除 chunk 图片（非关键路径，记录日志后继续）
        try:
            if chunk_index_exists:
                cls.delete_chunk_images(doc, tenant_id)
        except Exception as e:
            logging.warning(f"Failed to delete chunk images for document {doc.id}: {e}")

        # 删除缩略图（非关键路径，记录日志后继续）
        try:
            if doc.thumbnail and not doc.thumbnail.startswith(IMG_BASE64_PREFIX):
                if settings.STORAGE_IMPL.obj_exist(doc.kb_id, doc.thumbnail):
                    settings.STORAGE_IMPL.rm(doc.kb_id, doc.thumbnail)
        except Exception as e:
            logging.warning(f"Failed to delete thumbnail for document {doc.id}: {e}")

        # 从文档存储中删除 chunks：这是关键步骤，需要记录错误
        try:
            settings.docStoreConn.delete({"doc_id": doc.id}, chunk_index_name, doc.kb_id)
        except Exception as e:
            logging.error(f"Failed to delete chunks from doc store for document {doc.id}: {e}")

        # 从知识库树状导航 Markdown 中裁剪掉该文档对应的条目
        # 这是尽力而为的操作：该 Markdown 属于下游产物，
        # 即使失败也不能阻塞文档删除。
        try:
            from rag.advanced_rag.knowlege_compile.dataset_nav import (
                remove_dataset_nav_doc_sync,
            )

            remove_dataset_nav_doc_sync(tenant_id, doc.kb_id, doc.id)
        except Exception as e:
            logging.warning(
                f"Failed to prune dataset_nav for document {doc.id}: {e}",
            )

        # 删除文档元数据（非关键路径，记录日志后继续）
        try:
            DocMetadataService.delete_document_metadata(doc.id, doc.kb_id, tenant_id)
        except Exception as e:
            logging.warning(f"Failed to delete metadata for document {doc.id}: {e}")

        # 清理知识图谱引用（非关键路径，记录日志后继续）
        try:
            if chunk_index_exists:
                graph_source = settings.docStoreConn.get_fields(
                    settings.docStoreConn.search(["source_id"], [], {"kb_id": doc.kb_id, "knowledge_graph_kwd": ["graph"]}, [], OrderByExpr(), 0, 1, chunk_index_name, [doc.kb_id]),
                    ["source_id"],
                )
                if len(graph_source) > 0 and doc.id in list(graph_source.values())[0]["source_id"]:
                    settings.docStoreConn.update(
                        {"kb_id": doc.kb_id, "knowledge_graph_kwd": ["entity", "relation", "graph", "subgraph", "community_report"], "source_id": doc.id},
                        {"remove": {"source_id": doc.id}},
                        chunk_index_name,
                        doc.kb_id,
                    )
                    settings.docStoreConn.update({"kb_id": doc.kb_id, "knowledge_graph_kwd": ["graph"]}, {"removed_kwd": "Y"}, chunk_index_name, doc.kb_id)
                    settings.docStoreConn.delete(
                        {"kb_id": doc.kb_id, "knowledge_graph_kwd": ["entity", "relation", "graph", "subgraph", "community_report"], "must_not": {"exists": "source_id"}},
                        chunk_index_name,
                        doc.kb_id,
                    )
        except Exception as e:
            logging.warning(f"Failed to cleanup knowledge graph for document {doc.id}: {e}")

        return True

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def delete_chunk_images(cls, doc, tenant_id):
        """删除分块images。"""
        page = 0
        page_size = 1000
        while True:
            chunks = settings.docStoreConn.search(["img_id"], [], {"doc_id": doc.id}, [], OrderByExpr(), page * page_size, page_size, search.index_name(tenant_id), [doc.kb_id])
            chunk_ids = settings.docStoreConn.get_doc_ids(chunks)
            if not chunk_ids:
                break
            for cid in chunk_ids:
                if settings.STORAGE_IMPL.obj_exist(doc.kb_id, cid):
                    settings.STORAGE_IMPL.rm(doc.kb_id, cid)
            page += 1

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_newly_uploaded(cls):
        """获取newlyuploaded。"""
        fields = [
            cls.model.id,
            cls.model.kb_id,
            cls.model.parser_id,
            cls.model.parser_config,
            cls.model.name,
            cls.model.type,
            cls.model.location,
            cls.model.size,
            Knowledgebase.tenant_id,
            Tenant.embd_id,
            Tenant.img2txt_id,
            Tenant.asr_id,
            cls.model.update_time,
        ]
        docs = (
            cls.model.select(*fields)
            .join(Knowledgebase, on=(cls.model.kb_id == Knowledgebase.id))
            .join(Tenant, on=(Knowledgebase.tenant_id == Tenant.id))
            .where(
                cls.model.status == StatusEnum.VALID.value,
                ~(cls.model.type == FileType.VIRTUAL.value),
                cls.model.progress == 0,
                cls.model.update_time >= current_timestamp() - 1000 * 600,
                cls.model.run == TaskStatus.RUNNING.value,
            )
            .order_by(cls.model.update_time.asc())
        )
        return list(docs.dicts())

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_unfinished_docs(cls):
        """获取unfinisheddocs。"""
        fields = [cls.model.id, cls.model.process_begin_at, cls.model.parser_config, cls.model.progress_msg, cls.model.run, cls.model.parser_id]
        unfinished_task_query = Task.select(Task.doc_id).where((Task.progress >= 0) & (Task.progress < 1))
        docs_with_non_failed_tasks = Task.select(Task.doc_id).where(Task.progress >= 0).distinct()

        docs = cls.model.select(*fields).where(
            cls.model.status == StatusEnum.VALID.value,
            ~(cls.model.type == FileType.VIRTUAL.value),
            ((cls.model.run.is_null(True)) | (cls.model.run != TaskStatus.CANCEL.value)),
            (
                ((cls.model.progress < 1) & (cls.model.progress > 0))
                | (cls.model.id.in_(unfinished_task_query))
                | ((cls.model.progress == -1) & (cls.model.run == TaskStatus.FAIL.value) & (cls.model.id.in_(docs_with_non_failed_tasks)))
            ),
        )  # 包括 GraphRAG/RAPTOR/Mindmap；重新同步失败文档
        return list(docs.dicts())

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def increment_chunk_num(cls, doc_id, kb_id, token_num, chunk_num, duration):
        """以原子方式增加文档及其知识库上的 chunk/token 计数。"""
        with DB.atomic():
            num = (
                cls.model.update(
                    token_num=cls.model.token_num + token_num,
                    chunk_num=cls.model.chunk_num + chunk_num,
                    process_duration=cls.model.process_duration + duration,
                )
                .where((cls.model.id == doc_id) & (cls.model.kb_id == kb_id))
                .execute()
            )
            if num == 0:
                logging.error(
                    "increment_chunk_num: no document matched doc_id=%s kb_id=%s token_num=%s chunk_num=%s duration=%s",
                    doc_id,
                    kb_id,
                    token_num,
                    chunk_num,
                    duration,
                )
                raise LookupError("Document not found which is supposed to be there")
            num = (
                Knowledgebase.update(
                    token_num=Knowledgebase.token_num + token_num,
                    chunk_num=Knowledgebase.chunk_num + chunk_num,
                )
                .where(Knowledgebase.id == kb_id)
                .execute()
            )
            if num == 0:
                logging.error(
                    "increment_chunk_num: no knowledgebase matched kb_id=%s for doc_id=%s token_num=%s chunk_num=%s duration=%s",
                    kb_id,
                    doc_id,
                    token_num,
                    chunk_num,
                    duration,
                )
                raise LookupError("Knowledgebase not found which is supposed to be there")
        return num

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def decrement_chunk_num(cls, doc_id, kb_id, token_num, chunk_num, duration):
        """以原子方式减少文档及其知识库上的 chunk/token 计数。"""
        with DB.atomic():
            num = (
                cls.model.update(
                    token_num=cls.model.token_num - token_num,
                    chunk_num=cls.model.chunk_num - chunk_num,
                    process_duration=cls.model.process_duration + duration,
                )
                .where((cls.model.id == doc_id) & (cls.model.kb_id == kb_id))
                .execute()
            )
            if num == 0:
                raise LookupError("Document not found which is supposed to be there")
            num = (
                Knowledgebase.update(
                    token_num=Knowledgebase.token_num - token_num,
                    chunk_num=Knowledgebase.chunk_num - chunk_num,
                )
                .where(Knowledgebase.id == kb_id)
                .execute()
            )
            if num == 0:
                logging.error(
                    "decrement_chunk_num: no knowledgebase matched kb_id=%s for doc_id=%s token_num=%s chunk_num=%s duration=%s",
                    kb_id,
                    doc_id,
                    token_num,
                    chunk_num,
                    duration,
                )
                raise LookupError("Knowledgebase not found which is supposed to be there")
        return num

    # ----- 列表与筛选 -----
    @classmethod
    @retry_deadlock_operation()
    @DB.connection_context()
    def delete_document_and_update_kb_counts(cls, doc_id) -> bool:
        """以原子方式删除文档记录，并同步更新知识库计数。

        若文档由本次调用删除，则返回 `True`；若它已被并发请求提前删除，
        则返回 `False`（保持幂等）。
        """
        with DB.atomic():
            doc = (
                cls.model.select(
                    cls.model.id,
                    cls.model.kb_id,
                    cls.model.token_num,
                    cls.model.chunk_num,
                )
                .where(cls.model.id == doc_id)
                .for_update()
                .get_or_none()
            )
            if doc is None:
                return False
            deleted = cls.model.delete().where(cls.model.id == doc_id).execute()
            if not deleted:
                return False
            Knowledgebase.update(
                token_num=Knowledgebase.token_num - doc.token_num,
                chunk_num=Knowledgebase.chunk_num - doc.chunk_num,
                doc_num=Knowledgebase.doc_num - 1,
            ).where(Knowledgebase.id == doc.kb_id).execute()
        return True

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def clear_chunk_num(cls, doc_id):
        """已废弃：请改用 delete_document_and_update_kb_counts。"""
        doc = cls.model.get_by_id(doc_id)
        assert doc, "Can't find document in database."

        num = (
            Knowledgebase.update(token_num=Knowledgebase.token_num - doc.token_num, chunk_num=Knowledgebase.chunk_num - doc.chunk_num, doc_num=Knowledgebase.doc_num - 1)
            .where(Knowledgebase.id == doc.kb_id)
            .execute()
        )
        return num

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def clear_chunk_num_when_rerun(cls, doc_id):
        """清理分块numwhenrerun。"""
        doc = cls.model.get_by_id(doc_id)
        assert doc, "Can't find document in database."

        num = (
            Knowledgebase.update(
                token_num=Knowledgebase.token_num - doc.token_num,
                chunk_num=Knowledgebase.chunk_num - doc.chunk_num,
            )
            .where(Knowledgebase.id == doc.kb_id)
            .execute()
        )
        return num

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_tenant_id(cls, doc_id):
        """获取租户id。"""
        docs = cls.model.select(Knowledgebase.tenant_id).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(cls.model.id == doc_id, Knowledgebase.status == StatusEnum.VALID.value)
        docs = docs.dicts()
        if not docs:
            return None
        return docs[0]["tenant_id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_knowledgebase_id(cls, doc_id):
        """获取知识库id。"""
        docs = cls.model.select(cls.model.kb_id).where(cls.model.id == doc_id)
        docs = docs.dicts()
        if not docs:
            return None
        return docs[0]["kb_id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_tenant_id_by_name(cls, name):
        """获取租户idby名称。"""
        docs = cls.model.select(Knowledgebase.tenant_id).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(cls.model.name == name, Knowledgebase.status == StatusEnum.VALID.value)
        docs = docs.dicts()
        if not docs:
            return None
        return docs[0]["tenant_id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def accessible(cls, doc_id, user_id):
        """处理accessible。"""
        e, doc = cls.get_by_id(doc_id)
        if not e:
            return False
        return KnowledgebaseService.accessible(doc.kb_id, user_id)

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def accessible4deletion(cls, doc_id, user_id):
        """处理accessible4deletion。"""
        docs = (
            cls.model.select(cls.model.id)
            .join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id))
            .join(UserTenant, on=((UserTenant.tenant_id == Knowledgebase.created_by) & (UserTenant.user_id == user_id)))
            .where(cls.model.id == doc_id, UserTenant.status == StatusEnum.VALID.value, ((UserTenant.role == UserTenantRole.NORMAL) | (UserTenant.role == UserTenantRole.OWNER)))
            .paginate(0, 1)
        )
        docs = docs.dicts()
        if not docs:
            return False
        return True

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_embd_id(cls, doc_id):
        """获取embdid。"""
        docs = cls.model.select(Knowledgebase.embd_id).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(cls.model.id == doc_id, Knowledgebase.status == StatusEnum.VALID.value)
        docs = docs.dicts()
        if not docs:
            return None
        return docs[0]["embd_id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_tenant_embd_id(cls, doc_id):
        """获取租户embdid。"""
        docs = (
            cls.model.select(Knowledgebase.tenant_embd_id).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(cls.model.id == doc_id, Knowledgebase.status == StatusEnum.VALID.value)
        )
        docs = docs.dicts()
        if not docs:
            return None
        return docs[0]["tenant_embd_id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_chunking_config(cls, doc_id):
        """获取chunking配置。"""
        configs = (
            cls.model.select(
                cls.model.id,
                cls.model.kb_id,
                cls.model.parser_id,
                cls.model.parser_config,
                cls.model.size,
                cls.model.content_hash,
                Knowledgebase.language,
                Knowledgebase.embd_id,
                Tenant.id.alias("tenant_id"),
                Tenant.img2txt_id,
                Tenant.asr_id,
                Tenant.llm_id,
            )
            .join(Knowledgebase, on=(cls.model.kb_id == Knowledgebase.id))
            .join(Tenant, on=(Knowledgebase.tenant_id == Tenant.id))
            .where(cls.model.id == doc_id)
        )
        configs = configs.dicts()
        if not configs:
            return None
        return configs[0]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_doc_id_by_doc_name(cls, doc_name):
        """获取文档idby文档名称。"""
        fields = [cls.model.id]
        doc_id = cls.model.select(*fields).where(cls.model.name == doc_name)
        doc_id = doc_id.dicts()
        if not doc_id:
            return None
        return doc_id[0]["id"]

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_doc_ids_by_doc_names(cls, doc_names):
        """获取文档idsby文档名称列表。"""
        if not doc_names:
            return []

        query = cls.model.select(cls.model.id).where(cls.model.name.in_(doc_names))
        return list(query.scalars().iterator())

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_thumbnails(cls, docids):
        """获取thumbnails。"""
        fields = [cls.model.id, cls.model.kb_id, cls.model.thumbnail]
        return list(cls.model.select(*fields).where(cls.model.id.in_(docids)).dicts())

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def update_parser_config(cls, id, config):
        """更新parser配置。"""
        if not config:
            return
        e, d = cls.get_by_id(id)
        if not e:
            raise LookupError(f"Document({id}) not found.")

        def dfs_update(old, new):
            """处理dfsupdate。"""
            for k, v in new.items():
                if k not in old:
                    old[k] = v
                    continue
                if isinstance(v, dict) and isinstance(old[k], dict):
                    dfs_update(old[k], v)
                else:
                    old[k] = v

        dfs_update(d.parser_config, config)
        if not config.get("raptor") and d.parser_config.get("raptor"):
            del d.parser_config["raptor"]
        cls.update_by_id(id, {"parser_config": d.parser_config})

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_doc_count(cls, tenant_id):
        """获取文档count。"""
        docs = cls.model.select(cls.model.id).join(Knowledgebase, on=(Knowledgebase.id == cls.model.kb_id)).where(Knowledgebase.tenant_id == tenant_id)
        return len(docs)

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def begin2parse(cls, doc_id, keep_progress=False):
        """标记文档开始解析（progress=0，除非 keep_progress 保留原进度）。"""
        info = {
            "progress_msg": "Task is queued...",
            "process_begin_at": get_format_time(),
        }
        if not keep_progress:
            info["progress"] = random.random() * 1 / 100.0
            info["run"] = TaskStatus.RUNNING.value
            # 对 GraphRAG、RAPTOR 和 Mindmap 任务，当 keep_progress=True 时保持文档处于 DONE 状态

        cls.model.update(info).where((cls.model.id == doc_id) & ((cls.model.run.is_null(True)) | (cls.model.run != TaskStatus.CANCEL.value))).execute()

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def update_progress(cls):
        """更新progress。"""
        docs = cls.get_unfinished_docs()

        cls._sync_progress(docs)

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def update_progress_immediately(cls, docs: list[dict]):
        """更新progressimmediately。"""
        if not docs:
            return

        cls._sync_progress(docs)

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def _sync_progress(cls, docs: list[dict]):
        """内部：按 Task 进度汇总写回 Document.run / progress / progress_msg。"""
        from api.db.services.task_service import TaskService

        for d in docs:
            try:
                tsks = TaskService.query(doc_id=d["id"], order_by=Task.create_time)
                if not tsks:
                    continue
                msg = []
                prg = 0
                finished = True
                bad = 0
                e, doc = DocumentService.get_by_id(d["id"])
                status = doc.run  # 通常为 TaskStatus.RUNNING.value
                if status == TaskStatus.CANCEL.value:
                    continue
                doc_progress = doc.progress if doc and doc.progress else 0.0
                special_task_running = False
                priority = 0
                # 按优先级统计该文档自身尚未开始的任务数，
                # 以便把它们从“队列前方待处理任务数”里扣除
                # （仅针对对应优先级队列）。
                own_queued_by_priority = {}
                for t in tsks:
                    task_type = (t.task_type or "").lower()
                    if task_type in PIPELINE_SPECIAL_PROGRESS_FREEZE_TASK_TYPES:
                        special_task_running = True
                    if 0 <= t.progress < 1:
                        finished = False
                    if t.progress == -1:
                        bad += 1
                    if (t.progress or 0) == 0:
                        own_queued_by_priority[t.priority] = own_queued_by_priority.get(t.priority, 0) + 1
                    prg += t.progress if t.progress >= 0 else 0
                    if (t.progress_msg or "").strip():
                        msg.append(t.progress_msg)
                    priority = max(priority, t.priority)
                prg /= len(tsks)
                if finished and bad:
                    prg = -1
                    status = TaskStatus.FAIL.value
                elif finished:
                    prg = 1
                    status = TaskStatus.DONE.value
                elif not finished:
                    status = TaskStatus.RUNNING.value

                # 仅对特殊任务、已解析文档且尚未完成的场景生效
                freeze_progress = special_task_running and doc_progress >= 1 and not finished
                msg = "\n".join(sorted(msg))
                begin_at = d.get("process_begin_at")
                if not begin_at:
                    begin_at = datetime.now()
                    # 兜底处理
                    cls.update_by_id(d["id"], {"process_begin_at": begin_at})

                info = {"process_duration": max(datetime.timestamp(datetime.now()) - begin_at.timestamp(), 0), "run": status}
                if prg != 0 and not freeze_progress:
                    info["progress"] = prg
                if msg:
                    info["progress_msg"] = msg
                    if msg.endswith("created task graphrag") or msg.endswith("created task raptor") or msg.endswith("created task mindmap"):
                        # 排除该文档自己在同一优先级队列中的排队任务：
                        # 它们并不在“它自己前面”，
                        # 而正是它正在等待被执行的工作。
                        queue_ahead = max(0, get_queue_length(priority) - own_queued_by_priority.get(priority, 0))
                        info["progress_msg"] += "\n%d tasks are ahead in the queue..." % queue_ahead
                else:
                    queue_ahead = max(0, get_queue_length(priority) - own_queued_by_priority.get(priority, 0))
                    info["progress_msg"] = "%d tasks are ahead in the queue..." % queue_ahead
                info["update_time"] = current_timestamp()
                info["update_date"] = get_format_time()
                (cls.model.update(info).where((cls.model.id == d["id"]) & ((cls.model.run.is_null(True)) | (cls.model.run != TaskStatus.CANCEL.value))).execute())
            except Exception as e:
                if str(e).find("'0'") < 0:
                    logging.exception("fetch task exception")

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_kb_doc_count(cls, kb_id):

        """获取kb文档count。"""
        return cls.model.select().where(cls.model.kb_id == kb_id).count()

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def get_all_kb_doc_count(cls):
        """获取allkb文档count。"""
        result = {}
        rows = cls.model.select(cls.model.kb_id, fn.COUNT(cls.model.id).alias("count")).group_by(cls.model.kb_id)
        for row in rows:
            result[row.kb_id] = row.count
        return result

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def do_cancel(cls, doc_id):
        """处理docancel。"""
        try:
            _, doc = DocumentService.get_by_id(doc_id)
            return doc.run == TaskStatus.CANCEL.value or doc.progress < 0
        except Exception:
            pass
        return False

    # ----- 列表与筛选 -----
    @classmethod
    @DB.connection_context()
    def knowledgebase_basic_info(cls, kb_id: str) -> dict[str, int]:
        # 已取消：run == "2"
        """处理知识库basicinfo。"""
        cancelled = cls.model.select(fn.COUNT(1)).where((cls.model.kb_id == kb_id) & (cls.model.run == TaskStatus.CANCEL)).scalar()
        downloaded = cls.model.select(fn.COUNT(1)).where(cls.model.kb_id == kb_id, cls.model.source_type != "local").scalar()

        row = (
            cls.model.select(
                # 已完成：progress == 1
                fn.COALESCE(fn.SUM(Case(None, [(cls.model.progress == 1, 1)], 0)), 0).alias("finished"),
                # 失败：progress == -1
                fn.COALESCE(fn.SUM(Case(None, [(cls.model.progress == -1, 1)], 0)), 0).alias("failed"),
                # 处理中：0 <= progress < 1
                fn.COALESCE(
                    fn.SUM(
                        Case(
                            None,
                            [
                                (((cls.model.progress == 0) | ((cls.model.progress > 0) & (cls.model.progress < 1))), 1),
                            ],
                            0,
                        )
                    ),
                    0,
                ).alias("processing"),
            )
            .where((cls.model.kb_id == kb_id) & ((cls.model.run.is_null(True)) | (cls.model.run != TaskStatus.CANCEL)))
            .dicts()
            .get()
        )

        return {"processing": int(row["processing"]), "finished": int(row["finished"]), "failed": int(row["failed"]), "cancelled": int(cancelled), "downloaded": int(downloaded)}

    # ----- 列表与筛选 -----
    @classmethod
    def run(cls, tenant_id: str, doc: dict, kb_table_num_map: dict):
        """运行相关数据。"""
        from api.db.services.task_service import queue_dataflow, queue_tasks
        from api.db.services.file2document_service import File2DocumentService

        doc["tenant_id"] = tenant_id
        doc_parser = doc.get("parser_id", ParserType.NAIVE)
        if doc_parser == ParserType.TABLE:
            kb_id = doc.get("kb_id")
            if not kb_id:
                return
            if kb_id not in kb_table_num_map:
                count = DocumentService.count_by_kb_id(kb_id=kb_id, keywords="", run_status=[TaskStatus.DONE], types=[])
                kb_table_num_map[kb_id] = count
                if kb_table_num_map[kb_id] <= 0:
                    KnowledgebaseService.delete_field_map(kb_id)
        if doc.get("pipeline_id", ""):
            queue_dataflow(tenant_id, flow_id=doc["pipeline_id"], task_id=get_uuid(), doc_id=doc["id"])
        else:
            bucket, name = File2DocumentService.get_storage_address(doc_id=doc["id"])
            queue_tasks(doc, bucket, name, 0)


def queue_raptor_o_graphrag_tasks(sample_doc, ty, priority, fake_doc_id="", doc_ids=None):
    """
    可以传入 `fake_doc_id`，以绕过知识库级别的任务限制。
    也可以额外指定 `doc_ids` 列表，用于限定哪些文档参与该任务。
    """
    if doc_ids is None:
        doc_ids = []
    assert ty in ["graphrag", "raptor", "mindmap", "artifact", "skill"], "type should be graphrag, raptor, mindmap, artifact or skill"

    chunking_config = DocumentService.get_chunking_config(sample_doc["id"])
    hasher = xxhash.xxh64()
    for field in sorted(chunking_config.keys()):
        hasher.update(str(chunking_config[field]).encode("utf-8"))

    def new_task():
        """处理new任务。"""
        return {
            "id": get_uuid(),
            "doc_id": fake_doc_id,
            "from_page": MAXIMUM_TASK_PAGE_NUMBER,
            "to_page": MAXIMUM_TASK_PAGE_NUMBER,
            "task_type": ty,
            "progress_msg": datetime.now().strftime("%H:%M:%S") + " created task " + ty,
            "begin_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    task = new_task()
    for field in ["doc_id", "from_page", "to_page"]:
        hasher.update(str(task.get(field, "")).encode("utf-8"))
    hasher.update(ty.encode("utf-8"))
    task["digest"] = hasher.hexdigest()
    bulk_insert_into_db(Task, [task], True)

    task["doc_ids"] = doc_ids
    DocumentService.begin2parse(task["doc_id"], keep_progress=True)
    assert REDIS_CONN.queue_product(settings.get_svr_queue_name(priority, ty), message=task), "Can't access Redis. Please check the Redis' status."
    return task["id"]


def queue_per_doc_raptor_task(doc, priority):
    """为单文档入队一个 RAPTOR 任务。

    这与 :func:`queue_raptor_o_graphrag_tasks` 不同：后者是知识库级任务，
    会把 ``GRAPH_RAPTOR_FAKE_DOC_ID`` 作为任务的 `doc_id`，从而把执行范围
    扩散到整个数据集。这里的任务 `doc_id` 是真实文档 ID，因此
    ``TaskHandler._run_raptor`` 只会处理当前文档的 chunks，生成的 RAPTOR
    摘要也只属于该文档。

    当普通切块流程收尾时，如果文档的 ``parser_config["raptor"]["use_raptor"]``
    为 true，就会自动触发这里。它不做跨任务去重；在一次切块任务执行过程里，
    该辅助函数最多只会被调用一次，这也是调用方唯一需要依赖的约束。
    """
    chunking_config = DocumentService.get_chunking_config(doc["id"])
    hasher = xxhash.xxh64()
    for field in sorted(chunking_config.keys()):
        hasher.update(str(chunking_config[field]).encode("utf-8"))

    task = {
        "id": get_uuid(),
        "doc_id": doc["id"],
        "from_page": MAXIMUM_TASK_PAGE_NUMBER,
        "to_page": MAXIMUM_TASK_PAGE_NUMBER,
        "task_type": "raptor",
        "progress_msg": datetime.now().strftime("%H:%M:%S") + " created task raptor",
        "begin_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    for field in ["doc_id", "from_page", "to_page"]:
        hasher.update(str(task[field]).encode("utf-8"))
    hasher.update(b"raptor")
    task["digest"] = hasher.hexdigest()
    bulk_insert_into_db(Task, [task], True)

    # Redis 消息里携带 ``doc_ids``，供下游消费者使用
    # （TaskHandler._run_raptor 会读取它）。这与 fake-doc
    # 路径的约定保持一致，因此无需为执行器单独特判。
    task["doc_ids"] = [doc["id"]]
    assert REDIS_CONN.queue_product(
        settings.get_svr_queue_name(priority, "raptor"),
        message=task,
    ), "Can't access Redis. Please check the Redis' status."
    return task["id"]


# 按优先级缓存真实排队任务积压量，缓存生命周期较短，避免
# 每轮逐文档进度同步时都为每个文档额外发起一次 COUNT 查询
# 。缓存以 priority 为键（None 表示“所有优先级”）。
_PENDING_TASK_COUNT_CACHE = {}
_PENDING_TASK_COUNT_TTL_SECONDS = 3.0


def get_pending_task_count(priority=None):
    """统计真正仍在等待处理的任务数。

    当任务尚未开始（`progress == 0`），且其所属文档既未取消也未失败时，
    就算作“仍在等待处理”。

    这里有意不要求文档必须处于 `RUNNING` 且 `progress` 位于 `[0, 1)`。
    原因是 graphrag/raptor/mindmap 这类特殊任务会通过
    ``begin2parse(keep_progress=True)`` 入队，而此时文档自身进度可能已经是 1。
    如果仍强依赖 `RUNNING/progress<1`，就会低估等待任务数，并在 Redis lag
    仍然非零时错误地把上限压成 0。

    这里会排除已取消文档（`run == CANCEL`）、失败文档（`progress < 0`），
    以及软删除（invalid）文档。

    当传入 ``priority`` 时，只统计该优先级下排队的任务，从而与对应优先级的
    Redis 队列保持一致。

    若无法得出计数，则返回 `None`，以便调用方回退到原始 Redis stream lag。
    """
    now = monotonic()
    cached = _PENDING_TASK_COUNT_CACHE.get(priority)
    if cached and cached.get("expire_at", 0.0) > now:
        return cached["value"]
    try:
        query = (
            Task.select(fn.COUNT(Task.id))
            .join(Document, on=(Task.doc_id == Document.id))
            .where((Task.progress == 0) & ((Document.run.is_null(True)) | (Document.run != TaskStatus.CANCEL.value)) & (Document.progress >= 0) & (Document.status == StatusEnum.VALID.value))
        )
        if priority is not None:
            query = query.where(Task.priority == priority)
        count = int(query.scalar() or 0)
    except Exception:
        logging.exception("get_pending_task_count failed")
        return None
    _PENDING_TASK_COUNT_CACHE[priority] = {"value": count, "expire_at": now + _PENDING_TASK_COUNT_TTL_SECONDS}
    return count


def get_queue_length(priority, suffix="common"):
    """返回处理队列前方还有多少任务。

    Redis stream consumer-group 的 ``lag`` 会统计所有尚未投递给 task executor
    的消息，其中也包括那些已经被取消 / 停止的任务消息。这些消息只有在某个
    executor 恰好读到它们之后才会不再计数，因此用户停止解析后，lag 可能长时间
    虚高，让界面看起来像一直卡在
    “前方还有 N 个任务排队中...”。

    为了让这个数字更可信，这里会用数据库中“真正还在等待”的任务数去限制原始 lag。
    一旦任务被取消或完成，结果就会自行恢复正常。
    """
    group_info = REDIS_CONN.queue_info(settings.get_svr_queue_name(priority, suffix), SVR_CONSUMER_GROUP_NAME)
    lag = int(group_info.get("lag", 0) or 0) if group_info else 0

    # 如果 Redis 中没有排队消息，则无论数据库里积压多少，结果都应为 0，因此
    # 这里直接短路返回，避免每次进度同步都做 COUNT/JOIN。
    if lag <= 0:
        return 0

    pending = get_pending_task_count(priority)
    if pending is None:
        return lag
    return min(lag, pending)
