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
文档元数据索引（api/db/services/doc_metadata_service.py）
================================================================================

【这个文件是干什么的？】
  文档级 metadata 在向量库中的索引读写与过滤。

【在 RAGFlow 中的位置】
  api/db/services/ 业务数据访问层。

【主要被谁调用？】
  document 列表筛选、检索过滤

【阅读建议】
  DocMetadataService
================================================================================
"""


"""
文档元数据服务。

负责在 ES/Infinity 中存储与管理文档级元数据。
这是文档元数据唯一的事实来源，MySQL 中的 meta_fields 列已移除。
"""

import json
import logging
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional

from api.db.db_models import DB, Document
from common import settings
from common.metadata_utils import dedupe_list
from api.db.db_models import Knowledgebase
from common.doc_store.doc_store_base import OrderByExpr


def _es_response_total(response: Any) -> Optional[int]:
    """从 ES 搜索响应中提取精确的命中总数。

    当字段缺失或结构不符合预期时返回 ``None``；调用方应将其视为
    “无法确认”，而不是“没有超限”。
    """
    if not isinstance(response, dict):
        try:
            response = dict(response)
        except Exception:
            return None
    hits = response.get("hits")
    if not isinstance(hits, dict):
        return None
    total = hits.get("total")
    if isinstance(total, dict):
        value = total.get("value")
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
    elif isinstance(total, int):
        # 兼容旧格式：某些客户端会直接返回计数值。
        return total
    return None


class DocMetadataService:
    """文档级 metadata 在向量库中的索引读写。"""

    """在 ES/Infinity 中管理文档元数据的服务。"""

    @staticmethod
    def _get_doc_meta_index_name(tenant_id: str) -> str:
        """
        获取文档元数据索引名称。

        参数：
            tenant_id: 租户 ID

        返回：
            文档元数据索引名称
        """
        return f"ragflow_doc_meta_{tenant_id}"

    @staticmethod
    def _extract_metadata(flat_meta: Dict) -> Dict:
        """
        从 ES/Infinity 文档格式中提取元数据。

        参数：
            flat_meta: 来自 ES/Infinity、带有 meta_fields 字段的原始文档

        返回：
            简化后的元数据字典
        """
        if not flat_meta or not isinstance(flat_meta, dict):
            return {}

        meta_fields = flat_meta.get("meta_fields")
        if not meta_fields:
            return {}

        # 如有需要，解析 JSON 字符串
        if isinstance(meta_fields, str):
            import json

            try:
                return json.loads(meta_fields)
            except json.JSONDecodeError:
                return {}

        # 已经是字典，直接返回
        if isinstance(meta_fields, dict):
            return meta_fields

        return {}

    @staticmethod
    def _extract_doc_id(doc: Dict, hit: Dict = None) -> str:
        """
        从多种格式中提取文档 ID。

        参数：
            doc: 文档字典（来自 DataFrame 或列表格式）
            hit: 命中字典（来自带 _id 字段的 ES 格式）

        返回：
            文档 ID，若不存在则返回空字符串
        """
        if hit:
            # ES 格式：文档内容在 _source 中，ID 在 _id 中
            return hit.get("_id", "")
        # DataFrame 或列表格式：检查多个可能的字段
        return doc.get("doc_id") or doc.get("_id") or doc.get("id", "")

    @classmethod
    def _iter_search_results(cls, results):
        """
        遍历多种格式的搜索结果（DataFrame、ES、OceanBase、list）。

        生成：
            每个文档对应的 (doc_id, doc_dict) 元组

        参数：
            results: 任意格式的 ES/Infinity/OceanBase 搜索结果
        """
        # 处理 Infinity 返回的元组：(DataFrame, int)
        # 先检查这一分支，因为 pandas DataFrame 也实现了 __getitem__
        if isinstance(results, tuple) and len(results) == 2:
            results = results[0]  # 从元组中取出 DataFrame

        # 检查结果是否为 pandas DataFrame（来自 Infinity）
        if hasattr(results, "iterrows"):
            # 处理 pandas DataFrame，使用 iterrows() 遍历各行
            for _, row in results.iterrows():
                doc = dict(row)  # 将 Series 转为 dict
                doc_id = cls._extract_doc_id(doc)
                if doc_id:
                    yield doc_id, doc

        # 检查是否为 ES 格式（带有 'hits' 键）
        # 注意：ES 返回的 ObjectApiResponse 类似 dict，但不满足 isinstance(dict)
        elif hasattr(results, "get") and "hits" in results:
            # ES 格式：{"hits": {"hits": [{"_source": {...}, "_id": "..."}]}}
            hits = results.get("hits", {}).get("hits", [])
            for hit in hits:
                doc = hit.get("_source", {})
                doc_id = cls._extract_doc_id(doc, hit)
                if doc_id:
                    yield doc_id, doc

        # 处理由 dict 组成的列表或其他格式
        elif isinstance(results, list):
            for res in results:
                if isinstance(res, dict):
                    docs = [res]
                else:
                    docs = res

                for doc in docs:
                    doc_id = cls._extract_doc_id(doc)
                    if doc_id:
                        yield doc_id, doc

        # 检查是否为 OceanBase SearchResult 格式
        elif hasattr(results, "chunks") and hasattr(results, "total"):
            # OceanBase 格式：SearchResult(total=int, chunks=[{...}, {...}])
            for doc in results.chunks:
                doc_id = cls._extract_doc_id(doc)
                if doc_id:
                    yield doc_id, doc

    @classmethod
    def _search_metadata(cls, kb_id: str, condition: Dict = None):
        """
        元数据查询的通用搜索逻辑。
        内部使用分页从索引中拉取数据。

        参数：
            kb_id: 知识库 ID
            condition: 可选搜索条件（默认是 {"kb_id": kb_id}）

        返回：
            来自 ES/Infinity 的搜索结果；若索引不存在则返回空列表
        """
        kb = Knowledgebase.get_by_id(kb_id)
        if not kb:
            return []

        tenant_id = kb.tenant_id
        index_name = cls._get_doc_meta_index_name(tenant_id)

        # 检查元数据索引是否存在，不存在则创建
        if not settings.docStoreConn.index_exist(index_name, ""):
            logging.debug(f"Metadata index {index_name} does not exist, creating it")
            result = settings.docStoreConn.create_doc_meta_idx(index_name)
            if result is False:
                logging.error(f"Failed to create metadata index {index_name}")
                return []
            logging.debug(f"Successfully created metadata index {index_name}")

        if condition is None:
            condition = {"kb_id": kb_id}

        # 对 ES 增加按 id 排序，便于大数据量场景使用 search_after
        order_by = OrderByExpr()
        if not settings.DOC_ENGINE_INFINITY:
            order_by.asc("id")

        page_size = 1000
        all_results = []
        page = 0

        while True:
            results = settings.docStoreConn.search(
                select_fields=["*"],
                highlight_fields=[],
                condition=condition,
                match_expressions=[],
                order_by=order_by,
                offset=page * page_size,
                limit=page_size,
                index_names=index_name,
                knowledgebase_ids=[kb_id],
            )

            # 处理不同的结果格式
            if results is None:
                break

            # 从结果中提取文档
            page_docs = []
            total_count = None  # Infinity 用它判断是否还有更多结果

            # 先检查 Infinity 格式的 (DataFrame, total) 元组
            if isinstance(results, tuple) and len(results) == 2:
                df, total_count = results
                if hasattr(df, "iterrows"):
                    # 来自 Infinity 的 Pandas DataFrame
                    page_docs = df.to_dict("records")
                else:
                    page_docs = list(df) if df else []
            # 检查是否为 ES 格式（带 'hits' 键的 dict）
            elif hasattr(results, "get") and "hits" in results:
                hits_obj = results.get("hits", {})
                hits = hits_obj.get("hits", [])
                page_docs = []
                for hit in hits:
                    doc = hit.get("_source", {})
                    doc["id"] = hit.get("_id", "")  # 将 _id 补成 'id'，便于 _extract_doc_id 正常工作
                    page_docs.append(doc)
                # 从 ES 响应中提取总数
                total_hits = hits_obj.get("total", {})
                if isinstance(total_hits, dict):
                    total_count = total_hits.get("value", len(page_docs))
                else:
                    total_count = total_hits if total_hits else len(page_docs)
            # 处理列表或可迭代结果
            elif hasattr(results, "__iter__") and not isinstance(results, dict):
                page_docs = list(results)
            else:
                page_docs = []

            if not page_docs:
                break

            all_results.extend(page_docs)
            page += 1

            # 判断是否还有更多结果需要继续拉取
            # 对 Infinity：若 total_count 可用则使用它
            if total_count is not None:
                if len(all_results) >= total_count:
                    break
            else:
                # 对 ES 或其他引擎：若本页少于 page_size，则说明已拉取完
                if len(page_docs) < page_size:
                    break

        logging.debug(f"[_search_metadata] Retrieved {len(all_results)} total results for kb_id: {kb_id}")
        return all_results

    @classmethod
    def _split_combined_values(cls, meta_fields: Dict) -> Dict:
        """
        对元数据做后处理，按常见分隔符拆分合并值。

        例如："关羽、孙权、张辽" -> ["关羽", "孙权", "张辽"]
        这用于修正 LLM 抽取时把多个值合并成一个字符串的情况，
        并在拆分后去重。

        参数：
            meta_fields: 元数据字典

        返回：
            拆分处理后的元数据
        """
        if not meta_fields or not isinstance(meta_fields, dict):
            return meta_fields

        processed = {}
        for key, value in meta_fields.items():
            if isinstance(value, list):
                # 处理列表中的每个元素
                new_values = []
                for item in value:
                    if isinstance(item, str):
                        # 按常见分隔符拆分：顿号（、）、逗号（,）、竖线（|）、分号（;）和中文分号（；）
                        # 同时处理混合分隔符与空白字符
                        split_items = re.split(r"[、,，;；|]+", item.strip())
                        # 去掉首尾空白并过滤空字符串
                        split_items = [s.strip() for s in split_items if s.strip()]
                        if split_items:
                            new_values.extend(split_items)
                        else:
                            # 如果没有发生拆分，则保留原值
                            new_values.append(item)
                    else:
                        new_values.append(item)
                # 去重并保持原始顺序。
                # 使用基于字符串的去重方式，以支持不可哈希值（如字典项）。
                processed[key] = dedupe_list(new_values)
            else:
                processed[key] = value

        if processed != meta_fields:
            logging.debug(f"[METADATA SPLIT] Split combined values: {meta_fields} -> {processed}")
        return processed

    @classmethod
    @DB.connection_context()
    def insert_document_metadata(cls, doc_id: str, meta_fields: Dict) -> bool:
        """
        将文档元数据写入 ES/Infinity。

        参数：
            doc_id: 文档 ID
            meta_fields: 元数据字典

        返回：
            成功返回 True，否则返回 False
        """
        try:
            # 获取带 tenant_id 的文档（需要关联 Knowledgebase）
            doc_query = Document.select(Document, Knowledgebase.tenant_id).join(Knowledgebase, on=(Knowledgebase.id == Document.kb_id)).where(Document.id == doc_id)

            doc = doc_query.first()
            if not doc:
                logging.warning(f"Document {doc_id} not found for metadata insertion")
                return False

            # 提取文档字段
            doc_obj = doc  # 这是 Document 对象
            tenant_id = doc.knowledgebase.tenant_id  # 从关联出来的 Knowledgebase 中获取 tenant_id
            kb_id = doc_obj.kb_id

            # 组装元数据文档
            doc_meta = {
                "id": doc_obj.id,
                "kb_id": kb_id,
            }

            # 将元数据以 JSON 对象形式存入 meta_fields 字段（与 MySQL 结构一致）
            if meta_fields:
                # 后处理：按常见分隔符拆分合并值
                meta_fields = cls._split_combined_values(meta_fields)
                doc_meta["meta_fields"] = meta_fields
            else:
                doc_meta["meta_fields"] = {}

            # 确保索引/表存在（ES 和 Infinity 都按租户隔离）
            index_name = cls._get_doc_meta_index_name(tenant_id)

            # 检查表是否存在
            table_exists = settings.docStoreConn.index_exist(index_name, kb_id)
            logging.debug(f"Metadata table exists check: {index_name} -> {table_exists}")

            # 若不存在则创建索引
            if not table_exists:
                logging.debug(f"Creating metadata table: {index_name}")
                # ES 和 Infinity 现在都使用按租户划分的元数据表
                result = settings.docStoreConn.create_doc_meta_idx(index_name)
                logging.debug(f"Table creation result: {result}")
                if result is False:
                    logging.error(f"Failed to create metadata table {index_name}")
                    return False
            else:
                logging.debug(f"Metadata table already exists: {index_name}")

            # 写入 ES/Infinity
            result = settings.docStoreConn.insert([doc_meta], index_name, kb_id)

            if result:
                logging.error(f"Failed to insert metadata for document {doc_id}: {result}")
                return False
            # 强制刷新，使元数据能被立即检索到。
            # Elasticsearch 和 OpenSearch 后端都暴露了 refresh_idx；
            # Infinity 不需要手动刷新。
            if not settings.DOC_ENGINE_INFINITY:
                refresh_idx = getattr(settings.docStoreConn, "refresh_idx", None)
                if callable(refresh_idx):
                    if refresh_idx(index_name):
                        logging.debug(f"Refreshed metadata index: {index_name}")
                    else:
                        # 刷新失败会导致刚插入的元数据
                        # 在后续读取中不可见；记录出来便于运维排查
                        # 把“读到旧数据”的投诉与具体原因关联起来。
                        logging.warning(f"Failed to refresh metadata index {index_name} on backend {type(settings.docStoreConn).__name__}; metadata may not be immediately searchable")
                else:
                    logging.debug(f"Backend {type(settings.docStoreConn).__name__} has no refresh_idx; skipping")

            logging.debug(f"Successfully inserted metadata for document {doc_id}")
            return True

        except Exception as e:
            logging.error(f"Error inserting metadata for document {doc_id}: {e}")
            return False

    @classmethod
    @DB.connection_context()
    def update_document_metadata(cls, doc_id: str, meta_fields: Dict) -> bool:
        """
        在 ES/Infinity 中更新文档元数据。

        对 Elasticsearch：使用局部更新，直接更新 `meta_fields` 字段。
        对 Infinity：回退为 delete+insert（Infinity 对局部更新支持较弱）。

        参数：
            doc_id: 文档 ID
            meta_fields: 元数据字典

        返回：
            成功返回 True，否则返回 False
        """
        try:
            # 获取包含 tenant_id 的文档
            doc_query = Document.select(Document, Knowledgebase.tenant_id).join(Knowledgebase, on=(Knowledgebase.id == Document.kb_id)).where(Document.id == doc_id)

            doc = doc_query.first()
            if not doc:
                logging.warning(f"Document {doc_id} not found for metadata update")
                return False

            # 提取字段
            doc_obj = doc
            tenant_id = doc.knowledgebase.tenant_id
            kb_id = doc_obj.kb_id
            index_name = cls._get_doc_meta_index_name(tenant_id)

            # 后处理：拆分组合值
            processed_meta = cls._split_combined_values(meta_fields)

            logging.debug(f"[update_document_metadata] Updating doc_id: {doc_id}, kb_id: {kb_id}, meta_fields: {processed_meta}")

            # 对 Elasticsearch，使用更高效的局部更新
            if not settings.DOC_ENGINE_INFINITY and not settings.DOC_ENGINE_OCEANBASE:
                # 先检查索引是否存在
                index_exists = settings.docStoreConn.index_exist(index_name, "")
                if not index_exists:
                    # 索引不存在：先创建，再直接插入
                    logging.debug(f"[update_document_metadata] Index {index_name} does not exist, creating and inserting")
                    result = settings.docStoreConn.create_doc_meta_idx(index_name)
                    if result is False:
                        logging.error(f"Failed to create metadata index {index_name}")
                        return False
                    return cls.insert_document_metadata(doc_id, processed_meta)

                # 索引已存在：继续检查文档是否存在
                try:
                    doc_exists = settings.docStoreConn.get(doc_id, index_name, [kb_id])
                    if doc_exists:
                        # 文档已存在：整体替换 meta_fields。
                        # 若使用带 `doc` 的 update，会对 meta_fields 做深度合并
                        # 导致本应删除的旧键被保留，因此这里委托给后端
                        # 提供的脚本赋值逻辑，以保证完整覆盖。
                        replace_meta_fields = getattr(settings.docStoreConn, "replace_meta_fields", None)
                        if callable(replace_meta_fields) and replace_meta_fields(index_name, doc_id, processed_meta):
                            logging.debug(f"Successfully updated metadata for document {doc_id} via {type(settings.docStoreConn).__name__}.replace_meta_fields")
                            return True
                        logging.warning(f"replace_meta_fields unavailable or failed on backend {type(settings.docStoreConn).__name__}; falling back to delete+insert")
                        # 与下面 Infinity 的回退逻辑保持一致；若脚本替换失败，
                        # 仍要保证完整覆盖语义，而不是
                        # 误落入“文档不存在”的处理分支。
                        cls.delete_document_metadata(doc_id, kb_id, tenant_id)
                        return cls.insert_document_metadata(doc_id, processed_meta)
                except Exception as e:
                    logging.debug(f"Document {doc_id} not found in index, will insert: {e}")

                # 文档不存在：插入新记录
                logging.debug(f"[update_document_metadata] Document {doc_id} not found, inserting new")
                return cls.insert_document_metadata(doc_id, processed_meta)

            # 对 Infinity 或作为兜底方案：使用 delete+insert
            logging.debug(f"[update_document_metadata] Using delete+insert method for doc_id: {doc_id}")
            cls.delete_document_metadata(doc_id, kb_id, tenant_id)
            return cls.insert_document_metadata(doc_id, processed_meta)

        except Exception as e:
            logging.error(f"Error updating metadata for document {doc_id}: {e}")
            return False

    @classmethod
    @DB.connection_context()
    def delete_document_metadata(cls, doc_id: str, kb_id: str, tenant_id: str = None) -> bool:
        """
        从 ES/Infinity 删除文档元数据。
        若元数据表在删除后为空，也会高效地将其删除。
        如果该文档在表中没有元数据，则这是一次空操作。

        参数：
            doc_id: 文档 ID
            kb_id: 知识库 ID
            tenant_id: 租户 ID；若未提供，则从 kb_id 反查

        返回：
            成功返回 True（包括本就无元数据可删的情况），否则返回 False
        """
        try:
            logging.debug(f"[METADATA DELETE] Starting metadata deletion for document: {doc_id}")

            # 如果未提供 tenant_id，则从 kb_id 反查
            if tenant_id is None:
                kb = Knowledgebase.get_or_none(Knowledgebase.id == kb_id)
                if not kb:
                    logging.warning(f"Knowledgebase {kb_id} not found for metadata deletion")
                    return False
                tenant_id = kb.tenant_id

            index_name = cls._get_doc_meta_index_name(tenant_id)
            logging.debug(f"[delete_document_metadata] Deleting doc_id: {doc_id}, kb_id: {kb_id}, index: {index_name}")

            # 删除前先检查元数据表是否存在
            # 这是关键优化：没有表就没有元数据，也就无需删除
            if not settings.docStoreConn.index_exist(index_name, ""):
                logging.debug(f"Metadata table {index_name} does not exist, skipping metadata deletion for document {doc_id}")
                return True  # 没有元数据可删也视为成功

            # 删除前先尝试读取元数据，确认其确实存在
            # 这比直接删除不存在的记录更高效
            try:
                existing_metadata = settings.docStoreConn.get(
                    doc_id,
                    index_name,
                    [""],  # 元数据表使用空列表
                )
                logging.debug(f"[METADATA DELETE] Get result: {existing_metadata is not None}")
                if not existing_metadata:
                    logging.debug(f"[METADATA DELETE] Document {doc_id} has no metadata in table, skipping deletion")
                    return True  # No metadata to delete is success
            except Exception as e:
                # 如果 get 失败，可能只是元数据表里没有该文档，这没关系
                logging.error(f"[METADATA DELETE] Get failed: {e}")
                # 如有需要，继续执行检查/删表逻辑

            # 从 ES/Infinity 删除（仅在元数据存在时执行）
            # 对元数据表，删除时仍传入 kb_id
            # delete() 会识别这是元数据表，并跳过 kb_id 过滤
            logging.debug(f"[METADATA DELETE] Deleting metadata with condition: {{'id': '{doc_id}'}}")
            deleted_count = settings.docStoreConn.delete(
                {"id": doc_id},
                index_name,
                kb_id,  # 传入真实 kb_id（delete() 会正确处理元数据表）
            )
            logging.debug(f"[METADATA DELETE] Deleted count: {deleted_count}")
            return True

        except Exception as e:
            logging.error(f"Error deleting metadata for document {doc_id}: {e}")
            return False

    @classmethod
    def _drop_empty_metadata_table(cls, index_name: str, tenant_id: str) -> None:
        """
        检查元数据表是否为空；若为空则将其删除。
        这里使用优化后的 count 查询，而不是全量搜索。
        这样可以避免空元数据表不断堆积。

        参数：
            index_name: 元数据表/索引名称
            tenant_id: 租户 ID
        """
        try:
            logging.debug(f"[DROP EMPTY TABLE] Starting empty table check for: {index_name}")

            # 先检查表是否存在（低成本操作）
            if not settings.docStoreConn.index_exist(index_name, ""):
                logging.debug(f"[DROP EMPTY TABLE] Metadata table {index_name} does not exist, skipping")
                return

            logging.debug(f"[DROP EMPTY TABLE] Table {index_name} exists, checking if empty...")

            # 若后端提供原生 count 能力（ES + OS），优先使用。
            # 无需额外 refresh，因为删除操作本身已经使用了 refresh=True。
            # 该调用放在 try/except 内，这样未来若某个后端
            # 的 count_idx 抛异常（而不是返回 -1 哨兵值），
            # 仍会回退到基于 search 的空表检查。
            count_idx = getattr(settings.docStoreConn, "count_idx", None)
            try:
                count_value = count_idx(index_name) if callable(count_idx) else -1
                if count_value < 0:
                    raise RuntimeError("native count_idx unavailable or failed")
                logging.debug(f"[DROP EMPTY TABLE] count_idx API result: {count_value} documents")
                is_empty = count_value == 0
            except Exception as e:
                logging.warning(f"[DROP EMPTY TABLE] Count API failed, falling back to search: {e}")
                # 如果 count 失败，则回退到 search
                results = settings.docStoreConn.search(
                    select_fields=["id"],
                    highlight_fields=[],
                    condition={},
                    match_expressions=[],
                    order_by=OrderByExpr(),
                    offset=0,
                    limit=1,  # 只需 1 条结果即可判断表是否非空
                    index_names=index_name,
                    knowledgebase_ids=[""],  # 元数据表不按 KB 过滤
                )

                logging.debug(f"[DROP EMPTY TABLE] Search results type: {type(results)}, results: {results}")

                # 根据返回类型判断是否为空（仅用于 search 回退路径）
                if isinstance(results, tuple) and len(results) == 2:
                    # Infinity 返回 (DataFrame, int)
                    df, total = results
                    logging.debug(f"[DROP EMPTY TABLE] Infinity format - total: {total}, df length: {len(df) if hasattr(df, '__len__') else 'N/A'}")
                    is_empty = total == 0 or (hasattr(df, "__len__") and len(df) == 0)
                elif hasattr(results, "get") and "hits" in results:
                    # ES 格式：必须在 hasattr(results, '__len__') 之前先判断
                    # 因为 ES 响应对象同样实现了 __len__
                    total = results.get("hits", {}).get("total", {})
                    hits = results.get("hits", {}).get("hits", [])

                    # ES 7.x+：total 是类似 {'value': 0, 'relation': 'eq'} 的字典
                    # ES 6.x：total 是整数
                    if isinstance(total, dict):
                        total_count = total.get("value", 0)
                    else:
                        total_count = total

                    logging.debug(f"[DROP EMPTY TABLE] ES format - total: {total_count}, hits count: {len(hits)}")
                    is_empty = total_count == 0 or len(hits) == 0
                elif hasattr(results, "__len__"):
                    # DataFrame 或 list（需放在 ES 格式判断之后）
                    result_len = len(results)
                    logging.debug(f"[DROP EMPTY TABLE] List/DataFrame format - length: {result_len}")
                    is_empty = result_len == 0
                else:
                    logging.warning(f"[DROP EMPTY TABLE] Unknown result format: {type(results)}")
                    is_empty = False

            if is_empty:
                logging.debug(f"[DROP EMPTY TABLE] Metadata table {index_name} is empty, dropping it")
                drop_result = settings.docStoreConn.delete_idx(index_name, "")
                logging.debug(f"[DROP EMPTY TABLE] Drop result: {drop_result}")
            else:
                logging.debug(f"[DROP EMPTY TABLE] Metadata table {index_name} still has documents, keeping it")

        except Exception as e:
            # 记录日志但不视为失败，因为元数据删除本身已经成功
            logging.error(f"[DROP EMPTY TABLE] Failed to check/drop empty metadata table {index_name}: {e}")

    @classmethod
    @DB.connection_context()
    def get_document_metadata(cls, doc_id: str) -> Dict:
        """
        从 ES/Infinity 获取文档元数据。

        参数：
            doc_id: 文档 ID

        返回：
            文档元数据字典；若不存在则返回空字典
        """
        try:
            # 获取包含 tenant_id 的文档
            doc_query = Document.select(Document, Knowledgebase.tenant_id).join(Knowledgebase, on=(Knowledgebase.id == Document.kb_id)).where(Document.id == doc_id)

            doc = doc_query.first()
            if not doc:
                logging.warning(f"Document {doc_id} not found")
                return {}

            # 提取字段
            doc_obj = doc
            tenant_id = doc.knowledgebase.tenant_id
            kb_id = doc_obj.kb_id
            index_name = cls._get_doc_meta_index_name(tenant_id)

            # 尝试从 ES/Infinity 获取元数据
            metadata_doc = settings.docStoreConn.get(doc_id, index_name, [kb_id])

            if metadata_doc:
                # 提取并展开扁平化元数据
                return cls._extract_metadata(metadata_doc)

            return {}

        except Exception as e:
            logging.error(f"Error getting metadata for document {doc_id}: {e}")
            return {}

    @classmethod
    @DB.connection_context()
    def get_flatted_meta_by_kbs(cls, kb_ids: List[str]) -> Dict:
        """
        获取知识库中文档的扁平化元数据。

        - 尽量解析字符串形式的 JSON `meta_fields`，并跳过非字典值或无法解析的值。
        - 会把列表值展开成单个条目。
          例如：`{"tags": ["foo", "bar"], "author": "alice"}` ->
          `meta["tags"]["foo"] = [doc_id]`、`meta["tags"]["bar"] = [doc_id]`、
          `meta["author"]["alice"] = [doc_id]`
        - 适用于 `metadata_condition` 过滤，以及必须严格遵守列表语义的场景。

        参数：
            kb_ids: 知识库 ID 列表

        返回：
            格式为 `{field_name: {value: [doc_ids]}}` 的元数据字典
        """
        try:
            # 从第一个 KB 中获取 tenant_id
            kb = Knowledgebase.get_by_id(kb_ids[0])
            if not kb:
                return {}

            tenant_id = kb.tenant_id
            index_name = cls._get_doc_meta_index_name(tenant_id)

            condition = {"kb_id": kb_ids}
            order_by = OrderByExpr()
            if not settings.DOC_ENGINE_INFINITY:
                order_by.asc("id")

            # 使用分页以支持文档数超过 10,000 的数据集。
            page_size = 1000
            offset = 0
            all_results = []
            while True:
                batch = settings.docStoreConn.search(
                    select_fields=["*"],
                    highlight_fields=[],
                    condition=condition,
                    match_expressions=[],
                    order_by=order_by,
                    offset=offset,
                    limit=page_size,
                    index_names=index_name,
                    knowledgebase_ids=kb_ids,
                )
                batch_docs = list(cls._iter_search_results(batch))
                if not batch_docs:
                    break
                all_results.extend(batch_docs)
                logging.debug(
                    "[get_flatted_meta_by_kbs] offset=%d batch=%d total=%d kb_ids=%s",
                    offset,
                    len(batch_docs),
                    len(all_results),
                    kb_ids,
                )
                if len(batch_docs) < page_size:
                    break
                offset += page_size

            # 对所有拉取结果聚合元数据
            meta = {}
            for doc_id, doc in all_results:
                doc_meta = cls._extract_metadata(doc)

                for k, v in doc_meta.items():
                    if k not in meta:
                        meta[k] = {}

                    values = v if isinstance(v, list) else [v]
                    for vv in values:
                        if vv is None:
                            continue
                        sv = str(vv)
                        if sv not in meta[k]:
                            meta[k][sv] = []
                        meta[k][sv].append(doc_id)

            doc_count = len(all_results)
            if doc_count >= 100000:
                logging.warning(
                    "[get_flatted_meta_by_kbs] Large result set: %d documents for KBs %s. Consider performance impact.",
                    doc_count,
                    kb_ids,
                )

            logging.debug("[get_flatted_meta_by_kbs] KBs: %s, Retrieved %d documents, metadata: %s", kb_ids, doc_count, meta)
            return meta

        except Exception as e:
            logging.error("Error getting flattened metadata for KBs %s: %s", kb_ids, e)
            return {}

    @classmethod
    def filter_doc_ids_by_meta_pushdown(
        cls,
        kb_ids: List[str],
        filters: List[Dict],
        logic: str = "and",
        limit: int = 10000,
    ) -> Optional[List[str]]:
        """直接在 ES 或 Infinity 上执行元数据过滤，并返回匹配的文档 ID。

        返回 `None` 表示“下推不可行，请退回到内存中的 `meta_filter` 逻辑”。
        返回 `None` 的常见原因包括：

        - `kb_ids` 或 `filters` 为空
        - 用户过滤条件中有一项无法表示成 ES DSL 或 Infinity SQL
        - 请求执行本身失败（例如网络、mapping 或索引缺失问题）

        成功时返回去重且有序的文档 ID 列表。调用方可以把该结果与
        自己已有的基础 `doc_ids` 做并集或交集，而不必整表拉取元数据。
        """
        if not kb_ids or not filters:
            logging.debug("Metadata filter skipped: empty kb_ids or filters")
            return None

        try:
            kb = Knowledgebase.get_by_id(kb_ids[0])
        except Exception as e:
            logging.warning(f"Metadata filter cannot resolve tenant for kb {kb_ids[0]}: {e}")
            return None
        if not kb:
            return None

        tenant_id = kb.tenant_id
        index_name = cls._get_doc_meta_index_name(tenant_id)

        if not settings.docStoreConn.index_exist(index_name, ""):
            return []

        if settings.DOC_ENGINE_INFINITY:
            return cls._filter_doc_ids_by_metadata_infinity(index_name, kb_ids, filters, logic)
        else:
            return cls._filter_doc_ids_by_metadata_es(index_name, kb_ids, filters, logic, limit)

    @classmethod
    def _filter_doc_ids_by_metadata_es(
        cls,
        index_name: str,
        kb_ids: List[str],
        filters: List[Dict],
        logic: str,
        limit: int,
    ) -> Optional[List[str]]:
        """元数据过滤的 ES 下推路径。"""
        from common.metadata_es_filter import (
            UnsupportedMetaFilter,
            build_meta_filter_query,
            extract_doc_ids,
            is_pushdown_supported,
        )

        es_client = getattr(settings.docStoreConn, "es", None)
        if es_client is None:
            return None

        if not is_pushdown_supported(filters):
            return None

        try:
            query_body = build_meta_filter_query(filters, logic, kb_ids)
        except UnsupportedMetaFilter as e:
            logging.error(f"ES build query failed: {e.reason}, filters={filters}")
            return None

        request_body = {
            **query_body,
            "size": limit,
            "_source": ["id"],
            # 让 hits.total.value 返回精确值。否则 ES 会把跟踪总数
            # 截断到 10,000，并把 relation 标成 "gte"，
            # 这样结果溢出时会悄悄漏检。
            "track_total_hits": True,
        }

        try:
            response = es_client.search(index=index_name, body=request_body)
        except Exception as e:
            logging.error(f"ES metadata filter failed for {index_name}: {e}")
            return None

        doc_ids = extract_doc_ids(response if isinstance(response, dict) else dict(response))
        seen: set[str] = set()
        unique: List[str] = []
        for did in doc_ids:
            if did in seen:
                continue
            seen.add(did)
            unique.append(did)

        if len(unique) >= limit:
            logging.warning(f"ES metadata filter hit limit {limit} for KBs {kb_ids}")

        # 检测静默截断：下推只是加速路径，不是事实来源。
        # 当匹配结果超过 `limit` 时，这里拿到的切片必然只是
        # 全量结果的真子集；而调用方会把任何非 None 的结果
        # 当成最终结论。此时应显式退回到内存版 `meta_filter`
        #（虽然在超大结果集上更慢，但结果正确），避免静默丢文档。
        total = _es_response_total(response)
        if total is not None and total > limit:
            logging.warning(f"ES metadata filter result exceeds push-down cap, falling back to in-memory: total={total}, cap={limit}, kb_ids={kb_ids}")
            return None

        logging.debug(f"ES metadata filter returned {len(unique)} matches for KBs {kb_ids}")
        return unique

    @classmethod
    def _filter_doc_ids_by_metadata_infinity(
        cls,
        index_name: str,
        kb_ids: List[str],
        filters: List[Dict],
        logic: str,
    ) -> Optional[List[str]]:
        """元数据过滤的 Infinity 下推路径。"""
        from common.metadata_infinity_filter import (
            build_infinity_filter,
            extract_doc_ids,
            is_pushdown_supported,
        )

        if not is_pushdown_supported(filters):
            return None

        try:
            sql_filter = build_infinity_filter(filters, logic)
            escaped_kb_ids = [k.replace("'", "''") for k in kb_ids]
            kb_filter = "kb_id IN (" + ", ".join([f"'{k}'" for k in escaped_kb_ids]) + ")"
            where_clause = f"{kb_filter} AND {sql_filter}"
            logging.debug(f"Infinity metadata filter: {where_clause}")

            inf_conn = settings.docStoreConn.connPool.get_conn()
            try:
                db_instance = inf_conn.get_database(settings.docStoreConn.dbName)
                table_instance = db_instance.get_table(index_name)
                df, _ = table_instance.output(["id"]).filter(where_clause).to_df()
                doc_ids = extract_doc_ids(df)
                logging.debug(f"Infinity metadata filter returned {len(doc_ids)} doc IDs for kb_ids={kb_ids}, logic={logic}")
                return doc_ids
            finally:
                settings.docStoreConn.connPool.release_conn(inf_conn)
        except Exception:
            logging.warning("Metadata filter push-down failed; falling back to in-memory filter", exc_info=True)
            return None

    @classmethod
    def get_metadata_keys_by_kbs(cls, kb_ids: List[str]) -> List[str]:
        """
        获取多个知识库中的唯一元数据字段名。

        参数：
            kb_ids: 知识库 ID 列表

        返回：
            排序后的唯一元数据字段名列表
        """
        if not kb_ids:
            return []

        logging.debug(f"get_metadata_keys_by_kbs start: n_kbs={len(kb_ids)}")
        keys: set[str] = set()
        try:
            for kb_id in kb_ids:
                results = cls._search_metadata(kb_id, condition={"kb_id": kb_id})
                for _doc_id, doc in cls._iter_search_results(results):
                    doc_meta = cls._extract_metadata(doc)
                    if not isinstance(doc_meta, dict):
                        continue
                    keys.update(str(k) for k in doc_meta.keys())
            logging.debug(f"get_metadata_keys_by_kbs end: n_keys={len(keys)}, kb_ids={kb_ids}")
            return sorted(keys)
        except Exception as e:
            logging.error(f"Error getting metadata keys for KBs {kb_ids}: {e}")
            return []

    @classmethod
    def get_metadata_for_documents(cls, doc_ids: Optional[List[str]], kb_id: str) -> Dict[str, Dict]:
        """
        获取指定文档的元数据字段。

        返回 `doc_id -> meta_fields` 的映射。

        参数：
            doc_ids: 文档 ID 列表；若为 `None`，则获取该知识库下所有带元数据的文档
            kb_id: 知识库 ID

        返回：
            `doc_id` 到 `meta_fields` 字典的映射
        """
        try:
            condition = {"kb_id": kb_id}
            if doc_ids:
                condition["id"] = doc_ids
            results = cls._search_metadata(kb_id, condition=condition)
            if not results:
                return {}

            # 构建映射：doc_id -> meta_fields
            meta_mapping = {}

            # 使用辅助函数遍历结果
            for doc_id, doc in cls._iter_search_results(results):
                # 提取元数据（同时兼容 JSON 字符串与 dict）
                doc_meta = cls._extract_metadata(doc)
                if doc_meta:
                    meta_mapping[doc_id] = doc_meta

            logging.debug(f"[get_metadata_for_documents] Found metadata for {len(meta_mapping)}/{len(doc_ids) if doc_ids else 'all'} documents")
            return meta_mapping

        except Exception as e:
            logging.error(f"Error getting metadata for documents: {e}")
            return {}

    @classmethod
    @DB.connection_context()
    def get_metadata_summary(cls, kb_id: str, doc_ids=None) -> Dict:
        """
        获取知识库中文档的元数据汇总信息。

        参数：
            kb_id: 知识库 ID
            doc_ids: 可选的文档 ID 列表，用于进一步过滤

        返回：
            元数据字段统计字典，格式如下：
            {
                "field_name": {
                    "type": "string" | "number" | "list" | "time",
                    "values": [("value1", count1), ("value2", count2), ...]  # 按计数降序排列
                }
            }
        """

        def _is_time_string(value: str) -> bool:
            """检查字符串值是否为 ISO 8601 日期时间（例如 '2026-02-03T00:00:00'）。"""
            if not isinstance(value, str):
                return False
            return bool(re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$", value))

        def _meta_value_type(value):
            """判断元数据值的类型。"""
            if value is None:
                return None
            if isinstance(value, list):
                return "list"
            if isinstance(value, bool):
                return "string"
            if isinstance(value, (int, float)):
                return "number"
            if isinstance(value, str) and _is_time_string(value):
                return "time"
            return "string"

        try:
            condition = {"kb_id": kb_id}
            if doc_ids:
                condition["id"] = doc_ids
            results = cls._search_metadata(kb_id, condition=condition)
            if not results:
                return {}

            # 聚合元数据
            summary = {}
            type_counter = {}

            logging.debug(f"[METADATA SUMMARY] KB: {kb_id}, doc_ids: {doc_ids}")

            # 使用辅助函数遍历结果 in any format
            for doc_id, doc in cls._iter_search_results(results):
                doc_meta = cls._extract_metadata(doc)

                for k, v in doc_meta.items():
                    # 统计该字段各类型出现次数
                    value_type = _meta_value_type(v)
                    if value_type:
                        if k not in type_counter:
                            type_counter[k] = {}
                        type_counter[k][value_type] = type_counter[k].get(value_type, 0) + 1

                    # 聚合字段值计数
                    values = v if isinstance(v, list) else [v]
                    for vv in values:
                        if vv is None:
                            continue
                        sv = str(vv)
                        if k not in summary:
                            summary[k] = {}
                        summary[k][sv] = summary[k].get(sv, 0) + 1

            # 组装最终结果，补充类型信息并按计数排序
            result = {}
            for k, v in summary.items():
                values = sorted([(val, cnt) for val, cnt in v.items()], key=lambda x: x[1], reverse=True)
                type_counts = type_counter.get(k, {})
                value_type = "string"
                if type_counts:
                    value_type = max(type_counts.items(), key=lambda item: item[1])[0]
                result[k] = {"type": value_type, "values": values}

            logging.debug(f"[METADATA SUMMARY] Final result: {result}")
            return result

        except Exception as e:
            logging.error(f"Error getting metadata summary for KB {kb_id}: {e}")
            return {}

    @classmethod
    @DB.connection_context()
    def batch_update_metadata(cls, kb_id: str, doc_ids: List[str], updates=None, deletes=None) -> int:
        """
        批量更新知识库中文档的元数据。

        参数：
            kb_id: 知识库 ID
            doc_ids: 需要更新的文档 ID 列表
            updates: 更新操作列表，每项包含：
                - key: 要更新的字段名
                - value: 新值
                - match（可选）: 仅当当前值匹配该值时才更新
            deletes: 删除操作列表，每项包含：
                - key: 要删除的字段名
                - value（可选）: 要删除的具体值；若未提供，则删除整个字段

        返回：
            实际更新的文档数量

        示例：
            updates = [{"key": "author", "value": "John"}]
            updates = [{"key": "tags", "value": "new", "match": "old"}]  # 将 tags 列表中的 "old" 替换为 "new"
            deletes = [{"key": "author"}]  # 删除整个 author 字段
            deletes = [{"key": "tags", "value": "obsolete"}]  # 从 tags 列表中移除 "obsolete"
        """
        updates = updates or []
        deletes = deletes or []
        if not doc_ids:
            return 0

        def _normalize_meta(meta):
            """把元数据规范化为字典。"""
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    return {}
            if not isinstance(meta, dict):
                return {}
            return deepcopy(meta)

        def _str_equal(a, b):
            """按字符串语义比较两个值。"""
            return str(a) == str(b)

        def _apply_updates(meta):
            """将更新操作应用到元数据上。"""
            changed = False
            for upd in updates:
                key = upd.get("key")
                if not key:
                    continue

                new_value = upd.get("value")
                match_value = upd.get("match", None)
                match_provided = match_value is not None and match_value != ""

                if key not in meta:
                    if match_provided:
                        continue
                    meta[key] = dedupe_list(new_value) if isinstance(new_value, list) else new_value
                    changed = True
                    continue

                if isinstance(meta[key], list):
                    if not match_provided:
                        # 未提供 match 时，把新值追加到列表中
                        if isinstance(new_value, list):
                            meta[key] = dedupe_list(meta[key] + new_value)
                        else:
                            meta[key] = dedupe_list(meta[key] + [new_value])
                        changed = True
                    else:
                        # 把匹配 match_value 的条目替换成 new_value
                        replaced = False
                        new_list = []
                        for item in meta[key]:
                            if _str_equal(item, match_value):
                                new_list.append(new_value)
                                replaced = True
                            else:
                                new_list.append(item)
                        if replaced:
                            meta[key] = dedupe_list(new_list)
                            changed = True
                else:
                    if not match_provided:
                        meta[key] = new_value
                        changed = True
                    else:
                        if _str_equal(meta[key], match_value):
                            meta[key] = new_value
                            changed = True
            return changed

        def _apply_deletes(meta):
            """将删除操作应用到元数据上。"""
            changed = False
            for d in deletes:
                key = d.get("key")
                if not key or key not in meta:
                    continue
                value = d.get("value", None)
                if isinstance(meta[key], list):
                    if value is None:
                        del meta[key]
                        changed = True
                        continue
                    new_list = [item for item in meta[key] if not _str_equal(item, value)]
                    if len(new_list) != len(meta[key]):
                        if new_list:
                            meta[key] = new_list
                        else:
                            del meta[key]
                        changed = True
                else:
                    if value is None or _str_equal(meta[key], value):
                        del meta[key]
                        changed = True
            return changed

        try:
            results = cls._search_metadata(kb_id, condition={"kb_id": kb_id, "id": doc_ids})
            if not results:
                results = []  # Treat as empty list if None

            updated_docs = 0
            found_doc_ids = set()

            logging.debug(f"[batch_update_metadata] Searching for doc_ids: {doc_ids}")

            # 使用辅助函数遍历结果
            for doc_id, doc in cls._iter_search_results(results):
                found_doc_ids.add(doc_id)

                # 获取当前元数据
                current_meta = cls._extract_metadata(doc)
                meta = _normalize_meta(current_meta)
                original_meta = deepcopy(meta)

                logging.debug(f"[batch_update_metadata] Doc {doc_id}: current_meta={current_meta}, meta={meta}")
                logging.debug(f"[batch_update_metadata] Updates to apply: {updates}, Deletes: {deletes}")

                # 应用更新与删除操作
                changed = _apply_updates(meta)
                logging.debug(f"[batch_update_metadata] After _apply_updates: changed={changed}, meta={meta}")
                changed = _apply_deletes(meta) or changed
                logging.debug(f"[batch_update_metadata] After _apply_deletes: changed={changed}, meta={meta}")

                # 仅在确有变更时执行更新
                if changed and meta != original_meta:
                    logging.debug(f"[batch_update_metadata] Updating doc_id: {doc_id}, meta: {meta}")
                    # 若元数据已为空，则直接删掉整行，不保留空元数据记录
                    if not meta:
                        cls.delete_document_metadata(doc_id, kb_id, tenant_id=None)
                    else:
                        cls.update_document_metadata(doc_id, meta)
                    updated_docs += 1

            # 处理尚未拥有元数据行的文档
            # 这些文档未出现在查询结果中，因此需要补插入新的元数据
            doc_ids_set = set(doc_ids)
            missing_doc_ids = doc_ids_set - found_doc_ids
            if missing_doc_ids and updates:
                logging.debug(f"[batch_update_metadata] Inserting new metadata for documents without metadata rows: {missing_doc_ids}")
                for doc_id in missing_doc_ids:
                    # 通过应用 updates 生成新的元数据
                    meta = {}
                    _apply_updates(meta)
                    if meta:
                        # 只有确实生成了元数据时才插入
                        cls.update_document_metadata(doc_id, meta)
                        updated_docs += 1
                        logging.debug(f"[batch_update_metadata] Inserted metadata for doc_id: {doc_id}, meta: {meta}")

            logging.debug(f"[batch_update_metadata] KB: {kb_id}, doc_ids: {doc_ids}, updated: {updated_docs}")
            return updated_docs

        except Exception as e:
            logging.error(f"Error in batch_update_metadata for KB {kb_id}: {e}")
            return 0
