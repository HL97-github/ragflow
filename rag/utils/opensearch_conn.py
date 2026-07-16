#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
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
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  封装 `opensearch_conn` 对应的外部连接、检索或存储访问能力。
  - 统一底层客户端初始化、健康检查与读写接口。
  - 为上层 RAG 流程提供稳定的连接封装。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`OSConnection`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
import re
import json
import time
import os

import copy
from opensearchpy import OpenSearch, NotFoundError
from opensearchpy import UpdateByQuery, Q, Search, Index
from opensearchpy import ConnectionTimeout
from common.decorator import singleton
from common.file_utils import get_project_base_directory
from common.doc_store.doc_store_base import DocStoreConnection, MatchExpr, OrderByExpr, MatchTextExpr, MatchDenseExpr, FusionExpr
from rag.nlp import is_english, rag_tokenizer
from common.constants import PAGERANK_FLD, TAG_FLD
from common import settings

ATTEMPT_TIME = 2

_PAGERANK_FEA_ADJUST_SCRIPT = """
double cur = 0.0;
if (ctx._source.containsKey(params.pf)) {
  Object v = ctx._source[params.pf];
  if (v != null) {
    if (v instanceof Number) {
      cur = ((Number)v).doubleValue();
    } else {
      try { cur = Double.parseDouble(v.toString()); } catch (Exception e) { cur = 0.0; }
    }
  }
}
double nw = cur + params.delta;
if (nw < params.min_w) { nw = params.min_w; }
if (nw > params.max_w) { nw = params.max_w; }
if (nw <= 0.0) {
  if (ctx._source.containsKey(params.pf)) {
    ctx._source.remove(params.pf);
  }
} else {
  ctx._source[params.pf] = nw;
}
"""

logger = logging.getLogger("ragflow.opensearch_conn")


@singleton
class OSConnection(DocStoreConnection):
    """
    概述：
        封装类 `OSConnection` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：`DocStoreConnection`
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    def __init__(self):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        self.info = {}
        logger.info(f"Use OpenSearch {settings.OS['hosts']} as the doc engine.")
        for _ in range(ATTEMPT_TIME):
            try:
                self.os = OpenSearch(
                    settings.OS["hosts"].split(","),
                    http_auth=(settings.OS["username"], settings.OS["password"]) if "username" in settings.OS and "password" in settings.OS else None,
                    verify_certs=False,
                    timeout=600,
                )
                if self.os:
                    self.info = self.os.info()
                    break
            except Exception as e:
                logger.warning(f"{str(e)}. Waiting OpenSearch {settings.OS['hosts']} to be healthy.")
                time.sleep(5)
        if not self.os.ping():
            msg = f"OpenSearch {settings.OS['hosts']} is unhealthy in 120s."
            logger.error(msg)
            raise Exception(msg)
        v = self.info.get("version", {"number": "2.18.0"})
        v = v["number"].split(".")[0]
        if int(v) < 2:
            msg = f"OpenSearch version must be greater than or equal to 2, current version: {v}"
            logger.error(msg)
            raise Exception(msg)
        fp_mapping = os.path.join(get_project_base_directory(), "conf", "os_mapping.json")
        if not os.path.exists(fp_mapping):
            msg = f"OpenSearch mapping file not found at {fp_mapping}"
            logger.error(msg)
            raise Exception(msg)
        with open(fp_mapping, "r") as f:
            self.mapping = json.load(f)
        logger.info(f"OpenSearch {settings.OS['hosts']} is healthy.")
        self._init_hybrid_search()

    # normalization-processor (needed to merge the BM25 and KNN 分数) only。
    # 说明：存在 on OpenSearch 2.10+.。
    HYBRID_MIN_VERSION = (2, 10)

    def _init_hybrid_search(self):
        """
        概述：
            执行`OSConnection._init_hybrid_search`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self.hybrid_search_enabled = False
        self._hybrid_pipeline = os.environ.get("OS_HYBRID_PIPELINE") or settings.OS.get("hybrid_search_pipeline") or "ragflow_hybrid_pipeline"

        version_number = self.info.get("version", {}).get("number", "")
        try:
            version = tuple(int(p) for p in version_number.split(".")[:2])
        except (ValueError, AttributeError):
            version = (0, 0)
        if version < self.HYBRID_MIN_VERSION:
            logger.warning(
                f"OpenSearch {version_number or 'unknown'} does not support the "
                f"normalization-processor (requires >= {self.HYBRID_MIN_VERSION[0]}."
                f"{self.HYBRID_MIN_VERSION[1]}); hybrid search is disabled and "
                f"queries fall back to vector-only."
            )
            return

        weights = settings.OS.get("hybrid_search_weights", [0.5, 0.5])
        pipeline_body = {
            "description": "RAGFlow hybrid search normalization pipeline (BM25 + KNN).",
            "phase_results_processors": [{"normalization-processor": {"normalization": {"technique": "min_max"}, "combination": {"technique": "arithmetic_mean", "parameters": {"weights": weights}}}}],
        }
        try:
            self.os.transport.perform_request("PUT", f"/_search/pipeline/{self._hybrid_pipeline}", body=pipeline_body)
            self.hybrid_search_enabled = True
            logger.info(f"OpenSearch hybrid search enabled via pipeline '{self._hybrid_pipeline}' (weights {weights}).")
        except Exception:
            logger.warning(
                f"Could not create OpenSearch search pipeline '{self._hybrid_pipeline}'; "
                f"hybrid search is disabled and queries fall back to vector-only. "
                f"Creating a search pipeline needs the "
                f"'cluster:admin/search/pipeline/put' privilege (relevant on "
                f"locked-down or managed OpenSearch).",
                exc_info=True,
            )

    """
    Database operations
    """

    def db_type(self) -> str:
        """
        概述：
            执行`OSConnection.db_type`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return "opensearch"

    def health(self) -> dict:
        """
        概述：
            执行`OSConnection.health`相关逻辑。
        
        参数：
        - `self`：当前实例。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        health_dict = dict(self.os.cluster.health())
        health_dict["type"] = "opensearch"
        return health_dict

    """
    Table operations
    """

    def create_idx(self, indexName: str, knowledgebaseId: str, vectorSize: int, parser_id: str = None):
        """
        概述：
            创建`OSConnection.create_idx`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        - `vectorSize`：向量维度。
        - `parser_id`：`parser_id` 对应的标识符。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if self.index_exist(indexName, knowledgebaseId):
            return True
        try:
            from opensearchpy.client import IndicesClient

            return IndicesClient(self.os).create(index=indexName, body=self.mapping)
        except Exception:
            logger.exception("OSConnection.createIndex error %s" % (indexName))

    def create_doc_meta_idx(self, index_name: str):
        """
        概述：
            创建`OSConnection.create_doc_meta_idx`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `index_name`：索引名称。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if self.index_exist(index_name, ""):
            return True
        try:
            fp_mapping = os.path.join(get_project_base_directory(), "conf", "doc_meta_es_mapping.json")
            if not os.path.exists(fp_mapping):
                logger.error(f"Document metadata mapping file not found at {fp_mapping}")
                return False

            with open(fp_mapping, "r") as f:
                doc_meta_mapping = json.load(f)

            mappings = doc_meta_mapping["mappings"]
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # `"dynamic": "runtime"`. Runtime 字段 are an Elasticsearch-only。
            # 说明：feature; OpenSearch cannot parse the 值 and rejects 索引。
            # 说明：这里补充实现背景、兼容性约束或调用约定。
            # [dynamic.dynamic] to 布尔值`. Fall back to standard dynamic。
            # mapping (`true`) on OpenSearch so dynamic 字段 discovery is kept。
            # 说明：without the ES-specific runtime semantics. The shared mapping file。
            # 说明：is left untouched so the Elasticsearch backend still gets runtime。
            # 说明：fields.。
            if mappings.get("dynamic") == "runtime":
                mappings = {**mappings, "dynamic": True}

            from opensearchpy.client import IndicesClient

            body = {
                "settings": doc_meta_mapping["settings"],
                "mappings": mappings,
            }
            return IndicesClient(self.os).create(index=index_name, body=body)
        except Exception as e:
            logger.exception(f"OSConnection.create_doc_meta_idx error creating {index_name}: {e}")
            return False

    def refresh_idx(self, index_name: str) -> bool:
        """
        概述：
            刷新`OSConnection.refresh_idx`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `index_name`：索引名称。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        try:
            self.os.indices.refresh(index=index_name)
            return True
        except NotFoundError:
            return False
        except Exception as e:
            logger.warning(f"OSConnection.refresh_idx({index_name}) failed: {e}")
            return False

    def count_idx(self, index_name: str) -> int:
        """
        概述：
            统计`OSConnection.count_idx`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `index_name`：索引名称。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        try:
            response = self.os.count(index=index_name)
            return int(response.get("count", 0))
        except NotFoundError:
            return 0
        except Exception as e:
            logger.warning(f"OSConnection.count_idx({index_name}) failed: {e}")
            return -1

    def replace_meta_fields(self, index_name: str, doc_id: str, meta_fields: dict) -> bool:
        """
        概述：
            执行`OSConnection.replace_meta_fields`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `index_name`：索引名称。
        - `doc_id`：文档 ID。
        - `meta_fields`：参数 `meta_fields`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        body = {
            "script": {
                "source": "ctx._source.meta_fields = params.meta_fields",
                "params": {"meta_fields": meta_fields},
            }
        }
        for _ in range(ATTEMPT_TIME):
            try:
                self.os.update(index=index_name, id=doc_id, body=body, refresh=True)
                return True
            except NotFoundError:
                return False
            except Exception as e:
                logger.warning(f"OSConnection.replace_meta_fields({index_name}, {doc_id}) failed: {e}")
                if re.search(r"(timeout|connection)", str(e).lower()):
                    time.sleep(1)
                    continue
                return False
        return False

    def delete_idx(self, indexName: str, knowledgebaseId: str):
        """
        概述：
            删除`OSConnection.delete_idx`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        
        返回：
            返回原实现约定的写入结果或状态值。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if len(knowledgebaseId) > 0:
            # 说明：The 索引 need to be alive after any kb deletion since 全部 kb under this tenant are in one 索引.。
            return
        try:
            self.os.indices.delete(index=indexName, allow_no_indices=True)
        except NotFoundError:
            pass
        except Exception:
            logger.exception("OSConnection.deleteIdx error %s" % (indexName))

    def index_exist(self, indexName: str, knowledgebaseId: str = None) -> bool:
        """
        概述：
            执行`OSConnection.index_exist`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        s = Index(indexName, self.os)
        for i in range(ATTEMPT_TIME):
            try:
                return s.exists()
            except Exception as e:
                logger.exception("OSConnection.indexExist got exception")
                if str(e).find("Timeout") > 0 or str(e).find("Conflict") > 0:
                    continue
                break
        return False

    """
    CRUD operations
    """

    def search(
        self,
        select_fields: list[str],
        highlight_fields: list[str],
        condition: dict,
        match_expressions: list[MatchExpr],
        order_by: OrderByExpr,
        offset: int,
        limit: int,
        index_names: str | list[str],
        knowledgebase_ids: list[str],
        agg_fields: list[str] = [],
        rank_feature: dict | None = None,
    ):
        """
        概述：
            执行`OSConnection.search`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `select_fields`：需要读取的字段列表。
        - `highlight_fields`：需要高亮的字段列表。
        - `condition`：查询或筛选条件。
        - `match_expressions`：匹配表达式列表。
        - `order_by`：排序表达式。
        - `offset`：结果偏移量。
        - `limit`：结果上限。
        - `index_names`：参数 `index_names`，含义以当前调用链约定为准。
        - `knowledgebase_ids`：`knowledgebase_ids` 对应的标识符列表。
        - `agg_fields`：参数 `agg_fields`，含义以当前调用链约定为准。
        - `rank_feature`：参数 `rank_feature`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        use_knn = False
        use_text = False
        if isinstance(index_names, str):
            index_names = index_names.split(",")
        assert isinstance(index_names, list) and len(index_names) > 0
        assert "_id" not in condition

        bqry = Q("bool", must=[])
        condition["kb_id"] = knowledgebase_ids
        for k, v in condition.items():
            if k == "available_int":
                if v == 0:
                    bqry.filter.append(Q("range", available_int={"lt": 1}))
                else:
                    bqry.filter.append(Q("bool", must_not=Q("range", available_int={"lt": 1})))
                continue
            if k == "id":
                if not v:
                    continue
                if isinstance(v, list):
                    bqry.filter.append(Q("bool", should=[Q("terms", id=v), Q("ids", values=v)], minimum_should_match=1))
                elif isinstance(v, str) or isinstance(v, int):
                    bqry.filter.append(Q("bool", should=[Q("term", id=v), Q("ids", values=[v])], minimum_should_match=1))
                continue
            if k == "must_not":
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if kk == "exists":
                            bqry.must_not.append(Q("exists", field=vv))
                    continue
            if not v:
                continue
            if isinstance(v, list):
                bqry.filter.append(Q("terms", **{k: v}))
            elif isinstance(v, str) or isinstance(v, int):
                bqry.filter.append(Q("term", **{k: v}))
            else:
                raise Exception(f"Condition `{str(k)}={str(v)}` value type is {str(type(v))}, expected to be int, str or list.")

        s = Search()
        vector_similarity_weight = 0.5
        for m in match_expressions:
            if isinstance(m, FusionExpr) and m.method == "weighted_sum" and "weights" in m.fusion_params:
                assert (
                    len(match_expressions) == 3
                    and isinstance(match_expressions[0], MatchTextExpr)
                    and isinstance(match_expressions[1], MatchDenseExpr)
                    and isinstance(match_expressions[2], FusionExpr)
                )
                weights = m.fusion_params["weights"]
                vector_similarity_weight = float(weights.split(",")[1])
        knn_query = {}
        for m in match_expressions:
            if isinstance(m, MatchTextExpr):
                use_text = True
                minimum_should_match = m.extra_options.get("minimum_should_match", 0.0)
                if isinstance(minimum_should_match, float):
                    minimum_should_match = str(int(minimum_should_match * 100)) + "%"
                bqry.must.append(Q("query_string", fields=m.fields, type="best_fields", query=m.matching_text, minimum_should_match=minimum_should_match, boost=1))
                bqry.boost = 1.0 - vector_similarity_weight

            # 说明：Elasticsearch has the encapsulation of KNN_search in python sdk。
            # 说明：while the Python SDK for OpenSearch does not provide encapsulation for KNN_search,。
            # 说明：the following codes implement KNN_search in OpenSearch using DSL。
            # Besides, Opensearch's DSL for KNN_search 查询 syntax differs from that in Elasticsearch, I also made some adaptions for it。
            elif isinstance(m, MatchDenseExpr):
                assert bqry is not None
                similarity = 0.0
                if "similarity" in m.extra_options:
                    similarity = m.extra_options["similarity"]
                use_knn = True
                vector_column_name = m.vector_column_name
                knn_query[vector_column_name] = {}
                knn_query[vector_column_name]["vector"] = list(m.embedding_data)
                knn_query[vector_column_name]["k"] = m.topn
                # The knn 过滤 holds only the structural 过滤器 (kb_id,。
                # available_int, ...). The text 查询 is deliberately kept out of it:。
                # 说明：it's scored as its 自身 leg in the 混合 查询 below, not used to。
                # 说明：pre-filter knn candidates.。
                bool_inner = bqry.to_dict().get("bool", {})
                if bool_inner.get("filter"):
                    knn_query[vector_column_name]["filter"] = {"bool": {"filter": bool_inner["filter"]}}
                knn_query[vector_column_name]["boost"] = similarity

        if bqry and rank_feature:
            for fld, sc in rank_feature.items():
                if fld != PAGERANK_FLD:
                    fld = f"{TAG_FLD}.{fld}"
                bqry.should.append(Q("rank_feature", field=fld, linear={}, boost=sc))

        if bqry:
            s = s.query(bqry)
        for field in highlight_fields:
            s = s.highlight(field, force_source=True, no_match_size=30, require_field_match=False)

        if order_by:
            orders = list()
            for field, order in order_by.fields:
                order = "asc" if order == 0 else "desc"
                if field in ["page_num_int", "top_int"]:
                    order_info = {"order": order, "unmapped_type": "float", "mode": "avg", "numeric_type": "double"}
                elif field.endswith("_int") or field.endswith("_flt"):
                    order_info = {"order": order, "unmapped_type": "float"}
                else:
                    order_info = {"order": order, "unmapped_type": "text"}
                orders.append({field: order_info})
            s = s.sort(*orders)

        for fld in agg_fields:
            s.aggs.bucket(f"aggs_{fld}", "terms", field=fld, size=1000000)

        if limit > 0:
            s = s[offset : offset + limit]
        q = s.to_dict()
        logger.debug(f"OSConnection.search {str(index_names)} query: " + json.dumps(q))

        hybrid_search = use_knn and use_text and getattr(self, "hybrid_search_enabled", False)
        if use_knn:
            if hybrid_search:
                # 说明：both legs + a 流水线 available: send a real 混合 查询 so the。
                # 关键词 (BM25) and 向量 (knn) legs are scored separately and。
                # 说明：merged by the 流水线.。
                keyword_query = q.get("query")
                q["query"] = {"hybrid": {"queries": [keyword_query, {"knn": knn_query}]}}
            else:
                # 说明：向量-only, or no 流水线 available: fall back to a plain knn query.。
                del q["query"]
                q["query"] = {"knn": knn_query}

        search_kwargs = {}
        if hybrid_search:
            search_kwargs["params"] = {"search_pipeline": self._hybrid_pipeline}

        for i in range(ATTEMPT_TIME):
            try:
                res = self.os.search(
                    index=index_names,
                    body=q,
                    timeout=600,
                    # 说明：search_type="dfs_query_then_fetch",。
                    track_total_hits=True,
                    _source=True,
                    **search_kwargs,
                )
                if str(res.get("timed_out", "")).lower() == "true":
                    raise Exception("OpenSearch Timeout.")
                logger.debug(f"OSConnection.search {str(index_names)} res: " + str(res))
                return res
            except Exception as e:
                logger.exception(f"OSConnection.search {str(index_names)} query: " + str(q))
                if str(e).find("Timeout") > 0:
                    continue
                raise e
        logger.error(f"OSConnection.search timeout for {ATTEMPT_TIME} times!")
        raise Exception("OSConnection.search timeout.")

    def get(self, chunkId: str, indexName: str, knowledgebaseIds: list[str]) -> dict | None:
        """
        概述：
            执行`OSConnection.get`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunkId`：参数 `chunkId`，含义以当前调用链约定为准。
        - `indexName`：索引名称。
        - `knowledgebaseIds`：参数 `knowledgebaseIds`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        for i in range(ATTEMPT_TIME):
            try:
                res = self.os.get(
                    index=(indexName),
                    id=chunkId,
                    _source=True,
                )
                if str(res.get("timed_out", "")).lower() == "true":
                    raise Exception("Es Timeout.")
                chunk = res["_source"]
                chunk["id"] = chunkId
                return chunk
            except NotFoundError:
                return None
            except Exception as e:
                logger.exception(f"OSConnection.get({chunkId}) got exception")
                if str(e).find("Timeout") > 0:
                    continue
                raise e
        logger.error(f"OSConnection.get timeout for {ATTEMPT_TIME} times!")
        raise Exception("OSConnection.get timeout.")

    def insert(self, documents: list[dict], indexName: str, knowledgebaseId: str = None) -> list[str]:
        # 说明：这里给出外部文档链接，便于查阅底层接口约束。
        """
        概述：
            执行`OSConnection.insert`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `documents`：参数 `documents`，含义以当前调用链约定为准。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        operations = []
        for d in documents:
            assert "_id" not in d
            assert "id" in d
            d_copy = copy.deepcopy(d)
            # 说明：使用id as _id for uniqueness, but keep "id" in the 文档 so the。
            # doc-meta read path (DocMetadataService 过滤器 on / sorts by the。
            # "id" 字段) can find it, mirroring ESConnection.insert().。
            meta_id = d_copy.get("id", "")
            operations.append({"index": {"_index": indexName, "_id": meta_id}})
            operations.append(d_copy)

        res = []
        for _ in range(ATTEMPT_TIME):
            try:
                res = []
                r = self.os.bulk(index=(indexName), body=operations, refresh="wait_for", timeout=60)
                if re.search(r"False", str(r["errors"]), re.IGNORECASE):
                    return res

                for item in r["items"]:
                    for action in ["create", "delete", "index", "update"]:
                        if action in item and "error" in item[action]:
                            res.append(str(item[action]["_id"]) + ":" + str(item[action]["error"]))
                return res
            except Exception as e:
                res.append(str(e))
                logger.warning("OSConnection.insert got exception: " + str(e))
                res = []
                if re.search(r"(Timeout|time out)", str(e), re.IGNORECASE):
                    res.append(str(e))
                    time.sleep(3)
                    continue
        return res

    def update(self, condition: dict, newValue: dict, indexName: str, knowledgebaseId: str) -> bool:
        """
        概述：
            执行`OSConnection.update`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `condition`：查询或筛选条件。
        - `newValue`：需要写入的新值。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        doc = copy.deepcopy(newValue)
        doc.pop("id", None)
        if "id" in condition and isinstance(condition["id"], str):
            # 更新指定的单个文档。
            chunkId = condition["id"]
            for i in range(ATTEMPT_TIME):
                doc_part = copy.deepcopy(doc)
                remove_value = doc_part.pop("remove", None)
                remove_field = remove_value if isinstance(remove_value, str) else None
                remove_dict = remove_value if isinstance(remove_value, dict) else None
                try:
                    if remove_field is not None:
                        self.os.update(
                            index=indexName,
                            id=chunkId,
                            body={"script": {"source": f"ctx._source.remove('{remove_field}');"}},
                        )
                    if remove_dict is not None:
                        scripts = []
                        params = {}
                        for kk, vv in remove_dict.items():
                            scripts.append(
                                f"if (ctx._source.containsKey('{kk}') && ctx._source.{kk} != null) {{ int i = ctx._source.{kk}.indexOf(params.p_{kk}); if (i >= 0) {{ ctx._source.{kk}.remove(i); }} }}"
                            )
                            params[f"p_{kk}"] = vv
                        if scripts:
                            self.os.update(
                                index=indexName,
                                id=chunkId,
                                body={"script": {"source": "".join(scripts), "params": params}},
                            )
                    if doc_part:
                        self.os.update(index=indexName, id=chunkId, body={"doc": doc_part})
                    if remove_field is not None or remove_dict is not None or doc_part:
                        return True
                except Exception as e:
                    logger.exception(f"OSConnection.update(index={indexName}, id={id}, doc={json.dumps(condition, ensure_ascii=False)}) got exception")
                    if re.search(r"(timeout|connection)", str(e).lower()):
                        continue
                    break
            return False

        # 更新未指定 ID、可能命中的多个文档。
        bqry = Q("bool")
        for k, v in condition.items():
            if not isinstance(k, str) or not v:
                continue
            if k == "exists":
                bqry.filter.append(Q("exists", field=v))
                continue
            if isinstance(v, list):
                bqry.filter.append(Q("terms", **{k: v}))
            elif isinstance(v, str) or isinstance(v, int):
                bqry.filter.append(Q("term", **{k: v}))
            else:
                raise Exception(f"Condition `{str(k)}={str(v)}` value type is {str(type(v))}, expected to be int, str or list.")
        scripts = []
        params = {}
        for k, v in newValue.items():
            if k == "remove":
                if isinstance(v, str):
                    scripts.append(f"ctx._source.remove('{v}');")
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        scripts.append(f"int i=ctx._source.{kk}.indexOf(params.p_{kk});ctx._source.{kk}.remove(i);")
                        params[f"p_{kk}"] = vv
                continue
            if k == "add":
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        scripts.append(f"ctx._source.{kk}.add(params.pp_{kk});")
                        params[f"pp_{kk}"] = vv.strip()
                continue
            if (not isinstance(k, str) or not v) and k != "available_int":
                continue
            if isinstance(v, str):
                v = re.sub(r"(['\n\r]|\\.)", " ", v)
                params[f"pp_{k}"] = v
                scripts.append(f"ctx._source.{k}=params.pp_{k};")
            elif isinstance(v, int) or isinstance(v, float):
                scripts.append(f"ctx._source.{k}={v};")
            elif isinstance(v, list):
                scripts.append(f"ctx._source.{k}=params.pp_{k};")
                params[f"pp_{k}"] = json.dumps(v, ensure_ascii=False)
            else:
                raise Exception(f"newValue `{str(k)}={str(v)}` value type is {str(type(v))}, expected to be int, str.")
        ubq = UpdateByQuery(index=indexName).using(self.os).query(bqry)
        ubq = ubq.script(source="".join(scripts), params=params)
        ubq = ubq.params(refresh=True)
        ubq = ubq.params(slices=5)
        ubq = ubq.params(conflicts="proceed")

        for _ in range(ATTEMPT_TIME):
            try:
                _ = ubq.execute()
                return True
            except Exception as e:
                logger.error("OSConnection.update got exception: " + str(e) + "\n".join(scripts))
                if re.search(r"(timeout|connection|conflict)", str(e).lower()):
                    continue
                break
        return False

    def adjust_chunk_pagerank_fea(
        self,
        chunk_id: str,
        indexName: str,
        knowledgebaseId: str,
        delta: float,
        min_w: float = 0.0,
        max_w: float = 100.0,
        row_id: int | None = None,
    ) -> bool:
        """
        概述：
            调整`OSConnection.adjust_chunk_pagerank_fea`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `chunk_id`：`chunk_id` 对应的标识符。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        - `delta`：参数 `delta`，含义以当前调用链约定为准。
        - `min_w`：参数 `min_w`，含义以当前调用链约定为准。
        - `max_w`：参数 `max_w`，含义以当前调用链约定为准。
        - `row_id`：`row_id` 对应的标识符。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        _ = row_id
        try:
            self.os.update(
                index=indexName,
                id=chunk_id,
                retry_on_conflict=3,
                body={
                    "script": {
                        "source": _PAGERANK_FEA_ADJUST_SCRIPT.strip(),
                        "lang": "painless",
                        "params": {
                            "pf": PAGERANK_FLD,
                            "delta": float(delta),
                            "min_w": float(min_w),
                            "max_w": float(max_w),
                        },
                    }
                },
            )
            logger.debug(
                "OSConnection.adjust_chunk_pagerank_fea(index=%s, id=%s, delta=%s) succeeded",
                indexName,
                chunk_id,
                delta,
            )
            return True
        except Exception as e:
            logger.exception(
                "OSConnection.adjust_chunk_pagerank_fea(index=%s, id=%s): %s",
                indexName,
                chunk_id,
                e,
            )
        return False

    def delete(self, condition: dict, indexName: str, knowledgebaseId: str) -> int:
        """
        概述：
            执行`OSConnection.delete`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `condition`：查询或筛选条件。
        - `indexName`：索引名称。
        - `knowledgebaseId`：知识库 ID。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        assert "_id" not in condition
        condition["kb_id"] = knowledgebaseId

        # 构建一个同时包含 ID 过滤与其他条件的 bool 查询。
        bool_query = Q("bool")

        # 如果传入了 chunk ID，则先处理这一条件。
        if "id" in condition:
            chunk_ids = condition["id"]
            if not isinstance(chunk_ids, list):
                chunk_ids = [chunk_ids]
            if chunk_ids:
                # 按指定的 chunk ID 过滤。
                bool_query.filter.append(Q("ids", values=chunk_ids))
            # 如果 `chunk_ids` 为空，则不追加 ids 过滤，改由其他条件决定。

        # 把其余条件补充为过滤器。
        for k, v in condition.items():
            if k == "id":
                continue  # 这一情况已在上方处理。
            if k == "exists":
                bool_query.filter.append(Q("exists", field=v))
            elif k == "must_not":
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if kk == "exists":
                            bool_query.must_not.append(Q("exists", field=vv))
            elif isinstance(v, list):
                bool_query.must.append(Q("terms", **{k: v}))
            elif isinstance(v, str) or isinstance(v, int):
                bool_query.must.append(Q("term", **{k: v}))
            elif v is not None:
                raise Exception("Condition value must be int, str or list.")

        # 如果没有任何过滤条件，则退化为 `match_all`（用于租户级操作）。
        if not bool_query.filter and not bool_query.must and not bool_query.must_not:
            qry = Q("match_all")
        else:
            qry = bool_query
        logger.debug("OSConnection.delete query: " + json.dumps(qry.to_dict()))
        for _ in range(ATTEMPT_TIME):
            try:
                # print(Search().query(qry).to_dict(), flush=True)
                res = self.os.delete_by_query(index=indexName, body=Search().query(qry).to_dict(), refresh=True)
                return res["deleted"]
            except Exception as e:
                logger.warning("OSConnection.delete got exception: " + str(e))
                if re.search(r"(timeout|connection)", str(e).lower()):
                    time.sleep(3)
                    continue
                if re.search(r"(not_found)", str(e), re.IGNORECASE):
                    return 0
        return 0

    """
    Helper functions for search result
    """

    def get_total(self, res):
        """
        概述：
            获取`OSConnection.get_total`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        if isinstance(res["hits"]["total"], type({})):
            return res["hits"]["total"]["value"]
        return res["hits"]["total"]

    def get_doc_ids(self, res):
        """
        概述：
            获取`OSConnection.get_doc_ids`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        return [d["_id"] for d in res["hits"]["hits"]]

    def get_scores(self, res) -> dict[str, float]:
        """
        概述：
            获取`OSConnection.get_scores`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        out = {}
        for d in res.get("hits", {}).get("hits", []):
            doc_id = d.get("_id")
            if doc_id is None:
                continue
            score = d.get("_score")
            out[doc_id] = float(score) if score is not None else 0.0
        return out

    def __getSource(self, res):
        """
        概述：
            执行`OSConnection.__getSource`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        rr = []
        for d in res["hits"]["hits"]:
            d["_source"]["id"] = d["_id"]
            d["_source"]["_score"] = d["_score"]
            rr.append(d["_source"])
        return rr

    def get_fields(self, res, fields: list[str]) -> dict[str, dict]:
        """
        概述：
            获取`OSConnection.get_fields`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `fields`：参数 `fields`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        res_fields = {}
        if not fields:
            return {}
        for d in self.__getSource(res):
            m = {n: d.get(n) for n in fields if d.get(n) is not None}
            for n, v in m.items():
                if isinstance(v, list):
                    m[n] = v
                    continue
                if not isinstance(v, str):
                    m[n] = str(m[n])
                # 说明：这里保留旧的分词清洗思路，当前默认不启用。
                # 说明：这里保留旧的分词清洗思路，当前默认不启用。

            if m:
                res_fields[d["id"]] = m
        return res_fields

    def get_highlight(self, res, keywords: list[str], fieldnm: str):
        """
        概述：
            获取`OSConnection.get_highlight`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `keywords`：参数 `keywords`，含义以当前调用链约定为准。
        - `fieldnm`：参数 `fieldnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        ans = {}
        for d in res["hits"]["hits"]:
            hlts = d.get("highlight")
            if not hlts:
                continue
            txt = "...".join([a for a in list(hlts.items())[0][1]])
            if not is_english(txt.split()):
                ans[d["_id"]] = txt
                continue

            txt = d["_source"][fieldnm]
            txt = re.sub(r"[\r\n]", " ", txt, flags=re.IGNORECASE | re.MULTILINE)
            txts = []
            for t in re.split(r"[.?!;\n]", txt):
                for w in keywords:
                    t = re.sub(r"(^|[ .?/'\"\(\)!,:;-])(%s)([ .?/'\"\(\)!,:;-])" % re.escape(w), r"\1<em>\2</em>\3", t, flags=re.IGNORECASE | re.MULTILINE)
                if not re.search(r"<em>[^<>]+</em>", t, flags=re.IGNORECASE | re.MULTILINE):
                    continue
                txts.append(t)
            ans[d["_id"]] = "...".join(txts) if txts else "...".join([a for a in list(hlts.items())[0][1]])

        return ans

    def get_aggregation(self, res, fieldnm: str):
        """
        概述：
            获取`OSConnection.get_aggregation`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `res`：参数 `res`，含义以当前调用链约定为准。
        - `fieldnm`：参数 `fieldnm`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现一致的处理结果。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        agg_field = "aggs_" + fieldnm
        if "aggregations" not in res or agg_field not in res["aggregations"]:
            return list()
        bkts = res["aggregations"][agg_field]["buckets"]
        return [(b["key"], b["doc_count"]) for b in bkts]

    """
    SQL
    """

    def sql(self, sql: str, fetch_size: int, format: str):
        """
        概述：
            执行`OSConnection.sql`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `sql`：参数 `sql`，含义以当前调用链约定为准。
        - `fetch_size`：参数 `fetch_size`，含义以当前调用链约定为准。
        - `format`：参数 `format`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        logger.debug(f"OSConnection.sql get sql: {sql}")
        sql = re.sub(r"[ `]+", " ", sql)
        sql = sql.replace("%", "")
        replaces = []
        for r in re.finditer(r" ([a-z_]+_l?tks)( like | ?= ?)'([^']+)'", sql):
            fld, v = r.group(1), r.group(3)
            match = " MATCH({}, '{}', 'operator=OR;minimum_should_match=30%') ".format(fld, rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(v)))
            replaces.append(("{}{}'{}'".format(r.group(1), r.group(2), r.group(3)), match))

        for p, r in replaces:
            sql = sql.replace(p, r, 1)
        logger.debug(f"OSConnection.sql to os: {sql}")

        for i in range(ATTEMPT_TIME):
            try:
                res = self.os.sql.query(body={"query": sql, "fetch_size": fetch_size}, format=format, request_timeout="2s")
                return res
            except ConnectionTimeout:
                logger.exception("OSConnection.sql timeout")
                continue
            except Exception:
                logger.exception("OSConnection.sql got exception")
                return None
        logger.error(f"OSConnection.sql timeout for {ATTEMPT_TIME} times!")
        return None
