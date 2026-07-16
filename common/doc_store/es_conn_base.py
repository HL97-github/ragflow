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
Elasticsearch 文档存储基类
================================================================================

【这个文件是干什么的？】
  这个文件封装了 Elasticsearch 作为文档存储后端时的公共逻辑，包括建索引、
  健康检查、元数据索引维护、结果解析、SQL 转换执行等。真正的具体检索实现
  还会在子类里继续补充。

【在项目中的角色】
  - 它是 Elasticsearch 后端的基础实现层。
  - 通过继承 `DocStoreConnection`，把 ES 的接口适配成项目统一的文档存储抽象。
  - 上层业务不需要直接面对 Elasticsearch SDK，而是通过这里暴露的方法访问。

【几个初学者需要知道的概念】
  - Elasticsearch：一种常见的检索后端，支持倒排全文检索、聚合分析和向量检索。
  - 文档存储：这里的“文档”一般指切片、元数据、向量等可检索记录。
  - 索引：ES 里最核心的存储单位，类似“表”，但更偏搜索引擎语义。
  - base 抽象：把公共逻辑放在基类里，具体搜索策略由子类实现。

【谁调用它？】
  - Elasticsearch 相关的具体连接实现子类。
  - 上层知识库、检索、对话服务等通过统一文档存储接口间接调用它。
================================================================================
"""
import logging
import re
import json
import time
import os
from abc import abstractmethod

from elasticsearch import BadRequestError, NotFoundError
from elasticsearch_dsl import Index
from elastic_transport import ConnectionTimeout
from elasticsearch.client import IndicesClient
from common.file_utils import get_project_base_directory
from common.misc_utils import convert_bytes
from common.doc_store.doc_store_base import DocStoreConnection, OrderByExpr, MatchExpr
from rag.nlp import is_english, rag_tokenizer
from common import settings

ATTEMPT_TIME = 2


class ESConnectionBase(DocStoreConnection):
    """Elasticsearch 文档存储基类。"""

    def __init__(self, mapping_file_name: str = "mapping.json", logger_name: str = "ragflow.es_conn"):
        from common.doc_store.es_conn_pool import ES_CONN

        self.logger = logging.getLogger(logger_name)

        self.info = {}
        self.logger.info(f"Use Elasticsearch {settings.ES['hosts']} as the doc engine.")
        self.es = ES_CONN.get_conn()
        fp_mapping = os.path.join(get_project_base_directory(), "conf", mapping_file_name)
        if not os.path.exists(fp_mapping):
            msg = f"Elasticsearch mapping file not found at {fp_mapping}"
            self.logger.error(msg)
            raise Exception(msg)
        with open(fp_mapping, "r") as f:
            self.mapping = json.load(f)
        self.logger.info(f"Elasticsearch {settings.ES['hosts']} is healthy.")

    def _connect(self):
        from common.doc_store.es_conn_pool import ES_CONN

        if self.es.ping():
            return True
        self.es = ES_CONN.refresh_conn()
        return True

    """
    数据库基础操作
    """

    def db_type(self) -> str:
        return "elasticsearch"

    def health(self) -> dict:
        health_dict = dict(self.es.cluster.health())
        health_dict["type"] = "elasticsearch"
        return health_dict

    def get_cluster_stats(self):
        """
        获取集群统计信息。

        如果想看 Elasticsearch 原始返回，可手动执行：
        `curl -XGET "http://{es_host}/_cluster/stats" -H "kbn-xsrf: reporting"`。
        """
        raw_stats = self.es.cluster.stats()
        self.logger.debug(f"ESConnection.get_cluster_stats: {raw_stats}")
        try:
            res = {"cluster_name": raw_stats["cluster_name"], "status": raw_stats["status"]}
            indices_status = raw_stats["indices"]
            res.update({"indices": indices_status["count"], "indices_shards": indices_status["shards"]["total"]})
            doc_info = indices_status["docs"]
            res.update({"docs": doc_info["count"], "docs_deleted": doc_info["deleted"]})
            store_info = indices_status["store"]
            res.update({"store_size": convert_bytes(store_info["size_in_bytes"]), "total_dataset_size": convert_bytes(store_info["total_data_set_size_in_bytes"])})
            mappings_info = indices_status["mappings"]
            res.update(
                {
                    "mappings_fields": mappings_info["total_field_count"],
                    "mappings_deduplicated_fields": mappings_info["total_deduplicated_field_count"],
                    "mappings_deduplicated_size": convert_bytes(mappings_info["total_deduplicated_mapping_size_in_bytes"]),
                }
            )
            node_info = raw_stats["nodes"]
            res.update(
                {
                    "nodes": node_info["count"]["total"],
                    "nodes_version": node_info["versions"],
                    "os_mem": convert_bytes(node_info["os"]["mem"]["total_in_bytes"]),
                    "os_mem_used": convert_bytes(node_info["os"]["mem"]["used_in_bytes"]),
                    "os_mem_used_percent": node_info["os"]["mem"]["used_percent"],
                    "jvm_versions": node_info["jvm"]["versions"][0]["vm_version"],
                    "jvm_heap_used": convert_bytes(node_info["jvm"]["mem"]["heap_used_in_bytes"]),
                    "jvm_heap_max": convert_bytes(node_info["jvm"]["mem"]["heap_max_in_bytes"]),
                }
            )
            return res

        except Exception as e:
            self.logger.exception(f"ESConnection.get_cluster_stats: {e}")
            return None

    """
    索引操作
    """

    def create_idx(self, index_name: str, dataset_id: str, vector_size: int, parser_id: str = None):
        # `parser_id` 主要给 Infinity 使用；ES 虽然用不到，但为了统一接口仍然保留。
        if self.index_exist(index_name, dataset_id):
            return True
        try:
            return IndicesClient(self.es).create(index=index_name, settings=self.mapping["settings"], mappings=self.mapping["mappings"])
        except Exception:
            self.logger.exception("ESConnection.createIndex error %s" % index_name)

    def create_doc_meta_idx(self, index_name: str):
        """
        创建文档元数据索引。

        索引名格式：`ragflow_doc_meta_{tenant_id}`
        - 每个租户单独一个元数据索引，用来保存文档级元数据字段。
        """
        if self.index_exist(index_name, ""):
            return True
        try:
            fp_mapping = os.path.join(get_project_base_directory(), "conf", "doc_meta_es_mapping.json")
            if not os.path.exists(fp_mapping):
                self.logger.error(f"Document metadata mapping file not found at {fp_mapping}")
                return False

            with open(fp_mapping, "r") as f:
                doc_meta_mapping = json.load(f)
            return IndicesClient(self.es).create(index=index_name, settings=doc_meta_mapping["settings"], mappings=doc_meta_mapping["mappings"])
        except Exception as e:
            self.logger.exception(f"Error creating document metadata index {index_name}: {e}")

    def refresh_idx(self, index_name: str) -> bool:
        """
        刷新索引，使最近写入的文档立刻可被搜索到。

        服务层应调用这个分发方法，而不是直接访问 `self.es`，
        这样 OpenSearch 和 Elasticsearch 才能对上层暴露统一抽象接口。
        """
        try:
            self.es.indices.refresh(index=index_name)
            return True
        except NotFoundError:
            return False
        except Exception as e:
            self.logger.warning(f"ESConnection.refresh_idx({index_name}) failed: {e}")
            return False

    def count_idx(self, index_name: str) -> int:
        """
        返回索引中的文档数量；如果调用失败则返回 `-1`。

        这个方法常用于判断某个租户的元数据索引是否为空，避免做一次完整搜索。
        """
        try:
            response = self.es.count(index=index_name)
            return int(response.get("count", 0))
        except NotFoundError:
            return 0
        except Exception as e:
            self.logger.warning(f"ESConnection.count_idx({index_name}) failed: {e}")
            return -1

    def replace_meta_fields(self, index_name: str, doc_id: str, meta_fields: dict) -> bool:
        """
        完整替换单个文档上的 `meta_fields` 对象。

        如果直接用 ES.update 的 `doc` 方式，会对对象字段做深度合并，
        导致本该删掉的旧 key 仍然残留。这里改用脚本赋值，确保新对象整体覆盖旧对象。
        """
        body = {
            "script": {
                "source": "ctx._source.meta_fields = params.meta_fields",
                "params": {"meta_fields": meta_fields},
            }
        }
        try:
            self.es.update(index=index_name, id=doc_id, refresh=True, body=body)
            return True
        except NotFoundError:
            return False
        except Exception as e:
            self.logger.warning(f"ESConnection.replace_meta_fields({index_name}, {doc_id}) failed: {e}")
            return False

    def delete_idx(self, index_name: str, dataset_id: str):
        if len(dataset_id) > 0:
            # 同一租户下的多个知识库共用一个索引，因此删除单个知识库时不能直接删索引。
            return
        try:
            self.es.indices.delete(index=index_name, allow_no_indices=True)
        except NotFoundError:
            pass
        except Exception:
            self.logger.exception("ESConnection.deleteIdx error %s" % index_name)

    def index_exist(self, index_name: str, dataset_id: str = None) -> bool:
        s = Index(index_name, self.es)
        for i in range(ATTEMPT_TIME):
            try:
                return s.exists()
            except ConnectionTimeout:
                self.logger.exception("ES request timeout")
                time.sleep(3)
                self._connect()
                continue
            except Exception as e:
                self.logger.exception(e)
                break
        return False

    """
    CRUD 操作
    """

    def get(self, doc_id: str, index_name: str, dataset_ids: list[str]) -> dict | None:
        for i in range(ATTEMPT_TIME):
            try:
                res = self.es.get(
                    index=index_name,
                    id=doc_id,
                    source=True,
                )
                if str(res.get("timed_out", "")).lower() == "true":
                    raise Exception("Es Timeout.")
                doc = res["_source"]
                doc["id"] = doc_id
                return doc
            except NotFoundError:
                return None
            except Exception as e:
                self.logger.exception(f"ESConnection.get({doc_id}) got exception")
                raise e
        self.logger.error(f"ESConnection.get timeout for {ATTEMPT_TIME} times!")
        raise Exception("ESConnection.get timeout.")

    @abstractmethod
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
        dataset_ids: list[str],
        agg_fields: list[str] | None = None,
        rank_feature: dict | None = None,
    ):
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def insert(self, documents: list[dict], index_name: str, dataset_id: str = None) -> list[str]:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def update(self, condition: dict, new_value: dict, index_name: str, dataset_id: str) -> bool:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def delete(self, condition: dict, index_name: str, dataset_id: str) -> int:
        raise NotImplementedError("Not implemented")

    """
    检索结果辅助方法
    """

    def get_total(self, res):
        if isinstance(res["hits"]["total"], type({})):
            return res["hits"]["total"]["value"]
        return res["hits"]["total"]

    def get_doc_ids(self, res):
        return [d["_id"] for d in res["hits"]["hits"]]

    def get_scores(self, res) -> dict[str, float]:
        """
        把命中结果的 `_id` 映射到原始 `_score`。

        这常用于恢复纯 KNN 检索返回的余弦相似度，避免把 chunk 向量本身再从索引里取出。
        """
        out = {}
        for d in res.get("hits", {}).get("hits", []):
            doc_id = d.get("_id")
            if doc_id is None:
                continue
            score = d.get("_score")
            out[doc_id] = float(score) if score is not None else 0.0
        return out

    def _get_source(self, res):
        rr = []
        for d in res["hits"]["hits"]:
            d["_source"]["id"] = d["_id"]
            d["_source"]["_score"] = d["_score"]
            rr.append(d["_source"])
        return rr

    @abstractmethod
    def get_fields(self, res, fields: list[str]) -> dict[str, dict]:
        raise NotImplementedError("Not implemented")

    def get_highlight(self, res, keywords: list[str], field_name: str):
        ans = {}
        for d in res["hits"]["hits"]:
            highlights = d.get("highlight")
            if not highlights:
                continue
            txt = "...".join([a for a in list(highlights.items())[0][1]])
            if not is_english(txt.split()):
                ans[d["_id"]] = txt
                continue

            txt = d["_source"][field_name]
            txt = re.sub(r"[\r\n]", " ", txt, flags=re.IGNORECASE | re.MULTILINE)
            txt_list = []
            for t in re.split(r"[.?!;\n]", txt):
                for w in keywords:
                    t = re.sub(r"(^|[ .?/'\"\(\)!,:;-])(%s)([ .?/'\"\(\)!,:;-])" % re.escape(w), r"\1<em>\2</em>\3", t, flags=re.IGNORECASE | re.MULTILINE)
                if not re.search(r"<em>[^<>]+</em>", t, flags=re.IGNORECASE | re.MULTILINE):
                    continue
                txt_list.append(t)
            ans[d["_id"]] = "...".join(txt_list) if txt_list else "...".join([a for a in list(highlights.items())[0][1]])

        return ans

    def get_aggregation(self, res, field_name: str):
        agg_field = "aggs_" + field_name
        if "aggregations" not in res or agg_field not in res["aggregations"]:
            return list()
        buckets = res["aggregations"][agg_field]["buckets"]
        return [(b["key"], b["doc_count"]) for b in buckets]

    """
    SQL
    """

    def sql(self, sql: str, fetch_size: int, format: str):
        self.logger.debug(f"ESConnection.sql get sql: {sql}")
        sql = re.sub(r"[ `]+", " ", sql)
        sql = sql.replace("%", "")
        replaces = []
        for r in re.finditer(r" ([a-z_]+_l?tks)( like | ?= ?)'([^']+)'", sql):
            fld, v = r.group(1), r.group(3)
            match = " MATCH({}, '{}', 'operator=OR;minimum_should_match=30%') ".format(fld, rag_tokenizer.fine_grained_tokenize(rag_tokenizer.tokenize(v)))
            replaces.append(("{}{}'{}'".format(r.group(1), r.group(2), r.group(3)), match))

        for p, r in replaces:
            sql = sql.replace(p, r, 1)
        self.logger.debug(f"ESConnection.sql to es: {sql}")

        for i in range(ATTEMPT_TIME):
            try:
                res = self.es.sql.query(body={"query": sql, "fetch_size": fetch_size}, format=format, request_timeout="2s")
                return res
            except ConnectionTimeout:
                self.logger.exception("ES request timeout")
                time.sleep(3)
                self._connect()
                continue
            except BadRequestError as e:
                # LLM 生成的 SQL 经常会引用不存在的列
                # （例如 unknown_column / verification_exception）。
                # `api/db/services/dialog_service.py` 里的 `use_sql` 会接住这个异常，
                # 再把错误回喂给 LLM 或回退到向量检索，因此这里不适合打完整 ERROR 级堆栈。
                self.logger.warning(f"ESConnection.sql rejected by ES (likely invalid LLM-generated SQL). SQL:\n{sql}\nError: {e}")
                raise Exception(f"SQL error: {e}\n\nSQL: {sql}")
            except Exception as e:
                self.logger.exception(f"ESConnection.sql got exception. SQL:\n{sql}")
                raise Exception(f"SQL error: {e}\n\nSQL: {sql}")
        self.logger.error(f"ESConnection.sql timeout for {ATTEMPT_TIME} times!")
        return None
