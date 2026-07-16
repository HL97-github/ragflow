"""
================================================================================
面向 RAGFlow 迁移场景的 Elasticsearch 8+ 客户端封装。
================================================================================

【这个文件是干什么的？】
  面向 RAGFlow 迁移场景的 Elasticsearch 8+ 客户端封装。
  该模块对常用 ES 操作做了轻量包装，便于迁移流程统一访问索引、文档、Mapping、聚合与分页读取能力。
  文件重点服务于把 Elasticsearch 中的数据与 Schema 迁移到 OceanBase 的命令行工具，而不是提供完整通用的 ES SDK 抽象。
  这里保留的接口以迁移所需的查询、统计、样本读取和深分页遍历为主。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import logging
from typing import Any, Iterator

from elasticsearch import Elasticsearch

logger = logging.getLogger(__name__)


class ESClient:
    """封装 RAGFlow 迁移所需的 Elasticsearch 操作。"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9200,
        username: str | None = None,
        password: str | None = None,
        api_key: str | None = None,
        use_ssl: bool = False,
        verify_certs: bool = True,
    ):
        """
        初始化 ES 客户端。

        Args:
            host: ES 主机地址。
            port: ES 端口。
            username: Basic Auth 用户名。
            password: Basic Auth 密码。
            api_key: 用于认证的 API Key。
            use_ssl: 是否使用 SSL。
            verify_certs: 是否校验证书。
        """
        self.host = host
        self.port = port

        # 组装连接 URL。
        scheme = "https" if use_ssl else "http"
        url = f"{scheme}://{host}:{port}"

        # 组装连接参数。
        conn_args: dict[str, Any] = {
            "hosts": [url],
            "verify_certs": verify_certs,
        }

        if api_key:
            conn_args["api_key"] = api_key
        elif username and password:
            conn_args["basic_auth"] = (username, password)

        self.client = Elasticsearch(**conn_args)
        logger.info(f"Connected to Elasticsearch at {url}")

    def health_check(self) -> dict[str, Any]:
        """检查集群健康状态。"""
        return self.client.cluster.health().body

    def get_cluster_info(self) -> dict[str, Any]:
        """获取集群信息。"""
        return self.client.info().body

    def list_indices(self, pattern: str = "*") -> list[str]:
        """列出匹配指定模式的全部索引。"""
        response = self.client.indices.get(index=pattern)
        return list(response.keys())

    def list_ragflow_indices(self) -> list[str]:
        """
        列出全部 RAGFlow 相关索引。

        Returns:
            按名称排序后的 RAGFlow 索引列表。
        """
        try:
            # 获取全部 `ragflow_*` 索引。
            ragflow_indices = self.list_indices("ragflow_*")
            return sorted(ragflow_indices)
        except Exception:
            # 没有匹配索引时返回空列表。
            return []

    def get_index_mapping(self, index_name: str) -> dict[str, Any]:
        """
        获取索引 Mapping。

        Args:
            index_name: 索引名称。

        Returns:
            索引 Mapping 字典。
        """
        response = self.client.indices.get_mapping(index=index_name)
        return response[index_name]["mappings"]

    def get_index_settings(self, index_name: str) -> dict[str, Any]:
        """获取索引配置。"""
        response = self.client.indices.get_settings(index=index_name)
        return response[index_name]["settings"]

    def count_documents(self, index_name: str) -> int:
        """统计索引中的文档数量。"""
        response = self.client.count(index=index_name)
        return response["count"]

    def count_documents_with_filter(self, index_name: str, filters: dict[str, Any]) -> int:
        """
        按过滤条件统计文档数量。

        Args:
            index_name: 索引名称。
            filters: 过滤条件，例如 `{"kb_id": "xxx"}`。

        Returns:
            匹配文档数。
        """
        # 按过滤条件组装 bool 查询。
        must_clauses = []
        for field, value in filters.items():
            if isinstance(value, list):
                must_clauses.append({"terms": {field: value}})
            else:
                must_clauses.append({"term": {field: value}})

        query = {"bool": {"must": must_clauses}} if must_clauses else {"match_all": {}}

        response = self.client.count(index=index_name, query=query)
        return response["count"]

    def aggregate_field(
        self,
        index_name: str,
        field: str,
        size: int = 10000,
    ) -> dict[str, Any]:
        """
        聚合字段取值，例如获取全部唯一的 `kb_id`。

        Args:
            index_name: 索引名称。
            field: 需要聚合的字段。
            size: 返回桶的最大数量。

        Returns:
            包含聚合桶的结果字典。
        """
        response = self.client.search(
            index=index_name,
            size=0,
            aggs={
                "field_values": {
                    "terms": {
                        "field": field,
                        "size": size,
                    }
                }
            },
        )
        return response["aggregations"]["field_values"]

    def scroll_documents(
        self,
        index_name: str,
        batch_size: int = 1000,
        query: dict[str, Any] | None = None,
        sort_field: str = "_doc",
    ) -> Iterator[list[dict[str, Any]]]:
        """
        使用 `search_after` 遍历索引中的全部文档。

        Args:
            index_name: 索引名称。
            batch_size: 每批文档数量。
            query: 可选查询过滤条件。
            sort_field: 排序字段，默认使用 `_doc` 以提升效率。

        Yields:
            按批次返回的文档列表。
        """
        search_body: dict[str, Any] = {
            "size": batch_size,
            "sort": [{sort_field: "asc"}, {"_id": "asc"}],
        }

        if query:
            search_body["query"] = query
        else:
            search_body["query"] = {"match_all": {}}

        # 首次查询。
        response = self.client.search(index=index_name, body=search_body)
        hits = response["hits"]["hits"]

        while hits:
            # 提取带 `_id` 的文档内容。
            documents = []
            for hit in hits:
                doc = hit["_source"].copy()
                doc["_id"] = hit["_id"]
                if "_score" in hit:
                    doc["_score"] = hit["_score"]
                documents.append(doc)

            yield documents

            # 判断是否还有更多结果。
            if len(hits) < batch_size:
                break

            # 取最后一条记录的 `search_after` 游标。
            search_after = hits[-1]["sort"]
            search_body["search_after"] = search_after

            response = self.client.search(index=index_name, body=search_body)
            hits = response["hits"]["hits"]

    def get_document(self, index_name: str, doc_id: str) -> dict[str, Any] | None:
        """按文档 ID 获取单条记录。"""
        try:
            response = self.client.get(index=index_name, id=doc_id)
            doc = response["_source"].copy()
            doc["_id"] = response["_id"]
            return doc
        except Exception:
            return None

    def get_sample_documents(
        self,
        index_name: str,
        size: int = 10,
        query: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        从索引中读取示例文档。

        Args:
            index_name: 索引名称。
            size: 示例条数。
            query: 可选查询过滤条件。
        """
        search_body = {"query": query if query else {"match_all": {}}, "size": size}

        response = self.client.search(index=index_name, body=search_body)
        documents = []
        for hit in response["hits"]["hits"]:
            doc = hit["_source"].copy()
            doc["_id"] = hit["_id"]
            documents.append(doc)
        return documents

    def get_document_ids(
        self,
        index_name: str,
        size: int = 1000,
        query: dict[str, Any] | None = None,
    ) -> list[str]:
        """获取文档 ID 列表。"""
        search_body = {
            "query": query if query else {"match_all": {}},
            "size": size,
            "_source": False,
        }

        response = self.client.search(index=index_name, body=search_body)
        return [hit["_id"] for hit in response["hits"]["hits"]]

    def close(self):
        """关闭 ES 客户端连接。"""
        self.client.close()
        logger.info("Elasticsearch connection closed")
