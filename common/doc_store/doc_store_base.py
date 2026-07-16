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
文档存储抽象基类与查询表达式
================================================================================

【这个文件是干什么的？】
  这个文件定义了文档存储层的公共数据结构和抽象接口，包括稀疏向量、
  多种检索表达式、排序表达式，以及所有文档存储后端都要遵守的
  `DocStoreConnection` 抽象基类。

【在项目中的角色】
  - 它是 `common/doc_store/` 里最底层、最核心的接口定义文件。
  - Elasticsearch、Infinity、OceanBase 的连接实现都要继承这里的基类。
  - 上层业务因此可以面向统一接口编程，而不用直接耦合某一种数据库 SDK。

【几个初学者需要知道的概念】
  - 文档存储：这里保存的不只是文本，还包括向量、标签、元数据等检索所需信息。
  - 向量检索后端：把查询向量和文档向量做相似度比较，找出最相关内容。
  - 连接池：预先维护一组数据库连接，避免每次请求都重新建连。
  - base 抽象：先规定“应该提供哪些方法”，具体细节交给不同后端实现。

【谁调用它？】
  - `common.doc_store.es_conn_base`
  - `common.doc_store.infinity_conn_base`
  - `common.doc_store.ob_conn_base`
  - 所有需要构造检索表达式或消费统一检索结果的上层模块。
================================================================================
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

DEFAULT_MATCH_VECTOR_TOPN = 10
DEFAULT_MATCH_SPARSE_TOPN = 10
VEC = list | np.ndarray


@dataclass
class SparseVector:
    """稀疏向量表示。

    `indices` 保存非零位置，`values` 保存对应数值。
    某些调用场景只关心位置，因此允许 `values` 为 `None`。
    """

    indices: list[int]
    values: list[float] | list[int] | None = None

    def __post_init__(self):
        """确保位置和值的长度一致。"""
        assert (self.values is None) or (len(self.indices) == len(self.values))

    def to_dict_old(self):
        """转换为旧格式字典，兼容仍然使用 `indices + values` 的调用方。"""
        d = {"indices": self.indices}
        if self.values is not None:
            d["values"] = self.values
        return d

    def to_dict(self):
        """转换为 `{位置: 值}` 的字典形式。"""
        if self.values is None:
            raise ValueError("SparseVector.values is None")
        result = {}
        for i, v in zip(self.indices, self.values):
            result[str(i)] = v
        return result

    @staticmethod
    def from_dict(d):
        """从字典恢复稀疏向量对象。"""
        return SparseVector(d["indices"], d.get("values"))

    def __str__(self):
        return f"SparseVector(indices={self.indices}{'' if self.values is None else f', values={self.values}'})"

    def __repr__(self):
        return str(self)


class MatchTextExpr:
    """文本匹配表达式。"""

    def __init__(
        self,
        fields: list[str],
        matching_text: str,
        topn: int,
        extra_options: dict | None = None,
    ):
        self.fields = fields
        self.matching_text = matching_text
        self.topn = topn
        self.extra_options = extra_options


class MatchDenseExpr:
    """稠密向量匹配表达式。"""

    def __init__(
        self,
        vector_column_name: str,
        embedding_data: VEC,
        embedding_data_type: str,
        distance_type: str,
        topn: int = DEFAULT_MATCH_VECTOR_TOPN,
        extra_options: dict | None = None,
    ):
        self.vector_column_name = vector_column_name
        self.embedding_data = embedding_data
        self.embedding_data_type = embedding_data_type
        self.distance_type = distance_type
        self.topn = topn
        self.extra_options = extra_options


class MatchSparseExpr:
    """稀疏向量匹配表达式。"""

    def __init__(
        self,
        vector_column_name: str,
        sparse_data: SparseVector | dict,
        distance_type: str,
        topn: int,
        opt_params: dict | None = None,
    ):
        self.vector_column_name = vector_column_name
        self.sparse_data = sparse_data
        self.distance_type = distance_type
        self.topn = topn
        self.opt_params = opt_params


class MatchTensorExpr:
    """张量检索表达式。"""

    def __init__(
        self,
        column_name: str,
        query_data: VEC,
        query_data_type: str,
        topn: int,
        extra_option: dict | None = None,
    ):
        self.column_name = column_name
        self.query_data = query_data
        self.query_data_type = query_data_type
        self.topn = topn
        self.extra_option = extra_option


class FusionExpr:
    """多路召回结果融合表达式。"""

    def __init__(self, method: str, topn: int, fusion_params: dict | None = None):
        self.method = method
        self.topn = topn
        self.fusion_params = fusion_params


MatchExpr = MatchTextExpr | MatchDenseExpr | MatchSparseExpr | MatchTensorExpr | FusionExpr


class OrderByExpr:
    """排序表达式构造器。"""

    def __init__(self):
        self.fields = list()

    def asc(self, field: str):
        """追加一个升序字段。"""
        self.fields.append((field, 0))
        return self

    def desc(self, field: str):
        """追加一个降序字段。"""
        self.fields.append((field, 1))
        return self

    def fields(self):
        return self.fields


class DocStoreConnection(ABC):
    """
    文档存储连接抽象基类。

    所有具体后端都应该实现这里定义的方法，这样上层业务才能用统一接口
    操作文档存储，而不必关心底层到底是 Elasticsearch、Infinity 还是 OceanBase。
    """

    @abstractmethod
    def db_type(self) -> str:
        """
        返回当前后端类型。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def health(self) -> dict:
        """
        返回后端健康状态。
        """
        raise NotImplementedError("Not implemented")

    """
    索引 / 表操作
    """

    @abstractmethod
    def create_idx(self, index_name: str, dataset_id: str, vector_size: int, parser_id: str = None):
        """
        创建索引或表。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def delete_idx(self, index_name: str, dataset_id: str):
        """
        删除指定索引或表。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def index_exist(self, index_name: str, dataset_id: str) -> bool:
        """
        检查指定索引或表是否存在。
        """
        raise NotImplementedError("Not implemented")

    """
    CRUD 操作
    """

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
        """
        按给定过滤条件和匹配表达式执行检索，并返回命中文档。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get(self, data_id: str, index_name: str, dataset_ids: list[str]) -> dict | None:
        """
        按 ID 获取单条切片或文档记录。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def insert(self, rows: list[dict], index_name: str, dataset_id: str = None) -> list[str]:
        """
        批量插入或更新记录。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def update(self, condition: dict, new_value: dict, index_name: str, dataset_id: str) -> bool:
        """
        按过滤条件批量更新记录。
        """
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def delete(self, condition: dict, index_name: str, dataset_id: str) -> int:
        """
        按过滤条件删除记录，并返回删除数量。
        """
        raise NotImplementedError("Not implemented")

    """
    检索结果辅助方法
    """

    @abstractmethod
    def get_total(self, res):
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_doc_ids(self, res):
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_fields(self, res, fields: list[str]) -> dict[str, dict]:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_highlight(self, res, keywords: list[str], field_name: str):
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get_aggregation(self, res, field_name: str):
        raise NotImplementedError("Not implemented")

    """
    SQL
    """

    @abstractmethod
    def sql(self, sql: str, fetch_size: int, format: str):
        """
        执行由 text-to-sql 生成的查询语句。
        """
        raise NotImplementedError("Not implemented")
