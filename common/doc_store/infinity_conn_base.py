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
Infinity 文档存储基类
================================================================================

【这个文件是干什么的？】
  这个文件封装了 Infinity 作为文档存储 / 向量检索后端时的公共逻辑，包括数据库迁移、
  表与索引创建、条件拼接、结果处理、聚合补偿、SQL 执行等。具体检索细节仍会由
  子类继续扩展。

【在项目中的角色】
  - 它是 Infinity 后端的核心基础层。
  - 它把项目统一的 `DocStoreConnection` 抽象适配到 Infinity SDK。
  - 上层知识库、检索与对话服务可以通过统一接口使用 Infinity，而不用直接理解底层实现。

【几个初学者需要知道的概念】
  - Infinity：项目支持的一种向量检索后端，既能存结构化字段，也支持向量与全文索引。
  - 连接池：通过 `infinity_conn_pool.py` 维护可复用连接，减少重复建连开销。
  - 元数据竞争：多个进程同时建表 / 建索引时，底层 RocksDB catalog 可能发生争用。
  - base 抽象：把公共能力放在基类里，差异化检索逻辑交给子类补充。

【谁调用它？】
  - Infinity 相关的具体连接实现子类。
  - 上层所有通过统一文档存储接口访问 Infinity 的业务逻辑。
================================================================================
"""
import logging
import os
import random
import re
import json
import time
from abc import abstractmethod
from typing import Callable, TypeVar

import infinity
from infinity.common import ConflictType
from infinity.index import IndexInfo, IndexType
from infinity.errors import ErrorCode
import pandas as pd
from common.file_utils import get_project_base_directory
from rag.nlp import is_english
from common import settings
from common.doc_store.doc_store_base import DocStoreConnection, MatchExpr, OrderByExpr


# 同一个 Infinity 实例上并发执行 CREATE/DROP TABLE 时，可能争抢
# Infinity 基于 RocksDB 的 catalog 计数器（例如 `db|1|next_table_id`）。
# 两个写入方若同时命中这个计数器，Infinity 不会等待锁，而是直接抛出
# 9003 / "Resource busy"，把本来可恢复的并发场景暴露成用户可见失败
# （例如两个用户同时创建知识库、批量导入、多副本部署等）。
#
# 因此这里会在元数据路径（CREATE TABLE / CREATE INDEX / DROP TABLE）
# 遇到这个特定错误时做带抖动的指数退避重试。由于包裹的调用本身已经使用
# `ConflictType.Ignore`，所以重试是幂等的。重试次数也被刻意限制，避免真实故障
# 被无限掩盖。
#
# 可通过环境变量调节：
#   INFINITY_META_RETRY_MAX           默认 5
#   INFINITY_META_RETRY_BASE_DELAY_MS 默认 50

_T = TypeVar("_T")

# Infinity 的 9003 错误码表示 RocksDB 事务争用。
# 目前 SDK 的 `ErrorCode` 枚举还没有这个常量，所以这里先保留字面量。
_INFINITY_RESOURCE_BUSY_CODE = 9003


def _int_env(name: str, default: int) -> int:
    """从环境变量安全读取整数。

    如果像 `INFINITY_META_RETRY_MAX=` 这样配置成空字符串，或者填入了非数字值，
    模块导入阶段原本会直接抛出 `ValueError`，导致整个后端 worker 起不来。
    这里改为记录日志并回退到默认值。
    """
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Ignoring invalid %s=%r, falling back to %d",
            name,
            raw,
            default,
        )
        return default


_META_RETRY_MAX = _int_env("INFINITY_META_RETRY_MAX", 5)
_META_RETRY_BASE_DELAY_MS = _int_env("INFINITY_META_RETRY_BASE_DELAY_MS", 50)


def _is_meta_contention_error(exc: BaseException) -> bool:
    """判断异常是否属于 RocksDB 元数据计数器的“资源忙”争用错误。

    优先读取 SDK 暴露的数值错误码；若老版本 SDK 只返回 tuple 或普通字符串，
    再退化到基于异常文本的匹配。
    """
    code = getattr(exc, "error_code", None)
    if code is None:
        # 某些 Infinity SDK 路径会直接抛出 `Exception((9003, "..."))`，
        # 此时错误码放在 `args[0]` 里。
        args = getattr(exc, "args", None)
        if args and isinstance(args, tuple) and args:
            code = args[0]
    if code == _INFINITY_RESOURCE_BUSY_CODE:
        return True
    msg = str(exc)
    return "Resource busy" in msg and "rocksdb" in msg.lower()


def _retry_on_meta_contention(
    op_name: str,
    operation: Callable[[], _T],
    *,
    logger: logging.Logger | None = None,
    max_attempts: int = _META_RETRY_MAX,
    base_delay_ms: int = _META_RETRY_BASE_DELAY_MS,
) -> _T:
    """执行操作，并在 RocksDB “资源忙”错误上自动重试。

    这里使用带 ±50% 抖动的指数退避，避免大量 worker 同时重试时形成“惊群”。
    如果异常并不是 `_is_meta_contention_error()` 识别的争用错误，就立即抛出，
    让真正的问题尽快暴露出来。
    """
    log = logger or logging.getLogger(__name__)
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return operation()
        except Exception as exc:
            if not _is_meta_contention_error(exc):
                raise
            last_exc = exc
            if attempt == max_attempts - 1:
                break
            base = (base_delay_ms / 1000.0) * (2**attempt)
            sleep_for = base + random.uniform(0, base * 0.5)
            log.info(
                "INFINITY meta contention on %s (attempt %d/%d), retrying in %.3fs: %s",
                op_name,
                attempt + 1,
                max_attempts,
                sleep_for,
                exc,
            )
            time.sleep(sleep_for)
    log.warning(
        "INFINITY meta contention on %s exhausted %d attempts: %s",
        op_name,
        max_attempts,
        last_exc,
    )
    assert last_exc is not None
    raise last_exc


class InfinityConnectionBase(DocStoreConnection):
    """Infinity 文档存储基类。"""

    def __init__(self, mapping_file_name: str = "infinity_mapping.json", logger_name: str = "ragflow.infinity_conn", table_name_prefix: str = "ragflow_"):
        from common.doc_store.infinity_conn_pool import INFINITY_CONN

        self.dbName = settings.INFINITY.get("db_name", "default_db")
        self.mapping_file_name = mapping_file_name
        self.logger = logging.getLogger(logger_name)
        self.table_name_prefix = table_name_prefix
        infinity_uri = settings.INFINITY["uri"]
        if ":" in infinity_uri:
            host, port = infinity_uri.split(":")
            infinity_uri = infinity.common.NetworkAddress(host, int(port))
        self.connPool = None
        self.logger.info(f"Use Infinity {infinity_uri} as the doc engine.")
        conn_pool = INFINITY_CONN.get_conn_pool()
        for _ in range(24):
            try:
                inf_conn = conn_pool.get_conn()
                res = inf_conn.show_current_node()
                if res.error_code == ErrorCode.OK and res.server_status in ["started", "alive"]:
                    self._migrate_db(inf_conn)
                    self.connPool = conn_pool
                    conn_pool.release_conn(inf_conn)
                    break
                conn_pool.release_conn(inf_conn)
                self.logger.warning(f"Infinity status: {res.server_status}. Waiting Infinity {infinity_uri} to be healthy.")
                time.sleep(5)
            except Exception as e:
                conn_pool = INFINITY_CONN.refresh_conn_pool()
                self.logger.warning(f"{str(e)}. Waiting Infinity {infinity_uri} to be healthy.")
                time.sleep(5)
        if self.connPool is None:
            msg = f"Infinity {infinity_uri} is unhealthy in 120s."
            self.logger.error(msg)
            raise Exception(msg)
        self.logger.info(f"Infinity {infinity_uri} is healthy.")

    def _migrate_db(self, inf_conn):
        inf_db = inf_conn.create_database(self.dbName, ConflictType.Ignore)
        fp_mapping = os.path.join(get_project_base_directory(), "conf", self.mapping_file_name)
        if not os.path.exists(fp_mapping):
            raise Exception(f"Mapping file not found at {fp_mapping}")
        with open(fp_mapping) as f:
            schema = json.load(f)
        table_names = inf_db.list_tables().table_names
        for table_name in table_names:
            if not table_name.startswith(self.table_name_prefix):
                # 只处理本项目创建的表。
                continue
            inf_table = inf_db.get_table(table_name)
            index_names = inf_table.list_indexes().index_names
            if "q_vec_idx" not in index_names:
                # 没有项目约定的向量索引，说明不是这里维护的表。
                continue
            column_names = inf_table.show_columns()["name"]
            column_names = set(column_names)
            for field_name, field_info in schema.items():
                is_new_column = field_name not in column_names
                if is_new_column:
                    res = inf_table.add_columns({field_name: field_info})
                    assert res.error_code == infinity.ErrorCode.OK
                    self.logger.info(f"INFINITY added following column to table {table_name}: {field_name} {field_info}")

                if field_info["type"] == "varchar" and "analyzer" in field_info:
                    analyzers = field_info["analyzer"]
                    if isinstance(analyzers, str):
                        analyzers = [analyzers]
                    for analyzer in analyzers:
                        inf_table.create_index(
                            f"ft_{re.sub(r'[^a-zA-Z0-9]', '_', field_name)}_{re.sub(r'[^a-zA-Z0-9]', '_', analyzer)}",
                            IndexInfo(field_name, IndexType.FullText, {"ANALYZER": analyzer}),
                            ConflictType.Ignore,
                        )

                if "index_type" in field_info:
                    index_config = field_info["index_type"]
                    if isinstance(index_config, str) and index_config == "secondary":
                        inf_table.create_index(
                            f"sec_{field_name}",
                            IndexInfo(field_name, IndexType.Secondary),
                            ConflictType.Ignore,
                        )
                        self.logger.info(f"INFINITY created secondary index sec_{field_name} for field {field_name}")
                    elif isinstance(index_config, dict):
                        if index_config.get("type") == "secondary":
                            params = {}
                            if "cardinality" in index_config:
                                params = {"cardinality": index_config["cardinality"]}
                            inf_table.create_index(
                                f"sec_{field_name}",
                                IndexInfo(field_name, IndexType.Secondary, params),
                                ConflictType.Ignore,
                            )
                            self.logger.info(f"INFINITY created secondary index sec_{field_name} for field {field_name} with params {params}")

    """
    DataFrame 与字段转换
    """

    @staticmethod
    @abstractmethod
    def field_keyword(field_name: str):
        # 判断字段是否属于 keyword 类型，例如 `*_kwd` 这类标签字段。
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def convert_select_fields(self, output_fields: list[str]) -> list[str]:
        # 去掉字段名里的 `_kwd`、`_tks`、`_sm_tks`、`_with_weight` 等后缀。
        raise NotImplementedError("Not implemented")

    @staticmethod
    @abstractmethod
    def convert_matching_field(field_weight_str: str) -> str:
        # 把匹配字段名转换成 Infinity 实际使用的字段名。
        raise NotImplementedError("Not implemented")

    @staticmethod
    def list2str(lst: str | list, sep: str = " ") -> str:
        if isinstance(lst, str):
            return lst
        return sep.join(lst)

    def equivalent_condition_to_str(self, condition: dict, table_instance=None) -> str | None:
        assert "_id" not in condition
        columns = {}
        if table_instance:
            for n, ty, de, _ in table_instance.show_columns().rows():
                columns[n] = (ty, de)

        def exists(cln):
            nonlocal columns
            assert cln in columns, f"'{cln}' should be in '{columns}'."
            ty, de = columns[cln]
            if ty.lower().find("cha"):
                if not de:
                    de = ""
                return f" {cln}!='{de}' "
            return f"{cln}!={de}"

        cond = list()
        for k, v in condition.items():
            if not isinstance(k, str):
                continue
            if k == "available_int":
                if v == 0:
                    cond.append("available_int=0")
                elif v == 1:
                    cond.append("available_int=1")
                continue
            if not v:
                continue
            if self.field_keyword(k):
                if isinstance(v, list):
                    inCond = list()
                    for item in v:
                        if isinstance(item, str):
                            item = item.replace("'", "''")
                        inCond.append(f"filter_fulltext('{self.convert_matching_field(k)}', '{item}')")
                    if inCond:
                        strInCond = " or ".join(inCond)
                        strInCond = f"({strInCond})"
                        cond.append(strInCond)
                else:
                    escaped_v = str(v).replace("'", "''")
                    cond.append(f"filter_fulltext('{self.convert_matching_field(k)}', '{escaped_v}')")
            elif isinstance(v, list):
                inCond = list()
                for item in v:
                    if isinstance(item, str):
                        item = item.replace("'", "''")
                        inCond.append(f"'{item}'")
                    else:
                        inCond.append(str(item))
                if inCond:
                    strInCond = ", ".join(inCond)
                    strInCond = f"{k} IN ({strInCond})"
                    cond.append(strInCond)
            elif k == "must_not":
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if kk == "exists":
                            cond.append("NOT (%s)" % exists(vv))
            elif isinstance(v, str):
                escaped_v = v.replace("'", "''")
                cond.append(f"{k}='{escaped_v}'")
            elif k == "exists":
                cond.append(exists(v))
            else:
                cond.append(f"{k}={str(v)}")
        return " AND ".join(cond) if cond else "1=1"

    @staticmethod
    def concat_dataframes(df_list: list[pd.DataFrame], select_fields: list[str]) -> pd.DataFrame:
        df_list2 = [df for df in df_list if not df.empty]
        if df_list2:
            return pd.concat(df_list2, axis=0).reset_index(drop=True)

        schema = []
        for field_name in select_fields:
            if field_name == "score()":  # Workaround: fix schema is changed to score()
                schema.append("SCORE")
            elif field_name == "similarity()":  # 兼容 Infinity 返回列名变成 `SIMILARITY` 的情况。
                schema.append("SIMILARITY")
            elif field_name == "row_id()":  # 兼容 Infinity 返回 `row_id` 而不是 `row_id()`。
                schema.append("row_id")
            else:
                schema.append(field_name)
        return pd.DataFrame(columns=schema)

    """
    数据库基础操作
    """

    def db_type(self) -> str:
        return "infinity"

    def health(self) -> dict:
        """
        返回 Infinity 当前节点的健康状态。
        """
        inf_conn = self.connPool.get_conn()
        try:
            res = inf_conn.show_current_node()
            res2 = {
                "type": "infinity",
                "status": "green" if res.error_code == 0 and res.server_status in ["started", "alive"] else "red",
                "error": res.error_msg,
            }
            return res2
        finally:
            self.connPool.release_conn(inf_conn)

    """
    表操作
    """

    def create_idx(self, index_name: str, dataset_id: str, vector_size: int, parser_id: str = None):
        table_name = f"{index_name}_{dataset_id}"
        self.logger.debug(f"CREATE_IDX: Creating table {table_name}, parser_id: {parser_id}")

        inf_conn = self.connPool.get_conn()
        try:
            inf_db = _retry_on_meta_contention(
                f"create_database({self.dbName})",
                lambda: inf_conn.create_database(self.dbName, ConflictType.Ignore),
                logger=self.logger,
            )

            # 使用配置文件里的 schema 定义建表。
            fp_mapping = os.path.join(get_project_base_directory(), "conf", self.mapping_file_name)
            if not os.path.exists(fp_mapping):
                raise Exception(f"Mapping file not found at {fp_mapping}")
            with open(fp_mapping) as f:
                schema = json.load(f)

            if parser_id is not None:
                from common.constants import ParserType

                if parser_id == ParserType.TABLE.value:
                    # 表格解析器会额外写入表格专属字段，因此这里补一个 JSON 列承载它们。
                    schema["chunk_data"] = {"type": "json", "default": "{}"}
                    self.logger.info("Added chunk_data column for TABLE parser")

            vector_name = f"q_{vector_size}_vec"
            schema[vector_name] = {"type": f"vector,{vector_size},float"}
            inf_table = _retry_on_meta_contention(
                f"create_table({table_name})",
                lambda: inf_db.create_table(
                    table_name,
                    schema,
                    ConflictType.Ignore,
                ),
                logger=self.logger,
            )
            _retry_on_meta_contention(
                f"create_index(q_vec_idx, {table_name})",
                lambda: inf_table.create_index(
                    "q_vec_idx",
                    IndexInfo(
                        vector_name,
                        IndexType.Hnsw,
                        {
                            "M": "16",
                            "ef_construction": "50",
                            "metric": "cosine",
                            "encode": "lvq",
                        },
                    ),
                    ConflictType.Ignore,
                ),
                logger=self.logger,
            )
            for field_name, field_info in schema.items():
                if field_info["type"] != "varchar" or "analyzer" not in field_info:
                    continue
                analyzers = field_info["analyzer"]
                if isinstance(analyzers, str):
                    analyzers = [analyzers]
                for analyzer in analyzers:
                    idx_name = f"ft_{re.sub(r'[^a-zA-Z0-9]', '_', field_name)}_{re.sub(r'[^a-zA-Z0-9]', '_', analyzer)}"
                    _retry_on_meta_contention(
                        f"create_index({idx_name}, {table_name})",
                        lambda fn=field_name, an=analyzer, name=idx_name: inf_table.create_index(
                            name,
                            IndexInfo(fn, IndexType.FullText, {"ANALYZER": an}),
                            ConflictType.Ignore,
                        ),
                        logger=self.logger,
                    )

            # 为配置了 `index_type` 的字段补建二级索引。
            for field_name, field_info in schema.items():
                if "index_type" not in field_info:
                    continue
                index_config = field_info["index_type"]
                if isinstance(index_config, str) and index_config == "secondary":
                    _retry_on_meta_contention(
                        f"create_index(sec_{field_name}, {table_name})",
                        lambda fn=field_name: inf_table.create_index(
                            f"sec_{fn}",
                            IndexInfo(fn, IndexType.Secondary),
                            ConflictType.Ignore,
                        ),
                        logger=self.logger,
                    )
                    self.logger.info(f"INFINITY created secondary index sec_{field_name} for field {field_name}")
                elif isinstance(index_config, dict):
                    if index_config.get("type") == "secondary":
                        params = {}
                        if "cardinality" in index_config:
                            params = {"cardinality": index_config["cardinality"]}
                        _retry_on_meta_contention(
                            f"create_index(sec_{field_name}, {table_name})",
                            lambda fn=field_name, p=params: inf_table.create_index(
                                f"sec_{fn}",
                                IndexInfo(fn, IndexType.Secondary, p),
                                ConflictType.Ignore,
                            ),
                            logger=self.logger,
                        )
                        self.logger.info(f"INFINITY created secondary index sec_{field_name} for field {field_name} with params {params}")

            self.logger.info(f"INFINITY created table {table_name}, vector size {vector_size}")
            return True
        finally:
            self.connPool.release_conn(inf_conn)

    def create_doc_meta_idx(self, index_name: str):
        """
        创建文档元数据表。

        表名格式：`ragflow_doc_meta_{tenant_id}`
        - 每个租户一张元数据表，用于保存文档级元数据字段。
        """
        table_name = index_name
        inf_conn = self.connPool.get_conn()
        try:
            inf_db = _retry_on_meta_contention(
                f"create_database({self.dbName})",
                lambda: inf_conn.create_database(self.dbName, ConflictType.Ignore),
                logger=self.logger,
            )
            fp_mapping = os.path.join(get_project_base_directory(), "conf", "doc_meta_infinity_mapping.json")
            if not os.path.exists(fp_mapping):
                self.logger.error(f"Document metadata mapping file not found at {fp_mapping}")
                return False
            with open(fp_mapping) as f:
                schema = json.load(f)
            _retry_on_meta_contention(
                f"create_table({table_name})",
                lambda: inf_db.create_table(
                    table_name,
                    schema,
                    ConflictType.Ignore,
                ),
                logger=self.logger,
            )

            # 为 `id` 和 `kb_id` 建二级索引，提升常见查询性能。
            inf_table = inf_db.get_table(table_name)

            try:
                inf_table.create_index(
                    f"idx_{table_name}_id",
                    IndexInfo("id", IndexType.Secondary),
                    ConflictType.Ignore,
                )
                self.logger.debug(f"INFINITY created secondary index on id for table {table_name}")
            except Exception as e:
                self.logger.warning(f"Failed to create index on id for {table_name}: {e}")

            try:
                inf_table.create_index(
                    f"idx_{table_name}_kb_id",
                    IndexInfo("kb_id", IndexType.Secondary),
                    ConflictType.Ignore,
                )
                self.logger.debug(f"INFINITY created secondary index on kb_id for table {table_name}")
            except Exception as e:
                self.logger.warning(f"Failed to create index on kb_id for {table_name}: {e}")

            # `meta_fields` 常用于元数据过滤，也补一个二级索引。
            try:
                inf_table.create_index(
                    f"idx_{table_name}_meta_fields",
                    IndexInfo("meta_fields", IndexType.Secondary),
                    ConflictType.Ignore,
                )
                self.logger.debug(f"INFINITY created secondary index on meta_fields for table {table_name}")
            except Exception as e:
                self.logger.warning(f"Failed to create index on meta_fields for {table_name}: {e}")

            self.logger.debug(f"INFINITY created document metadata table {table_name} with secondary indexes")
            return True

        except Exception as e:
            self.logger.exception(f"Error creating document metadata table {table_name}: {e}")
            return False
        finally:
            self.connPool.release_conn(inf_conn)

    def delete_idx(self, index_name: str, dataset_id: str):
        if index_name.startswith("ragflow_doc_meta_"):
            table_name = index_name
        else:
            table_name = f"{index_name}_{dataset_id}"
        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            _retry_on_meta_contention(
                f"drop_table({table_name})",
                lambda: db_instance.drop_table(table_name, ConflictType.Ignore),
                logger=self.logger,
            )
            self.logger.info(f"INFINITY dropped table {table_name}")
        finally:
            self.connPool.release_conn(inf_conn)

    def index_exist(self, index_name: str, dataset_id: str) -> bool:
        if index_name.startswith("ragflow_doc_meta_"):
            table_name = index_name
        else:
            table_name = f"{index_name}_{dataset_id}"
        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            _ = db_instance.get_table(table_name)
            return True
        except Exception as e:
            self.logger.warning(f"INFINITY indexExist {str(e)}")
            return False
        finally:
            self.connPool.release_conn(inf_conn)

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
    ) -> tuple[pd.DataFrame, int]:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def get(self, doc_id: str, index_name: str, knowledgebase_ids: list[str]) -> dict | None:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def insert(self, documents: list[dict], index_name: str, dataset_ids: str = None) -> list[str]:
        raise NotImplementedError("Not implemented")

    @abstractmethod
    def update(self, condition: dict, new_value: dict, index_name: str, dataset_id: str) -> bool:
        raise NotImplementedError("Not implemented")

    def delete(self, condition: dict, index_name: str, dataset_id: str) -> int:
        inf_conn = self.connPool.get_conn()
        try:
            db_instance = inf_conn.get_database(self.dbName)
            if index_name.startswith("ragflow_doc_meta_"):
                table_name = index_name
            else:
                table_name = f"{index_name}_{dataset_id}"
            try:
                table_instance = db_instance.get_table(table_name)
            except Exception:
                self.logger.warning(f"Skipped deleting from table {table_name} since the table doesn't exist.")
                return 0
            filter = self.equivalent_condition_to_str(condition, table_instance)
            self.logger.debug(f"INFINITY delete table {table_name}, filter {filter}.")
            res = table_instance.delete(filter)
            return res.deleted_rows
        finally:
            self.connPool.release_conn(inf_conn)

    """
    Helper functions for search result
    """

    def get_total(self, res: tuple[pd.DataFrame, int] | pd.DataFrame) -> int:
        if isinstance(res, tuple):
            return res[1]
        return len(res)

    def get_doc_ids(self, res: tuple[pd.DataFrame, int] | pd.DataFrame) -> list[str]:
        # 统一把结果规范成 DataFrame 再取 `id` 列。
        if isinstance(res, tuple):
            df, count = res
            if count == 0:
                return []
        else:
            df = res
        return list(df["id"])

    @abstractmethod
    def get_fields(self, res: tuple[pd.DataFrame, int] | pd.DataFrame, fields: list[str]) -> dict[str, dict]:
        raise NotImplementedError("Not implemented")

    def get_highlight(self, res: tuple[pd.DataFrame, int] | pd.DataFrame, keywords: list[str], field_name: str):
        # 统一把结果规范成 DataFrame 再处理高亮。
        if isinstance(res, tuple):
            df, _ = res
        else:
            df = res

        if df.empty or field_name not in df.columns:
            return {}

        ans = {}
        num_rows = len(res)
        column_id = res["id"]
        if field_name not in res:
            if field_name == "content_with_weight" and "content" in res:
                field_name = "content"
            else:
                return {}
        for i in range(num_rows):
            id = column_id[i]
            txt = res[field_name][i]
            if re.search(r"<em>[^<>]+</em>", txt, flags=re.IGNORECASE | re.MULTILINE):
                ans[id] = txt
                continue
            txt = re.sub(r"[\r\n]", " ", txt, flags=re.IGNORECASE | re.MULTILINE)
            txt_list = []
            for t in re.split(r"[.?!;\n]", txt):
                if is_english([t]):
                    for w in keywords:
                        t = re.sub(
                            r"(^|[ .?/'\"\(\)!,:;-])(%s)([ .?/'\"\(\)!,:;-])" % re.escape(w),
                            r"\1<em>\2</em>\3",
                            t,
                            flags=re.IGNORECASE | re.MULTILINE,
                        )
                else:
                    for w in sorted(keywords, key=len, reverse=True):
                        t = re.sub(
                            re.escape(w),
                            f"<em>{w}</em>",
                            t,
                            flags=re.IGNORECASE | re.MULTILINE,
                        )
                if not re.search(r"<em>[^<>]+</em>", t, flags=re.IGNORECASE | re.MULTILINE):
                    continue
                txt_list.append(t)
            if txt_list:
                ans[id] = "...".join(txt_list)
            else:
                ans[id] = txt
        return ans

    def get_aggregation(self, res: tuple[pd.DataFrame, int] | pd.DataFrame, field_name: str):
        """
        对标签字段做手工聚合。

        Infinity 目前没有直接提供这里所需的原生聚合能力，因此在结果集上自行统计。
        """
        from collections import Counter

        # 统一把结果规范成 DataFrame。
        if isinstance(res, tuple):
            df, _ = res
        else:
            df = res

        if df.empty or field_name not in df.columns:
            return []

        # 统计各个标签出现次数。
        tag_counter = Counter()

        for value in df[field_name]:
            if pd.isna(value) or not value:
                continue

            # 兼容不同标签存储格式。
            if isinstance(value, str):
                # `tag_kwd` 可能使用 `###` 分隔，其他场景则尝试按逗号拆分。
                if field_name == "tag_kwd" and "###" in value:
                    tags = [tag.strip() for tag in value.split("###") if tag.strip()]
                else:
                    # 兜底尝试使用逗号分隔。
                    tags = [tag.strip() for tag in value.split(",") if tag.strip()]

                for tag in tags:
                    if tag:  # 只统计非空标签。
                        tag_counter[tag] += 1
            elif isinstance(value, list):
                # 兼容列表格式。
                for tag in value:
                    if tag and isinstance(tag, str):
                        tag_counter[tag.strip()] += 1

        # 返回 `[标签, 次数]` 列表，并按次数降序排列。
        return [[tag, count] for tag, count in tag_counter.most_common()]

    """
    SQL
    """

    def sql(self, sql: str, fetch_size: int, format: str):
        """
        通过 `psql` 命令在 Infinity 上执行 SQL 查询。

        这里还会顺带把 text-to-sql 生成的通用字段名，转换成 Infinity 实际存储使用的字段名。
        """
        import subprocess

        try:
            self.logger.debug(f"InfinityConnection.sql get sql: {sql}")

            # 先做一轮 SQL 清洗。
            sql = re.sub(r"[ `]+", " ", sql)
            sql = sql.replace("%", "")

            # 把 SELECT 子句里的别名字段，替换成实际存储字段名。
            # 字段映射来自 `infinity_mapping.json` 里的 comment 配置。
            field_mapping = {}
            # 同时记录反向映射，便于后续结果列名回看。
            reverse_mapping = {}
            fp_mapping = os.path.join(get_project_base_directory(), "conf", self.mapping_file_name)
            if os.path.exists(fp_mapping):
                with open(fp_mapping) as f:
                    schema = json.load(f)
                for field_name, field_info in schema.items():
                    if "comment" in field_info:
                        # 解析 comment 里逗号分隔的别名，
                        # 例如："docnm_kwd, title_tks, title_sm_tks"。
                        aliases = [a.strip() for a in field_info["comment"].split(",")]
                        for alias in aliases:
                            field_mapping[alias] = field_name
                            reverse_mapping[field_name] = alias  # 保存首个别名，供结果映射使用。

            # 替换 SELECT 子句中的字段名。
            select_match = re.search(r"(select\s+.*?)(from\s+)", sql, re.IGNORECASE)
            if select_match:
                select_clause = select_match.group(1)
                from_clause = select_match.group(2)

                # 应用字段别名到真实列名的转换。
                for alias, actual in field_mapping.items():
                    select_clause = re.sub(rf"(^|[, ]){alias}([, ]|$)", rf"\1{actual}\2", select_clause)

                sql = select_clause + from_clause + sql[select_match.end() :]

            # 同步替换 WHERE、ORDER BY、GROUP BY、HAVING 子句中的字段名。
            for alias, actual in field_mapping.items():
                # 替换 WHERE 子句。
                sql = re.sub(rf"(\bwhere\s+[^;]*?)(\b){re.escape(alias)}\b", rf"\1{actual}", sql, flags=re.IGNORECASE)
                # 替换 ORDER BY 子句。
                sql = re.sub(rf"(\border by\s+[^;]*?)(\b){re.escape(alias)}\b", rf"\1{actual}", sql, flags=re.IGNORECASE)
                # 替换 GROUP BY 子句。
                sql = re.sub(rf"(\bgroup by\s+[^;]*?)(\b){re.escape(alias)}\b", rf"\1{actual}", sql, flags=re.IGNORECASE)
                # 替换 HAVING 子句。
                sql = re.sub(rf"(\bhaving\s+[^;]*?)(\b){re.escape(alias)}\b", rf"\1{actual}", sql, flags=re.IGNORECASE)

            self.logger.debug(f"InfinityConnection.sql to execute: {sql}")

            # 从 Infinity 连接池封装里读取连接参数。
            # 这里需要使用单例 `INFINITY_CONN`，而不是原始 `ConnectionPool`。
            from common.doc_store.infinity_conn_pool import INFINITY_CONN

            conn_info = INFINITY_CONN.get_conn_uri()

            # 从连接描述字符串里解析 host。
            if conn_info and "host=" in conn_info:
                host_match = re.search(r"host=(\S+)", conn_info)
                if host_match:
                    host = host_match.group(1)
                else:
                    host = "infinity"
            else:
                host = "infinity"

            # 从连接描述字符串里解析 port，找不到时默认用 5432。
            if conn_info and "port=" in conn_info:
                port_match = re.search(r"port=(\d+)", conn_info)
                if port_match:
                    port = port_match.group(1)
                else:
                    port = "5432"
            else:
                port = "5432"

            # 使用 `psql` 执行 SQL。
            # 先给一个默认完整路径，避免环境变量 PATH 不一致。
            psql_path = "/usr/bin/psql"
            # 如果 PATH 中能找到 `psql`，优先用 PATH 里的版本。
            import shutil

            psql_from_path = shutil.which("psql")
            if psql_from_path:
                psql_path = psql_from_path

            # 一次性拿回列名和数据。
            psql_cmd = [
                psql_path,
                "-h",
                host,
                "-p",
                port,
                "-c",
                sql,
            ]

            self.logger.debug(f"Executing psql command: {' '.join(psql_cmd)}")

            result = subprocess.run(
                psql_cmd,
                capture_output=True,
                text=True,
                timeout=10,  # 10 second timeout
            )

            if result.returncode != 0:
                error_msg = result.stderr.strip()
                raise Exception(f"psql command failed: {error_msg}\nSQL: {sql}")

            # 解析 `psql` 文本输出。
            output = result.stdout.strip()
            if not output:
                # 没有结果时返回空结构。
                return {"columns": [], "rows": []} if format == "json" else []

            # `psql` 的表格输出通常长这样：
            #  col1 | col2 | col3
            #  -----+-----+-----
            #  val1 | val2 | val3
            lines = output.split("\n")

            # 第一行是列名。
            columns = []
            rows = []

            if len(lines) >= 1:
                header_line = lines[0]
                for col_name in header_line.split("|"):
                    col_name = col_name.strip()
                    if col_name:
                        columns.append({"name": col_name})

            # 数据通常从分隔线之后开始。
            data_start = 2 if len(lines) >= 2 and "-" in lines[1] else 1
            for i in range(data_start, len(lines)):
                line = lines[i].strip()
                # 跳过空行和 `(1 row)` 这类尾部统计行。
                if not line or re.match(r"^\(\d+ row", line):
                    continue
                # 按 `|` 拆列，并清理两侧空白。
                row = [cell.strip() for cell in line.split("|")]
                # 保证列数和表头一致。
                if len(row) == len(columns):
                    rows.append(row)
                elif len(row) > len(columns):
                    # 列数偏多时截断。
                    rows.append(row[: len(columns)])
                elif len(row) < len(columns):
                    # 列数不足时补空字符串。
                    rows.append(row + [""] * (len(columns) - len(row)))

            if format == "json":
                result = {"columns": columns, "rows": rows[:fetch_size] if fetch_size > 0 else rows}
            else:
                result = rows[:fetch_size] if fetch_size > 0 else rows

            return result

        except subprocess.TimeoutExpired:
            self.logger.exception(f"InfinityConnection.sql timeout. SQL:\n{sql}")
            raise Exception(f"SQL timeout\n\nSQL: {sql}")
        except Exception as e:
            self.logger.exception(f"InfinityConnection.sql got exception. SQL:\n{sql}")
            raise Exception(f"SQL error: {e}\n\nSQL: {sql}")
