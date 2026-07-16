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
Infinity 连接池
================================================================================

【这个文件是干什么的？】
  这个文件负责创建和维护 Infinity 的连接池单例，并额外提供 PostgreSQL 协议的
  连接描述，供需要走 `psql` 的查询逻辑复用。

【在项目中的角色】
  - 它是 Infinity 文档存储后端的底层建连模块。
  - `infinity_conn_base.py` 会通过这里拿连接池，并在连接异常时刷新。
  - 它把启动重试、连接池大小配置、健康探测集中在一处统一管理。

【几个初学者需要知道的概念】
  - Infinity：项目支持的一种向量检索 / 文档存储后端。
  - 连接池：预先维护多条连接，方便并发请求复用。
  - PostgreSQL 协议：Infinity 提供了兼容入口，因此部分查询会借助 `psql` 执行。
  - 单例：整个进程通常只保留一个连接池对象。

【谁调用它？】
  - `common.doc_store.infinity_conn_base.InfinityConnectionBase`
  - 其他需要读取 Infinity 连接信息的内部模块。
================================================================================
"""
import logging
import os
import time

import infinity
from infinity.connection_pool import ConnectionPool
from infinity.errors import ErrorCode

from common import settings
from common.decorator import singleton


@singleton
class InfinityConnectionPool:
    """Infinity 连接池单例封装。"""

    def __init__(self):
        if hasattr(settings, "INFINITY"):
            self.INFINITY_CONFIG = settings.INFINITY
        else:
            self.INFINITY_CONFIG = settings.get_base_config("infinity", {"uri": "infinity:23817", "postgres_port": 5432, "db_name": "default_db"})

        raw_pool_max_size = os.environ.get("INFINITY_POOL_MAX_SIZE", "4")
        try:
            self.pool_max_size = int(raw_pool_max_size)
        except ValueError as e:
            raise ValueError("INFINITY_POOL_MAX_SIZE must be a positive integer") from e
        if self.pool_max_size < 1:
            raise ValueError("INFINITY_POOL_MAX_SIZE must be >= 1")

        infinity_uri = self.INFINITY_CONFIG["uri"]
        if ":" in infinity_uri:
            host, port = infinity_uri.split(":")
            self.infinity_uri = infinity.common.NetworkAddress(host, int(port))

        self.conn_pool = None
        for _ in range(24):
            conn_pool = None
            inf_conn = None
            try:
                conn_pool = ConnectionPool(self.infinity_uri, max_size=self.pool_max_size)
                inf_conn = conn_pool.get_conn()
                res = inf_conn.show_current_node()
                if res.error_code == ErrorCode.OK and res.server_status in ["started", "alive"]:
                    self.conn_pool = conn_pool
                    break
                logging.warning(f"Infinity status: {res.server_status}. Waiting Infinity {infinity_uri} to be healthy.")
                time.sleep(5)
            except Exception as e:
                logging.warning(f"{str(e)}. Waiting Infinity {infinity_uri} to be healthy.")
                time.sleep(5)
            finally:
                if inf_conn is not None and conn_pool is not None:
                    conn_pool.release_conn(inf_conn)
                if conn_pool is not None and conn_pool is not self.conn_pool:
                    conn_pool.destroy()

        if self.conn_pool is None:
            msg = f"Infinity {infinity_uri} is unhealthy in 120s."
            logging.error(msg)
            raise Exception(msg)

        logging.info(f"Infinity {infinity_uri} is healthy. Connection pool max_size={self.pool_max_size}")

    def get_conn_pool(self):
        return self.conn_pool

    def get_conn_uri(self):
        """
        返回 PostgreSQL 协议使用的连接描述字符串。
        """
        infinity_uri = self.INFINITY_CONFIG["uri"]
        postgres_port = self.INFINITY_CONFIG["postgres_port"]
        db_name = self.INFINITY_CONFIG["db_name"]

        if ":" in infinity_uri:
            host, _ = infinity_uri.split(":")
            return f"host={host} port={postgres_port} dbname={db_name}"
        return f"host=localhost port={postgres_port} dbname={db_name}"

    def refresh_conn_pool(self):
        try:
            inf_conn = self.conn_pool.get_conn()
            res = inf_conn.show_current_node()
            if res.error_code == ErrorCode.OK and res.server_status in ["started", "alive"]:
                return self.conn_pool
            else:
                raise Exception(f"{res.error_code}: {res.server_status}")

        except Exception as e:
            logging.error(str(e))
            if hasattr(self, "conn_pool") and self.conn_pool:
                self.conn_pool.destroy()
                self.conn_pool = ConnectionPool(self.infinity_uri, max_size=self.pool_max_size)
                return self.conn_pool

    def __del__(self):
        if hasattr(self, "conn_pool") and self.conn_pool:
            self.conn_pool.destroy()


INFINITY_CONN = InfinityConnectionPool()
