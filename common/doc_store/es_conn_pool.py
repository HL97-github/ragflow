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
Elasticsearch 连接池
================================================================================

【这个文件是干什么的？】
  这个文件负责创建并维护 Elasticsearch 连接入口。项目中的其他模块不需要反复
  手动 new 客户端，而是统一从这里拿到已经初始化好的连接对象。

【在项目中的角色】
  - 它是 Elasticsearch 文档存储后端的底层基础设施。
  - `es_conn_base.py` 会通过这里获取 ES 客户端并在需要时刷新连接。
  - 它把配置读取、健康检查、版本校验都集中封装起来，减少重复代码。

【几个初学者需要知道的概念】
  - 连接池 / 连接入口：统一管理数据库连接的创建和复用。
  - 单例：一个进程里通常只保留一个实例，避免重复建连。
  - 健康检查：启动时先 `ping()`，确认 Elasticsearch 已经可以接收请求。

【谁调用它？】
  - `common.doc_store.es_conn_base.ESConnectionBase`
  - 以及其他需要直接访问 Elasticsearch 客户端的内部模块。
================================================================================
"""
import logging
import time
from elasticsearch import Elasticsearch

from common import settings
from common.decorator import singleton

ATTEMPT_TIME = 2


@singleton
class ElasticSearchConnectionPool:
    """Elasticsearch 连接池单例。"""

    def __init__(self):
        if hasattr(settings, "ES"):
            self.ES_CONFIG = settings.ES
        else:
            self.ES_CONFIG = settings.get_base_config("es", {})

        for _ in range(ATTEMPT_TIME):
            try:
                if self._connect():
                    break
            except Exception as e:
                logging.warning(f"{str(e)}. Waiting Elasticsearch {self.ES_CONFIG['hosts']} to be healthy.")
                time.sleep(5)

        if not hasattr(self, "es_conn") or not self.es_conn or not self.es_conn.ping():
            msg = f"Elasticsearch {self.ES_CONFIG['hosts']} is unhealthy in 10s."
            logging.error(msg)
            raise Exception(msg)
        v = self.info.get("version", {"number": "8.11.3"})
        v = v["number"].split(".")[0]
        if int(v) < 8:
            msg = f"Elasticsearch version must be greater than or equal to 8, current version: {v}"
            logging.error(msg)
            raise Exception(msg)

    def _connect(self):
        self.es_conn = Elasticsearch(
            self.ES_CONFIG["hosts"].split(","),
            basic_auth=(self.ES_CONFIG["username"], self.ES_CONFIG["password"]) if "username" in self.ES_CONFIG and "password" in self.ES_CONFIG else None,
            verify_certs=self.ES_CONFIG.get("verify_certs", False),
            timeout=600,
        )
        if self.es_conn:
            self.info = self.es_conn.info()
            return True
        return False

    def get_conn(self):
        return self.es_conn

    def refresh_conn(self):
        if self.es_conn.ping():
            return self.es_conn
        else:
            # 连接失效时先关闭旧连接，再重新建立连接。
            if self.es_conn:
                self.es_conn.close()
            self._connect()
            return self.es_conn

    def __del__(self):
        if hasattr(self, "es_conn") and self.es_conn:
            self.es_conn.close()


ES_CONN = ElasticSearchConnectionPool()
