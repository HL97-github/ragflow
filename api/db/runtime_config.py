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
运行时配置单例（api/db/runtime_config.py）
================================================================================

【这个文件是干什么的？】
  用「类变量」存放进程启动后才能确定的配置：是否 debug、HTTP 端口、
  版本号等。相当于一个全局黑板，任意模块读 `RuntimeConfig.HTTP_PORT`
  都能拿到当前值。

【在 RAGFlow 中的位置】
  属于 api/db 下的轻量配置模块（名字带 db 历史原因；不直接访问 MySQL）。
  继承 ReloadConfigBase，方便统一导出/读取配置项。

【主要被谁调用？】
  - api/ragflow_server.py：启动时 init_env / init_config，写入 DEBUG、端口
  - 需要读取当前端口、环境字典的其它服务代码

【阅读建议】
  先看类上的几个类变量含义，再看 init_config / init_env 两个入口方法即可。
================================================================================
"""
from common.versions import get_ragflow_version
from .reload_config_base import ReloadConfigBase


class RuntimeConfig(ReloadConfigBase):
    """进程级运行时配置：类属性即全局状态，启动时由 ragflow_server 填充。"""

    DEBUG = None              # 是否调试模式（影响热重载等）
    WORK_MODE = None          # 工作模式（预留）
    HTTP_PORT = None          # HTTP 监听端口
    JOB_SERVER_HOST = None    # 任务/API 服务主机
    JOB_SERVER_VIP = None     # VIP 地址（集群场景）
    ENV = dict()              # 环境信息字典，如 version
    SERVICE_DB = None         # 可选：指向业务库对象
    LOAD_CONFIG_MANAGER = False  # 是否已加载配置管理器

    @classmethod
    def init_config(cls, **kwargs):
        """把关键字参数写到已存在的同名类属性上（未知名字会被忽略）。"""
        for k, v in kwargs.items():
            if hasattr(cls, k):
                setattr(cls, k, v)

    @classmethod
    def init_env(cls):
        """初始化 ENV：至少写入当前 RAGFlow 版本号。"""
        cls.ENV.update({"version": get_ragflow_version()})

    @classmethod
    def load_config_manager(cls):
        """标记配置管理器已加载。"""
        cls.LOAD_CONFIG_MANAGER = True

    @classmethod
    def get_env(cls, key):
        """按 key 读 ENV；不存在返回 None。"""
        return cls.ENV.get(key, None)

    @classmethod
    def get_all_env(cls):
        """返回整个 ENV 字典。"""
        return cls.ENV

    @classmethod
    def set_service_db(cls, service_db):
        """挂载业务库对象到 RuntimeConfig.SERVICE_DB。"""
        cls.SERVICE_DB = service_db
