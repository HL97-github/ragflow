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
可重载配置基类（api/db/reload_config_base.py）
================================================================================

【这个文件是干什么的？】
  给「用类变量保存配置」的类提供两个通用方法：get_all / get。
  RuntimeConfig 就继承自它。

【在 RAGFlow 中的位置】
  api/db 配置辅助工具；不连接数据库。

【主要被谁调用？】
  - api/db/runtime_config.py（RuntimeConfig 父类）

【阅读建议】
  十几行代码：会 Python 的 `cls.__dict__` / `getattr` 就能读懂。
================================================================================
"""


class ReloadConfigBase:
    """配置类基类：遍历类属性，导出非私有、非方法字段。"""

    @classmethod
    def get_all(cls):
        """返回当前类上所有「普通配置项」组成的字典（排除 __xxx__ 和方法）。"""
        configs = {}
        for k, v in cls.__dict__.items():
            if not callable(getattr(cls, k)) and not k.startswith(
                    "__") and not k.startswith("_"):
                configs[k] = v
        return configs

    @classmethod
    def get(cls, config_name):
        """按名字取单个配置；不存在则返回 None。"""
        return getattr(cls, config_name) if hasattr(cls, config_name) else None
