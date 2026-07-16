#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
API 层业务服务包（services）
================================================================================

【这个包是干什么的？】
  ``restful_apis/*.py`` 里的路由函数应当尽量「薄」：校验参数、读请求、写响应。
  真正的业务步骤（读写数据库、调向量库、拼返回结构）放在本包的 ``*_api_service.py`` 里。

【和 api/db/services 的区别】
  - ``api/db/services``：偏数据访问（某张表的增删改查）
  - ``api/apps/services``：偏「一次 API 调用」的编排（可能调用多个 db service）

【本包主要模块】
  - dataset_api_service   → 知识库/数据集 CRUD、图谱与索引、检索
  - document_api_service  → 文档字段更新、重新解析相关辅助
  - file_api_service      → 文件管理（上传、目录、移动、删除）
  - memory_api_service    → 长期记忆库与消息
  - canvas_replica_service→ Agent 画布运行时副本（Redis）

路由文件一般：``from api.apps.services import xxx_api_service``。
================================================================================
"""
