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

【这个文件是干什么的？】
  说明 `api/apps/services` 这一层的职责，并作为业务服务模块的包入口。

【在项目中的角色】
  - 把路由层和数据访问层之间的“接口编排逻辑”收拢到同一目录。
  - 让 `restful_apis/*.py` 可以按模块导入对应的 `*_api_service.py`。

【几个初学者需要知道的概念】
  - 路由层：负责读取请求、校验参数、组织 HTTP 响应。
  - 服务层：负责把一次 API 调用需要的多个步骤串起来。
  - 数据访问层：通常在 `api/db/services`，更偏向单表或单模型操作。

【谁调用它？】
  - `api/apps/restful_apis/*.py` 中的各类接口文件。
================================================================================
"""

