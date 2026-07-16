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
租户模型分组服务
================================================================================

【这个文件是干什么的？】
这个模块提供 `TenantModelGroup` 表对应的服务类，
目前主要承载通用的增删改查能力，供上层代码按“模型分组”这一抽象组织租户侧模型配置。

【在项目中的角色】
它是模型配置数据层里最薄的一层封装，自己不写复杂逻辑，
主要依赖 `CommonService` 继承来的通用数据库操作。

【几个初学者需要知道的概念】
1. 一个租户往往会维护多组模型配置，例如“默认聊天组”“嵌入模型组”等。
2. 分组表本身只描述“组”的元数据，真正的模型绑定关系通常在映射表中。
3. `CommonService` 提供了统一的基础 CRUD 能力。

【谁调用它？】
通常由租户模型管理接口、初始化脚本或更上层的编排服务调用。
================================================================================
"""

from api.db.db_models import TenantModelGroup
from api.db.services.common_service import CommonService


class TenantModelGroupService(CommonService):
    """租户模型分组表的基础服务。"""

    model = TenantModelGroup
