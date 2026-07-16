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
租户模型分组映射服务
================================================================================

【这个文件是干什么的？】
这个模块封装 `TenantModelGroupMapping` 表的基础访问逻辑，
用于按照“分组 + 提供商 + 实例 + 模型”这组复合键查找一条映射关系。

【在项目中的角色】
它是模型配置体系中的底层数据服务，负责把多张模型相关表之间的绑定关系查出来，
供上层业务层继续做权限、展示或执行层面的处理。

【几个初学者需要知道的概念】
1. `provider` 表示模型供应商，例如某个云厂商或第三方平台。
2. `instance` 表示在某个供应商下配置的一组凭证或接入实例。
3. `mapping` 表示把模型挂到某个租户分组上的关联记录。

【谁调用它？】
通常由模型管理、租户配置同步、分组解析等上层服务调用。
================================================================================
"""

from api.db.db_models import DB, TenantModelGroupMapping
from api.db.services.common_service import CommonService


class TenantModelGroupMappingService(CommonService):
    """租户模型分组映射表的服务封装。"""

    model = TenantModelGroupMapping

    @classmethod
    @DB.connection_context()
    def get_by_composite_id(cls, group_id, provider_id, instance_id, model_id):
        """按复合主键语义查找一条分组映射记录。"""
        return cls.model.get_or_none(
            cls.model.group_id == group_id,
            cls.model.provider_id == provider_id,
            cls.model.instance_id == instance_id,
            cls.model.model_id == model_id,
        )
