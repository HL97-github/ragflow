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
租户模型实例服务
================================================================================

【这个文件是干什么的？】
这个模块封装 `TenantModelInstance` 表的读写逻辑，
负责创建模型实例、按提供商查询实例，以及删除指定实例记录。

【在项目中的角色】
它位于模型管理链路的数据库服务层，用来承接“某个租户在某个模型提供商下配置了哪些实例”这一问题。
上层业务会先拿到 provider，再通过这里拿到实例。

【几个初学者需要知道的概念】
1. `provider` 是模型来源平台。
2. `instance` 往往是一组凭证、endpoint 或部署配置的封装。
3. `duplicate_name(...)` 会在同一作用域下自动生成不冲突的名字，避免重名写入失败。

【谁调用它？】
通常由模型配置 API、租户初始化流程、实例同步逻辑调用。
================================================================================
"""

from common.misc_utils import get_uuid
from api.db.db_models import DB, TenantModelInstance
from api.db.services.common_service import CommonService
from api.db.services import duplicate_name


class TenantModelInstanceService(CommonService):
    """租户模型实例表的服务封装。"""

    model = TenantModelInstance

    @classmethod
    @DB.connection_context()
    def create_instance(cls, provider_id: str, instance_name: str, api_key: str, extra: str):
        """创建一个实例，并在同一提供商下自动消解重名。"""
        unique_instance_name = duplicate_name(cls.query, name_field="instance_name", provider_id=provider_id, instance_name=instance_name)
        return cls.insert(id=get_uuid(), provider_id=provider_id, instance_name=unique_instance_name, api_key=api_key, extra=extra)

    @classmethod
    @DB.connection_context()
    def get_all_by_provider_id(cls, provider_id):
        """查询某个提供商下的全部实例。"""
        return list(cls.model.select().where(cls.model.provider_id == provider_id))

    @classmethod
    @DB.connection_context()
    def get_by_provider_ids(cls, provider_ids):
        """批量查询多个提供商下的实例。"""
        return list(cls.model.select().where(cls.model.provider_id.in_(provider_ids)))

    @classmethod
    @DB.connection_context()
    def get_by_provider_id_and_instance_name(cls, provider_id, instance_name):
        """按提供商和实例名查询实例。"""
        return cls.model.get_or_none(
            cls.model.provider_id == provider_id,
            cls.model.instance_name == instance_name,
        )

    @classmethod
    @DB.connection_context()
    def get_by_provider_id_and_api_key(cls, provider_id, api_key):
        """按提供商和 API Key 查询实例。"""
        return cls.model.get_or_none(cls.model.provider_id == provider_id, cls.model.api_key == api_key)

    @classmethod
    @DB.connection_context()
    def delete_by_provider_id_and_instance_name(cls, provider_id, instance_name):
        """删除某个提供商下指定名称的实例。"""
        return (
            cls.model.delete()
            .where(
                cls.model.provider_id == provider_id,
                cls.model.instance_name == instance_name,
            )
            .execute()
        )

    @classmethod
    @DB.connection_context()
    def delete_by_provider_ids(cls, provider_ids):
        """批量删除多个提供商下的实例。"""
        return cls.model.delete().where(cls.model.provider_id.in_(provider_ids)).execute()
