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
租户模型提供商服务
================================================================================

【这个文件是干什么的？】
这个模块负责访问 `TenantModelProvider` 表，
提供按租户、提供商名称、提供商 ID 查询记录，以及删除和列举提供商名称的能力。

【在项目中的角色】
它是租户模型管理链路中的一层基础数据服务，
用于回答“这个租户接入了哪些模型提供商”这个问题。

【几个初学者需要知道的概念】
1. `provider` 是租户接入的模型平台配置，例如某个云平台或本地模型网关。
2. 一个租户可以有多个 provider，每个 provider 下面还会挂多个 instance。
3. 这里主要管理 provider 这一级，不涉及具体模型列表。

【谁调用它？】
通常由租户模型配置接口、模型同步服务、删除租户资源的清理流程调用。
================================================================================
"""

from api.db.db_models import DB, TenantModelProvider
from api.db.services.common_service import CommonService


class TenantModelProviderService(CommonService):
    """租户模型提供商表的服务封装。"""

    model = TenantModelProvider

    @classmethod
    @DB.connection_context()
    def get_by_tenant_id_and_provider_name(cls, tenant_id, provider_name):
        """按租户和提供商名称查询记录。"""
        return cls.model.get_or_none(
            cls.model.tenant_id == tenant_id,
            cls.model.provider_name == provider_name,
        )

    @classmethod
    @DB.connection_context()
    def get_by_tenant_id_and_provider_id(cls, tenant_id, provider_id):
        """按租户和提供商 ID 查询记录。"""
        return cls.model.get_or_none(
            cls.model.tenant_id == tenant_id,
            cls.model.id == provider_id,
        )

    @classmethod
    @DB.connection_context()
    def get_by_tenant_id(cls, tenant_id):
        """列出租户下的全部提供商配置。"""
        return list(cls.model.select().where(cls.model.tenant_id == tenant_id))

    @classmethod
    @DB.connection_context()
    def delete_by_tenant_id(cls, tenant_id):
        """删除某个租户下的全部提供商配置。"""
        return cls.model.delete().where(cls.model.tenant_id == tenant_id).execute()

    @classmethod
    @DB.connection_context()
    def delete_by_tenant_id_and_provider_name(cls, tenant_id, provider_name):
        """删除租户下指定名称的提供商配置。"""
        return (
            cls.model.delete()
            .where(
                cls.model.tenant_id == tenant_id,
                cls.model.provider_name == provider_name,
            )
            .execute()
        )

    @classmethod
    @DB.connection_context()
    def list_provider_names_by_tenant_id(cls, tenant_id):
        """仅返回租户下的提供商名称列表。"""
        return [row.provider_name for row in cls.model.select(cls.model.provider_name).where(cls.model.tenant_id == tenant_id)]
