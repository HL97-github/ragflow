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
租户模型服务
================================================================================

【这个文件是干什么的？】
这个模块封装 `TenantModel` 表的查询和批量更新能力，
主要负责按提供商、实例、模型名、模型类型等条件筛选模型记录。

【在项目中的角色】
它是模型配置系统中最直接操作“模型条目”的数据服务层。
provider 和 instance 只是上层分组，真正可供业务选择和调用的模型记录通常由这里读取。

【几个初学者需要知道的概念】
1. `model_type` 在这里不是普通字符串，而是一个位掩码。
2. `calculate_model_type(...)` 会把字符串类型名转换成可做位运算的整数。
3. `bin_and(...) > 0` 表示“这条模型至少包含目标类型中的一个标记”。

【谁调用它？】
通常由模型选择器、租户模型管理接口、模型同步任务、执行前的模型解析逻辑调用。
================================================================================
"""

from api.db.db_models import DB, TenantModel
from api.db.services.common_service import CommonService
from api.utils.model_utils import calculate_model_type


class TenantModelService(CommonService):
    """租户模型表的服务封装。"""

    model = TenantModel

    @classmethod
    @DB.connection_context()
    def get_by_provider_id_and_instance_id_and_model_name(cls, provider_id, instance_id, model_name):
        """按提供商、实例和模型名精确查询模型。"""
        return cls.model.get_or_none(cls.model.provider_id == provider_id, cls.model.instance_id == instance_id, cls.model.model_name == model_name)

    @classmethod
    @DB.connection_context()
    def get_by_provider_id_and_instance_id_and_model_type_and_model_name(cls, provider_id, instance_id, model_type, model_name):
        """按提供商、实例、模型类型和模型名联合查询模型。"""
        if isinstance(model_type, str):
            model_type = calculate_model_type([model_type])
        return cls.model.get_or_none(
            cls.model.provider_id == provider_id,
            cls.model.instance_id == instance_id,
            cls.model.model_type.bin_and(model_type) > 0,
            cls.model.model_name == model_name
        )

    @classmethod
    @DB.connection_context()
    def get_by_provider_id_and_instance_id_and_model_type(cls, provider_id, instance_id, model_type):
        """按提供商、实例和模型类型查询模型。"""
        if isinstance(model_type, str):
            model_type = calculate_model_type([model_type])
        return cls.model.get_or_none(
            cls.model.provider_id == provider_id,
            cls.model.instance_id == instance_id,
            cls.model.model_type.bin_and(model_type) > 0
        )

    @classmethod
    @DB.connection_context()
    def get_models_by_instance_id(cls, instance_id):
        """查询某个实例下的全部模型。"""
        return list(cls.model.select().where(cls.model.instance_id == instance_id))

    @classmethod
    @DB.connection_context()
    def get_models_by_provider_ids_and_instance_ids(cls, provider_ids, instance_ids):
        """批量查询多个提供商、多个实例下的模型。"""
        return list(cls.model.select().where(cls.model.provider_id.in_(provider_ids), cls.model.instance_id.in_(instance_ids)))

    @classmethod
    @DB.connection_context()
    def batch_update_model_status(cls, model_ids, status):
        """批量更新模型状态。"""
        return cls.model.update(status=status).where(cls.model.id.in_(model_ids)).execute()

    @classmethod
    @DB.connection_context()
    def update_model(cls, model_id, update_dict):
        """更新单个模型记录。"""
        return cls.model.update(**update_dict).where(cls.model.id == model_id).execute()

    @classmethod
    @DB.connection_context()
    def batch_update_model_type(cls, model_ids, model_type):
        """批量更新模型类型，自动兼容字符串或列表输入。"""
        if isinstance(model_type, str):
            model_type = calculate_model_type([model_type])
        elif isinstance(model_type, list):
            model_type = calculate_model_type(model_type)
        return cls.model.update(model_type=model_type).where(cls.model.id.in_(model_ids)).execute()

    @classmethod
    @DB.connection_context()
    def delete_by_id(cls, model_id):
        """按模型 ID 删除记录。"""
        return cls.model.delete().where(cls.model.id == model_id).execute()

    @classmethod
    @DB.connection_context()
    def delete_by_instance_ids(cls, instance_ids):
        """按实例 ID 列表批量删除模型。"""
        return cls.model.delete().where(cls.model.instance_id.in_(instance_ids)).execute()
