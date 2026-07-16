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
聊天渠道服务
================================================================================

【这个文件是干什么的？】
这个模块封装聊天渠道（`ChatChannel`）相关的数据库访问逻辑，
负责列出某个租户下配置过的渠道机器人、查询全局启用的渠道配置，
以及判断某个用户是否有权访问指定渠道。

【在项目中的角色】
它属于 `api/db/services` 这一层，定位是“面向数据表的服务封装”。
上层业务代码不直接拼写 Peewee 查询，而是通过这里复用统一的查询入口。

【几个初学者需要知道的概念】
1. 聊天渠道可以理解为接入外部聊天平台的一条配置记录。
2. `tenant_id` 表示这条渠道配置归属哪个租户。
3. `Dialog` 是渠道最终关联到的对话/机器人定义，这里只做关联查询，不处理渠道凭证细节。

【谁调用它？】
通常由 API 层、渠道管理相关服务或权限检查逻辑调用，用来读取渠道列表和做访问校验。
================================================================================
"""

import logging

from peewee import JOIN

from api.db.db_models import DB, ChatChannel, Dialog
from api.db.services.common_service import CommonService

LOGGER = logging.getLogger(__name__)


class ChatChannelService(CommonService):
    """聊天渠道表对应的服务封装。"""

    model = ChatChannel

    @classmethod
    @DB.connection_context()
    def list(cls, tenant_id):
        """列出租户下的聊天渠道机器人，并附带关联对话名称（不返回凭证）。"""
        fields = [
            cls.model.id,
            cls.model.name,
            cls.model.channel,
            cls.model.chat_id,
            cls.model.status,
            Dialog.name.alias("dialog_name"),
        ]
        return list(
            cls.model.select(*fields)
            .join(
                Dialog,
                join_type=JOIN.LEFT_OUTER,
                on=(Dialog.id == cls.model.chat_id),
            )
            .where(cls.model.tenant_id == tenant_id)
            .order_by(cls.model.create_time.desc())
            .dicts()
        )

    @classmethod
    @DB.connection_context()
    def list_active(cls):
        """返回所有租户中处于启用状态的聊天渠道配置（包含完整字段）。"""
        return list(cls.model.select().where(cls.model.status == 1))

    @classmethod
    @DB.connection_context()
    def accessible(cls, channel_id: str, user_id: str) -> bool:
        """判断用户是否有权访问该聊天渠道所属的租户。"""
        e, channel = cls.get_by_id(channel_id)
        if not e:
            LOGGER.warning("chat channel access denied: not found channel_id=%s user_id=%s", channel_id, user_id)
            return False

        if channel.tenant_id == user_id:
            return True

        from api.db.services.user_service import TenantService

        joined_tenants = TenantService.get_joined_tenants_by_user_id(user_id)
        has_access = any(tenant["tenant_id"] == channel.tenant_id for tenant in joined_tenants)
        if not has_access:
            LOGGER.warning(
                "chat channel access denied: tenant mismatch channel_id=%s user_id=%s tenant_id=%s",
                channel_id,
                user_id,
                channel.tenant_id,
            )
        return has_access
