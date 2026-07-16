#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
团队（Team）共享权限校验
================================================================================

【这个文件是干什么的？】
  判断「用户 other」能不能访问某个知识库（KB）或文件（File）。
  规则大致是：
    1. 资源属于自己（tenant_id == other）→ 允许
    2. 资源开启了 TEAM 权限，且 other 加入了该租户团队 → 允许
    3. 文件还会顺着「文件关联的知识库」再查一遍团队权限

【在项目中的角色】
  - 给文件管理、知识库相关 API/Service 提供统一的「能不能看」判断，避免各处复制粘贴。

【几个初学者需要知道的概念】
  - 租户 (tenant)：多租户系统里「一个工作空间/一个账号主体」的 ID。
  - TenantPermission.TEAM：知识库权限类型之一，表示「团队成员可访问」，而不是仅本人。
  - `dict | Knowledgebase`：参数既可以是 ORM 模型，也可以是已经转成的字典。

【谁调用它？】
  - 文件/知识库相关的 Service 或 API，在返回资源前做授权检查。
================================================================================
"""

from api.db import TenantPermission
from api.db.db_models import File, Knowledgebase
from api.db.services.file_service import FileService
from api.db.services.knowledgebase_service import KnowledgebaseService
from api.db.services.user_service import TenantService


def check_kb_team_permission(kb: dict | Knowledgebase, other: str) -> bool:
    """
    检查用户 ``other`` 是否有权访问知识库 ``kb``。

    参数:
        kb: 知识库模型实例，或至少含 tenant_id / permission 字段的 dict。
        other: 当前请求用户/租户 ID。
    返回:
        True 表示允许访问；False 表示拒绝。
    """
    # ORM 对象先转成 dict，后面统一用字典取值
    kb = kb.to_dict() if isinstance(kb, Knowledgebase) else kb

    kb_tenant_id = kb["tenant_id"]

    # 本人资源：直接通过
    if kb_tenant_id == other:
        return True

    # 知识库未设置为 TEAM 共享：外人一律拒绝
    if kb["permission"] != TenantPermission.TEAM:
        return False

    # 查出 other 加入过的所有租户，看是否包含该 kb 的租户
    joined_tenants = TenantService.get_joined_tenants_by_user_id(other)
    return any(tenant["tenant_id"] == kb_tenant_id for tenant in joined_tenants)


def check_file_team_permission(file: dict | File, other: str) -> bool:
    """
    检查用户 ``other`` 是否有权访问文件 ``file``。

    逻辑：自己的文件直接过；否则找文件关联的知识库，任一知识库有团队权限即过。
    """
    file = file.to_dict() if isinstance(file, File) else file

    file_tenant_id = file["tenant_id"]
    if file_tenant_id == other:
        return True

    file_id = file["id"]

    # 一个文件可能挂在多个知识库下
    kb_ids = [kb_info["kb_id"] for kb_info in FileService.get_kb_id_by_file_id(file_id)]

    for kb_id in kb_ids:
        ok, kb = KnowledgebaseService.get_by_id(kb_id)
        if not ok:
            continue

        if check_kb_team_permission(kb, other):
            return True

    return False
