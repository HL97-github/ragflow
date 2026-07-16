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
用户与租户（api/db/services/user_service.py）
================================================================================

【这个文件是干什么的？】
  User / Tenant / UserTenant 的查询、登录凭证、成员角色。

【在项目中的角色】
  api/db/services/ 业务数据访问层。

【几个初学者需要知道的概念】
  UserService、TenantService、UserTenantService

【谁调用它？】
  登录注册、权限校验
================================================================================
"""


import hashlib
from datetime import datetime
import logging

import peewee
from werkzeug.security import generate_password_hash, check_password_hash

from api.db import UserTenantRole
from api.db.db_models import DB, UserTenant
from api.db.db_models import User, Tenant
from api.db.services.common_service import CommonService
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, datetime_format
from common.constants import StatusEnum
from common import settings


class UserService(CommonService):
    """用户账号的查询、保存、密码校验。"""

    """Service class for managing user-related database operations.

    This class extends CommonService to provide specialized functionality for user management,
    including authentication, user creation, updates, and deletions.

    Attributes:
        model: The User model class for database operations.
    """

    model = User

    @classmethod
    @DB.connection_context()
    def query(cls, cols=None, reverse=None, order_by=None, **kwargs):
        """查询相关数据。"""
        if "access_token" in kwargs:
            access_token = kwargs["access_token"]

            # 拒绝空值、None 或纯空白的 access token
            if not access_token or not str(access_token).strip():
                logging.warning("UserService.query: Rejecting empty access_token query")
                return cls.model.select().where(cls.model.id == "INVALID_EMPTY_TOKEN")  # Returns empty result

            # 拒绝过短的 token（正常应为 UUID，至少 32 个字符）
            if len(str(access_token).strip()) < 32:
                logging.warning(f"UserService.query: Rejecting short access_token query: {len(str(access_token))} chars")
                return cls.model.select().where(cls.model.id == "INVALID_SHORT_TOKEN")  # Returns empty result

            # 拒绝以 "INVALID_" 开头的 token（登出后会打上该前缀）
            if str(access_token).startswith("INVALID_"):
                logging.warning("UserService.query: Rejecting invalidated access_token")
                return cls.model.select().where(cls.model.id == "INVALID_LOGOUT_TOKEN")  # Returns empty result

        # 校验通过后，交给父类 query 方法继续查
        return super().query(cols=cols, reverse=reverse, order_by=order_by, **kwargs)

    @classmethod
    @DB.connection_context()
    def filter_by_id(cls, user_id):
        """过滤byid。"""
        try:
            user = cls.model.select().where(cls.model.id == user_id).get()
            return user
        except peewee.DoesNotExist:
            return None

    @classmethod
    @DB.connection_context()
    def query_user(cls, email, password):
        """查询用户。"""
        user = cls.model.select().where((cls.model.email == email), (cls.model.status == StatusEnum.VALID.value)).first()
        if user and check_password_hash(str(user.password), password):
            return user
        else:
            return None

    @classmethod
    @DB.connection_context()
    def query_user_by_email(cls, email):
        """查询用户byemail。"""
        users = cls.model.select().where((cls.model.email == email))
        return list(users)

    @classmethod
    @DB.connection_context()
    def save(cls, **kwargs):
        """保存相关数据。"""
        if "id" not in kwargs:
            kwargs["id"] = get_uuid()
        if "password" in kwargs:
            kwargs["password"] = generate_password_hash(str(kwargs["password"]))

        current_ts = current_timestamp()
        current_date = datetime_format(datetime.now())

        kwargs["create_time"] = current_ts
        kwargs["create_date"] = current_date
        kwargs["update_time"] = current_ts
        kwargs["update_date"] = current_date
        obj = cls.model(**kwargs).save(force_insert=True)
        return obj

    @classmethod
    @DB.connection_context()
    def delete_user(cls, user_ids, update_user_dict):
        """删除用户。"""
        with DB.atomic():
            cls.model.update({"status": 0}).where(cls.model.id.in_(user_ids)).execute()

    @classmethod
    @DB.connection_context()
    def update_user(cls, user_id, user_dict):
        """更新用户。"""
        with DB.atomic():
            if user_dict:
                user_dict["update_time"] = current_timestamp()
                user_dict["update_date"] = datetime_format(datetime.now())
                cls.model.update(user_dict).where(cls.model.id == user_id).execute()

    @classmethod
    @DB.connection_context()
    def update_user_password(cls, user_id, new_password):
        """更新用户password。"""
        with DB.atomic():
            update_dict = {"password": generate_password_hash(str(new_password)), "update_time": current_timestamp(), "update_date": datetime_format(datetime.now())}
            cls.model.update(update_dict).where(cls.model.id == user_id).execute()

    @classmethod
    @DB.connection_context()
    def is_admin(cls, user_id):

        """判断是否满足admin。"""
        return cls.model.select().where(cls.model.id == user_id, cls.model.is_superuser == 1).count() > 0

    @classmethod
    @DB.connection_context()
    def get_all_users(cls):
        """获取all用户列表。"""
        users = cls.model.select().order_by(cls.model.email)
        return list(users)


class TenantService(CommonService):
    """租户 workspace 默认模型与解析器。"""

    """Service class for managing tenant-related database operations.

    This class extends CommonService to provide functionality for tenant management,
    including tenant information retrieval and credit management.

    Attributes:
        model: The Tenant model class for database operations.
    """

    model = Tenant

    @classmethod
    @DB.connection_context()
    def get_info_by(cls, user_id):
        """获取infoby。"""
        fields = [
            cls.model.id.alias("tenant_id"),
            cls.model.name,
            cls.model.llm_id,
            cls.model.tenant_llm_id,
            cls.model.embd_id,
            cls.model.tenant_embd_id,
            cls.model.rerank_id,
            cls.model.tenant_rerank_id,
            cls.model.asr_id,
            cls.model.tenant_asr_id,
            cls.model.img2txt_id,
            cls.model.tenant_img2txt_id,
            cls.model.tts_id,
            cls.model.tenant_tts_id,
            cls.model.ocr_id,
            cls.model.tenant_ocr_id,
            cls.model.parser_ids,
            UserTenant.role,
        ]
        return list(
            cls.model.select(*fields)
            .join(UserTenant, on=((cls.model.id == UserTenant.tenant_id) & (UserTenant.user_id == user_id) & (UserTenant.status == StatusEnum.VALID.value) & (UserTenant.role == UserTenantRole.OWNER)))
            .where(cls.model.status == StatusEnum.VALID.value)
            .dicts()
        )

    @classmethod
    @DB.connection_context()
    def get_joined_tenants_by_user_id(cls, user_id):
        """获取joined租户列表by用户id。"""
        fields = [cls.model.id.alias("tenant_id"), cls.model.name, cls.model.llm_id, cls.model.embd_id, cls.model.asr_id, cls.model.img2txt_id, UserTenant.role]
        return list(
            cls.model.select(*fields)
            .join(
                UserTenant, on=((cls.model.id == UserTenant.tenant_id) & (UserTenant.user_id == user_id) & (UserTenant.status == StatusEnum.VALID.value) & (UserTenant.role == UserTenantRole.NORMAL))
            )
            .where(cls.model.status == StatusEnum.VALID.value)
            .dicts()
        )

    @classmethod
    @DB.connection_context()
    def decrease(cls, user_id, num):
        """处理decrease。"""
        num = cls.model.update(credit=cls.model.credit - num).where(cls.model.id == user_id).execute()
        if num == 0:
            raise LookupError("Tenant not found which is supposed to be there")

    @classmethod
    @DB.connection_context()
    def user_gateway(cls, tenant_id):
        """处理用户gateway。"""
        hash_obj = hashlib.sha256(tenant_id.encode("utf-8"))
        return int(hash_obj.hexdigest(), 16) % len(settings.MINIO)

    @classmethod
    @DB.connection_context()
    def get_null_tenant_model_id_rows(cls):
        """获取null租户模型idrows。"""
        objs = cls.model.select().orwhere(
            cls.model.tenant_llm_id.is_null(),
            cls.model.tenant_embd_id.is_null(),
            cls.model.tenant_asr_id.is_null(),
            cls.model.tenant_tts_id.is_null(),
            cls.model.tenant_rerank_id.is_null(),
            cls.model.tenant_img2txt_id.is_null(),
        )
        return list(objs)


class UserTenantService(CommonService):
    """用户加入租户的成员关系与角色。"""

    """Service class for managing user-tenant relationship operations.

    This class extends CommonService to handle the many-to-many relationship
    between users and tenants, managing user roles and tenant memberships.

    Attributes:
        model: The UserTenant model class for database operations.
    """

    model = UserTenant

    @classmethod
    @DB.connection_context()
    def filter_by_id(cls, user_tenant_id):
        """过滤byid。"""
        try:
            user_tenant = cls.model.select().where((cls.model.id == user_tenant_id) & (cls.model.status == StatusEnum.VALID.value)).get()
            return user_tenant
        except peewee.DoesNotExist:
            return None

    @classmethod
    @DB.connection_context()
    def save(cls, **kwargs):
        """保存相关数据。"""
        if "id" not in kwargs:
            kwargs["id"] = get_uuid()
        obj = cls.model(**kwargs).save(force_insert=True)
        return obj

    @classmethod
    @DB.connection_context()
    def get_by_tenant_id(cls, tenant_id):
        """获取by租户id。"""
        fields = [
            cls.model.id,
            cls.model.user_id,
            cls.model.status,
            cls.model.role,
            User.nickname,
            User.email,
            User.avatar,
            User.is_authenticated,
            User.is_active,
            User.is_anonymous,
            User.status,
            User.update_date,
            User.is_superuser,
        ]
        return list(
            cls.model.select(*fields)
            .join(User, on=((cls.model.user_id == User.id) & (cls.model.status == StatusEnum.VALID.value) & (cls.model.role != UserTenantRole.OWNER)))
            .where(cls.model.tenant_id == tenant_id)
            .dicts()
        )

    @classmethod
    @DB.connection_context()
    def get_tenants_by_user_id(cls, user_id):
        """获取租户列表by用户id。"""
        fields = [cls.model.tenant_id, cls.model.role, User.nickname, User.email, User.avatar, User.update_date]
        return list(
            cls.model.select(*fields)
            .join(User, on=((cls.model.tenant_id == User.id) & (UserTenant.user_id == user_id) & (UserTenant.status == StatusEnum.VALID.value)))
            .where(cls.model.status == StatusEnum.VALID.value)
            .dicts()
        )

    @classmethod
    @DB.connection_context()
    def get_user_tenant_relation_by_user_id(cls, user_id):
        """获取用户租户relationby用户id。"""
        fields = [cls.model.id, cls.model.user_id, cls.model.tenant_id, cls.model.role]
        return list(cls.model.select(*fields).where(cls.model.user_id == user_id).dicts().dicts())

    @classmethod
    @DB.connection_context()
    def get_num_members(cls, user_id: str):
        """获取nummembers。"""
        cnt_members = cls.model.select(peewee.fn.COUNT(cls.model.id)).where(cls.model.tenant_id == user_id).scalar()
        return cnt_members

    @classmethod
    @DB.connection_context()
    def filter_by_tenant_and_user_id(cls, tenant_id, user_id):
        """过滤by租户and用户id。"""
        try:
            user_tenant = cls.model.select().where((cls.model.tenant_id == tenant_id) & (cls.model.status == StatusEnum.VALID.value) & (cls.model.user_id == user_id)).first()
            return user_tenant
        except peewee.DoesNotExist:
            return None
