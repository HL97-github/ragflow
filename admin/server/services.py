"""
================================================================================
管理端业务服务层
================================================================================

【这个文件是干什么的？】
  封装管理端路由背后的主要业务逻辑，包括用户管理、服务状态查询、
  系统设置读写、环境信息汇总和沙箱配置管理。
【在项目中的角色】
  - 作为 `routes.py` 的业务承接层
  - 把数据库访问、配置读取、健康检查和参数校验集中到一处
  - 将管理端的运维逻辑与 HTTP 表达层分离
【几个初学者需要知道的概念】
  - Manager 类：把同一类业务动作收敛到一个命名空间中
  - Service 层：位于路由和底层数据库/外部系统之间
  - 健康检查：通过调用 `health_utils` 获取具体服务运行状态
【谁调用它？】
  - `routes.py` 中的大多数管理端接口处理函数
================================================================================
"""
#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  采用 Apache License 2.0 许可证（下称“许可证”）；
#  除非遵守该许可证，否则你不能使用此文件。
#  你可以在以下地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，本软件按“原样”分发，
#  不附带任何明示或暗示担保或条件。
#  许可证中关于权限和限制的具体语言同样适用于此文件。
#

import json
import os
import logging
import re
from typing import Any

from werkzeug.security import check_password_hash
from common.constants import ActiveEnum
from api.db.services import UserService
from api.db.joint_services.user_account_service import create_new_user, delete_user_data
from api.db.services.canvas_service import UserCanvasService
from api.db.services.user_service import TenantService, UserTenantService
from api.db.services.knowledgebase_service import KnowledgebaseService
from api.db.services.system_settings_service import SystemSettingsService
from api.db.services.api_service import APITokenService
from api.db.db_models import APIToken
from api.utils.crypt import decrypt
from api.utils import health_utils

from api.common.exceptions import AdminException, UserAlreadyExistsError, UserNotFoundError
from config import SERVICE_CONFIGS


class UserMgr:
    """封装管理员对用户对象的增删改查与 API Key 管理。"""

    @staticmethod
    def get_all_users():
        """
        获取全部用户的概要列表。

        返回：
            由用户概要字典组成的列表。
        """
        users = UserService.get_all_users()
        result = []
        for user in users:
            result.append(
                {
                    "email": user.email,
                    "nickname": user.nickname,
                    "create_date": user.create_date,
                    "is_active": user.is_active,
                    "is_superuser": user.is_superuser,
                }
            )
        return result

    @staticmethod
    def get_user_details(username):
        """
        获取指定用户的详细信息。

        关键参数：
            username: 用户名，这里实际按邮箱查询。
        返回：
            由用户详情字典组成的列表。
        """
        # 这里使用邮箱作为查询条件。
        users = UserService.query_user_by_email(username)
        result = []
        for user in users:
            result.append(
                {
                    "avatar": user.avatar,
                    "email": user.email,
                    "language": user.language,
                    "last_login_time": user.last_login_time,
                    "is_active": user.is_active,
                    "is_anonymous": user.is_anonymous,
                    "login_channel": user.login_channel,
                    "status": user.status,
                    "is_superuser": user.is_superuser,
                    "create_date": user.create_date,
                    "update_date": user.update_date,
                }
            )
        return result

    @staticmethod
    def create_user(username, password, role="user") -> dict:
        """
        创建一个新用户。

        关键参数：
            username: 用户邮箱。
            password: 加密后的密码字符串。
            role: 用户角色，默认普通用户；传入 `admin` 时会创建管理员。
        返回：
            用户创建结果字典。
        """
        # 校验邮箱地址格式。
        if not re.match(r"^[\w\._-]+@([\w_-]+\.)+[\w-]{2,}$", username):
            raise AdminException(f"Invalid email address: {username}!")
        # 检查邮箱是否已经被占用。
        if UserService.query(email=username):
            raise UserAlreadyExistsError(username)
        # 组装待创建的用户信息。
        user_info_dict = {
            "email": username,
            "nickname": "",  # 让用户后续在设置页自行补充昵称。
            "password": decrypt(password),
            "login_channel": "password",
            "is_superuser": role == "admin",
        }
        return create_new_user(user_info_dict)

    @staticmethod
    def delete_user(username):
        """
        删除指定用户以及其关联数据。

        关键参数：
            username: 用户名，这里实际按邮箱删除。
        返回：
            删除结果。
        """
        # 这里使用邮箱作为删除条件。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        if len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        usr = user_list[0]
        return delete_user_data(usr.id)

    @staticmethod
    def update_user_password(username, new_password) -> str:
        """
        更新指定用户的密码。

        关键参数：
            username: 用户名，这里实际按邮箱定位用户。
            new_password: 新密码，仍然是前端传来的加密字符串。
        返回：
            更新结果提示文本。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        # 检查新密码是否与旧密码不同。
        usr = user_list[0]
        psw = decrypt(new_password)
        # 由 SSO（OIDC/OAuth）创建的用户可能没有本地密码（`usr.password is None`）；
        # 此时跳过相等性检查，避免在 werkzeug 内部拆分哈希串时崩溃。
        if usr.password and check_password_hash(usr.password, psw):
            return "Same password, no need to update!"
        # 更新密码。
        UserService.update_user_password(usr.id, psw)
        return "Password updated successfully!"

    @staticmethod
    def update_user_activate_status(username, activate_status: str):
        """
        更新用户启用/停用状态。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
            activate_status: 目标状态字符串，支持 `on` / `off`。
        返回：
            状态更新结果提示文本。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        # 检查目标状态是否与当前状态不同。
        usr = user_list[0]
        # 先标准化激活状态字符串，再进行处理。
        _activate_status = activate_status.lower()
        target_status = {
            "on": ActiveEnum.ACTIVE.value,
            "off": ActiveEnum.INACTIVE.value,
        }.get(_activate_status)
        if not target_status:
            raise AdminException(f"Invalid activate_status: {activate_status}")
        if target_status == usr.is_active:
            return f"User activate status is already {_activate_status}!"
        # 更新激活状态。
        UserService.update_user(usr.id, {"is_active": target_status})
        return f"Turn {_activate_status} user activate status successfully!"

    @staticmethod
    def get_user_api_key(username: str) -> list[dict[str, Any]]:
        """
        查询指定用户的全部 API Key。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
        返回：
            API Key 字典列表。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list: list[Any] = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"More than one user with username '{username}' found!")

        usr: Any = user_list[0]
        # 对于拥有者租户，tenant_id 通常与 user_id 相同。
        tenant_id: str = usr.id

        # 查询该租户下的全部 API Key。
        api_keys: Any = APITokenService.query(tenant_id=tenant_id)

        result: list[dict[str, Any]] = []
        for key in api_keys:
            result.append(key.to_dict())

        return result

    @staticmethod
    def save_api_key(api_key: dict[str, Any]) -> bool:
        """
        持久化一条 API Key 记录。

        关键参数：
            api_key: 要保存的 API Key 信息字典。
        返回：
            保存成功返回 `True`，否则返回 `False`。
        """
        return APITokenService.save(**api_key)

    @staticmethod
    def delete_api_key(username: str, key: str) -> bool:
        """
        删除指定用户的一条 API Key。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
            key: 要删除的 API Key。
        返回：
            删除成功返回 `True`，否则返回 `False`。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list: list[Any] = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")

        usr: Any = user_list[0]
        # 对于拥有者租户，tenant_id 通常与 user_id 相同。
        tenant_id: str = usr.id

        # 删除目标 API Key。
        deleted_count: int = APITokenService.filter_delete([APIToken.tenant_id == tenant_id, APIToken.token == key])
        return deleted_count > 0

    @staticmethod
    def grant_admin(username: str):
        """
        授予用户管理员权限。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
        返回：
            授权结果提示文本。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")

        # 检查用户当前是否已经是管理员。
        usr = user_list[0]
        if usr.is_superuser:
            return f"{usr} is already superuser!"
        # 更新管理员标记。
        UserService.update_user(usr.id, {"is_superuser": True})
        return "Grant successfully!"

    @staticmethod
    def revoke_admin(username: str):
        """
        撤销用户管理员权限。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
        返回：
            撤销结果提示文本。
        """
        # 使用邮箱查找用户，并确保结果唯一。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        # 检查用户当前是否为管理员。
        usr = user_list[0]
        if not usr.is_superuser:
            return f"{usr} isn't superuser, yet!"
        # 更新管理员标记。
        UserService.update_user(usr.id, {"is_superuser": False})
        return "Revoke successfully!"


class UserServiceMgr:
    """查询用户关联资源，例如数据集、智能体和租户。"""

    @staticmethod
    def get_user_datasets(username):
        """
        获取用户可访问的数据集列表。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
        返回：
            数据集列表。
        """
        # 使用邮箱查找用户。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        # 找出用户所属租户。
        usr = user_list[0]
        tenants = TenantService.get_joined_tenants_by_user_id(usr.id)
        tenant_ids = [m["tenant_id"] for m in tenants]
        # 过滤出用户有权限访问或拥有的数据集。
        return KnowledgebaseService.get_all_kb_by_tenant_ids(tenant_ids, usr.id)

    @staticmethod
    def get_user_agents(username):
        """
        获取用户可访问的智能体列表。

        关键参数：
            username: 用户名，这里实际按邮箱定位。
        返回：
            精简后的智能体信息列表。
        """
        # 使用邮箱查找用户。
        user_list = UserService.query_user_by_email(username)
        if not user_list:
            raise UserNotFoundError(username)
        elif len(user_list) > 1:
            raise AdminException(f"Exist more than 1 user: {username}!")
        # 找出用户所属租户。
        usr = user_list[0]
        tenants = TenantService.get_joined_tenants_by_user_id(usr.id)
        tenant_ids = [m["tenant_id"] for m in tenants]
        # 过滤出用户有权限访问或拥有的智能体。
        res = UserCanvasService.get_all_agents_by_tenant_ids(tenant_ids, usr.id)
        return [{"title": r["title"], "permission": r["permission"], "canvas_category": r["canvas_category"].split("_")[0], "avatar": r["avatar"]} for r in res]

    @staticmethod
    def get_user_tenants(email: str) -> list[dict[str, Any]]:
        """
        获取用户关联的全部租户。

        关键参数：
            email: 用户邮箱。
        返回：
            租户信息字典列表。
        """
        users: list[Any] = UserService.query_user_by_email(email)
        if not users:
            raise UserNotFoundError(email)
        user: Any = users[0]

        tenants: list[dict[str, Any]] = UserTenantService.get_tenants_by_user_id(user.id)
        return tenants


class ServiceMgr:
    """管理端服务状态与详情查询入口。"""

    @staticmethod
    def get_all_services():
        """
        汇总所有可展示服务的状态信息。

        返回：
            服务配置与健康状态组成的列表。
        """
        doc_engine = os.getenv("DOC_ENGINE", "elasticsearch")
        result = []
        configs = SERVICE_CONFIGS.configs
        for service_id, config in enumerate(configs):
            config_dict = config.to_dict()
            if config_dict["service_type"] == "retrieval":
                if config_dict["extra"]["retrieval_type"] != doc_engine:
                    continue
            try:
                service_detail = ServiceMgr.get_service_details(service_id)
                if "status" in service_detail:
                    config_dict["status"] = service_detail["status"]
                else:
                    config_dict["status"] = "timeout"
            except Exception as e:
                logging.warning(f"Can't get service details, error: {e}")
                config_dict["status"] = "timeout"
            if not config_dict["host"]:
                config_dict["host"] = "-"
            if not config_dict["port"]:
                config_dict["port"] = "-"
            result.append(config_dict)
        return result

    @staticmethod
    def get_services_by_type(service_type_str: str):
        """
        按类型筛选服务。

        关键参数：
            service_type_str: 服务类型字符串。
        返回：
            预期返回筛选结果；当前实现直接抛出未实现异常。
        """
        raise AdminException("get_services_by_type: not implemented")

    @staticmethod
    def get_service_details(service_id: int):
        """
        获取指定服务的详细健康信息。

        关键参数：
            service_id: 服务在配置列表中的下标编号。
        返回：
            服务健康检查结果字典。
        """
        service_idx = int(service_id)
        configs = SERVICE_CONFIGS.configs
        if service_idx < 0 or service_idx >= len(configs):
            raise AdminException(f"invalid service_index: {service_idx}")

        service_config = configs[service_idx]

        # 如果检索服务类型与当前 `DOC_ENGINE` 不匹配，则不允许被查询。
        doc_engine = os.getenv("DOC_ENGINE", "elasticsearch")
        if service_config.service_type == "retrieval":
            if service_config.retrieval_type != doc_engine:
                raise AdminException(f"invalid service_index: {service_idx}")

        service_info = {"name": service_config.name, "detail_func_name": service_config.detail_func_name}

        detail_func = getattr(health_utils, service_info.get("detail_func_name"))
        res = detail_func()
        res.update({"service_name": service_info.get("name")})
        return res

    @staticmethod
    def shutdown_service(service_id: int):
        """
        关闭指定服务。

        关键参数：
            service_id: 服务编号。
        返回：
            预期返回关闭结果；当前实现直接抛出未实现异常。
        """
        raise AdminException("shutdown_service: not implemented")

    @staticmethod
    def restart_service(service_id: int):
        """
        重启指定服务。

        关键参数：
            service_id: 服务编号。
        返回：
            预期返回重启结果；当前实现直接抛出未实现异常。
        """
        raise AdminException("restart_service: not implemented")


class SettingsMgr:
    """系统设置管理器，负责变量格式化、校验和读写。"""

    @staticmethod
    def _format_setting(setting):
        """
        将设置对象格式化为接口返回字典。

        关键参数：
            setting: 系统设置对象。
        返回：
            统一格式的设置字典。
        """
        return {
            "data_type": setting.data_type,
            "name": setting.name,
            "setting_type": "config",
            "value": setting.value,
        }

    @staticmethod
    def _validate_value(name: str, data_type: str, value: str):
        """
        按声明的数据类型校验设置值。

        关键参数：
            name: 设置名称。
            data_type: 设置声明的数据类型。
            value: 待校验的设置值。
        返回：
            无；校验失败时抛出异常。
        """
        data_type = data_type.lower()
        value = str(value)
        if data_type == "string":
            return
        if data_type == "integer":
            try:
                int(value)
            except ValueError:
                raise AdminException(f"Invalid integer value for {name}: {value}")
            return
        if data_type in {"bool", "boolean"}:
            if value not in {"true", "false"}:
                raise AdminException(f"Invalid bool value for {name}: expected true or false")
            return
        if data_type == "json":
            try:
                json.loads(value)
            except json.JSONDecodeError:
                raise AdminException(f"Invalid JSON value for {name}")
            return
        raise AdminException(f"Unsupported data type for {name}: {data_type}")

    @staticmethod
    def _infer_data_type(name: str):
        """
        根据设置名称推断默认数据类型。

        关键参数：
            name: 设置名称。
        返回：
            推断出的数据类型字符串。
        """
        if name.startswith("sandbox."):
            return "json"
        if name.endswith(".enabled"):
            return "bool"
        return "string"

    @staticmethod
    def get_all():
        """
        获取全部系统设置。

        返回：
            格式化后的系统设置列表。
        """
        settings = SystemSettingsService.get_all(reverse=False, order_by="name")
        result = []
        for setting in settings:
            result.append(SettingsMgr._format_setting(setting))
        return result

    @staticmethod
    def get_by_name(name: str):
        """
        按名称或名称前缀查询系统设置。

        关键参数：
            name: 设置名称或前缀。
        返回：
            匹配到的设置列表。
        """
        settings = SystemSettingsService.get_by_name(name)
        if len(settings) == 0:
            settings = SystemSettingsService.get_by_name_prefix(name)
            if len(settings) == 0:
                raise AdminException(f"Can't get setting: {name}")
        result = []
        for setting in settings:
            result.append(SettingsMgr._format_setting(setting))
        return result

    @staticmethod
    def update_by_name(name: str, value: str):
        """
        更新或创建一条系统设置。

        关键参数：
            name: 设置名称。
            value: 设置值。
        返回：
            无；成功时直接写入数据库。
        """
        settings = SystemSettingsService.get_by_name(name)
        if len(settings) == 1:
            setting = settings[0]
            SettingsMgr._validate_value(name, setting.data_type, value)
            setting.value = value
            setting_dict = setting.to_dict()
            SystemSettingsService.update_by_name(name, setting_dict)
        elif len(settings) > 1:
            raise AdminException(f"Can't update more than 1 setting: {name}")
        else:
            # 如果设置不存在，则创建一条新记录。

            # 根据名称推断数据类型，再进行值校验。
            data_type = SettingsMgr._infer_data_type(name)
            SettingsMgr._validate_value(name, data_type, value)

            new_setting = {
                "name": name,
                "value": str(value),
                "source": "admin",
                "data_type": data_type,
            }
            SystemSettingsService.save(**new_setting)


class ConfigMgr:
    """把已加载的服务配置转换成接口可返回的列表。"""

    @staticmethod
    def get_all():
        """
        获取全部服务配置。

        返回：
            服务配置字典列表。
        """
        result = []
        configs = SERVICE_CONFIGS.configs
        for config in configs:
            config_dict = config.to_dict()
            result.append(config_dict)
        return result


class EnvironmentsMgr:
    """汇总管理端关注的关键环境变量。"""

    @staticmethod
    def get_all():
        """
        获取当前环境中的关键配置项。

        返回：
            环境变量名和值组成的列表。
        """
        result = []

        env_kv = {"env": "DOC_ENGINE", "value": os.getenv("DOC_ENGINE")}
        result.append(env_kv)

        env_kv = {"env": "DEFAULT_SUPERUSER_EMAIL", "value": os.getenv("DEFAULT_SUPERUSER_EMAIL", "admin@ragflow.io")}
        result.append(env_kv)

        env_kv = {"env": "DB_TYPE", "value": os.getenv("DB_TYPE", "mysql")}
        result.append(env_kv)

        env_kv = {"env": "DEVICE", "value": os.getenv("DEVICE", "cpu")}
        result.append(env_kv)

        env_kv = {"env": "STORAGE_IMPL", "value": os.getenv("STORAGE_IMPL", "MINIO")}
        result.append(env_kv)

        return result


class SandboxMgr:
    """沙箱提供方配置与连通性测试管理器。"""

    # 沙箱提供方注册表，包含展示名称、说明和标签。
    PROVIDER_REGISTRY = {
        "local": {
            "name": "Local",
            "description": "Execute code directly on the current host process.",
            "tags": ["local", "host", "minimal"],
        },
        "self_managed": {
            "name": "Self-Managed",
            "description": "On-premise deployment using Daytona/Docker",
            "tags": ["self-hosted", "low-latency", "secure"],
        },
        "ssh": {
            "name": "SSH",
            "description": "Execute code on a remote machine over SSH.",
            "tags": ["remote", "ssh", "custom-runtime"],
        },
        "aliyun_codeinterpreter": {
            "name": "Aliyun Code Interpreter",
            "description": "Aliyun Function Compute Code Interpreter - Code execution in serverless microVMs",
            "tags": ["saas", "cloud", "scalable", "aliyun"],
        },
        "e2b": {
            "name": "E2B",
            "description": "E2B Cloud - Code Execution Sandboxes",
            "tags": ["saas", "fast", "global"],
        },
    }

    @staticmethod
    def list_providers():
        """
        列出所有可选沙箱提供方。

        返回：
            提供方元信息列表。
        """
        result = []
        for provider_id, metadata in SandboxMgr.PROVIDER_REGISTRY.items():
            result.append({"id": provider_id, **metadata})
        return result

    @staticmethod
    def get_provider_config_schema(provider_id: str):
        """
        获取指定提供方的配置模式定义。

        关键参数：
            provider_id: 提供方标识。
        返回：
            配置字段模式字典。
        """
        from agent.sandbox.providers import (
            LocalProvider,
            SelfManagedProvider,
            SSHProvider,
            AliyunCodeInterpreterProvider,
            E2BProvider,
        )

        schemas = {
            "local": LocalProvider.get_config_schema(),
            "self_managed": SelfManagedProvider.get_config_schema(),
            "ssh": SSHProvider.get_config_schema(),
            "aliyun_codeinterpreter": AliyunCodeInterpreterProvider.get_config_schema(),
            "e2b": E2BProvider.get_config_schema(),
        }

        if provider_id not in schemas:
            raise AdminException(f"Unknown provider: {provider_id}")

        return schemas.get(provider_id, {})

    @staticmethod
    def get_config():
        """
        获取当前生效的沙箱配置。

        返回：
            包含当前提供方类型和配置字典的结果。
        """
        try:
            # 先读取当前激活的提供方类型。
            provider_type_settings = SystemSettingsService.get_by_name("sandbox.provider_type")
            if not provider_type_settings:
                provider_type = "self_managed"
            else:
                provider_type = provider_type_settings[0].value

            # 再读取该提供方对应的配置内容。
            provider_config_settings = SystemSettingsService.get_by_name(f"sandbox.{provider_type}")
            if not provider_config_settings:
                provider_config = {}
            else:
                try:
                    provider_config = json.loads(provider_config_settings[0].value)
                except json.JSONDecodeError:
                    provider_config = {}

            if not provider_config:
                schema = SandboxMgr.get_provider_config_schema(provider_type)
                provider_config = {}
                for field_name, field_schema in schema.items():
                    if field_schema.get("readonly"):
                        continue
                    if field_schema.get("default") is not None:
                        provider_config[field_name] = field_schema["default"]

            return {
                "provider_type": provider_type,
                "config": provider_config,
            }
        except Exception as e:
            raise AdminException(f"Failed to get sandbox config: {str(e)}")

    @staticmethod
    def set_config(provider_type: str, config: dict, set_active: bool = True):
        """
        设置沙箱提供方配置。

        关键参数：
            provider_type: 提供方标识，例如 `"self_managed"`、`"e2b"`。
            config: 提供方配置字典。
            set_active: 若为 `True`，同时切换当前激活提供方；若为 `False`，
                只更新配置但不切换生效项。
        返回：
            包含更新后 `provider_type` 与 `config` 的字典。
        """
        from agent.sandbox.providers import (
            LocalProvider,
            SelfManagedProvider,
            SSHProvider,
            AliyunCodeInterpreterProvider,
            E2BProvider,
        )

        try:
            # 先校验提供方类型是否合法。
            if provider_type not in SandboxMgr.PROVIDER_REGISTRY:
                raise AdminException(f"Unknown provider type: {provider_type}")

            # 读取该提供方的配置模式，供后续逐字段校验。
            schema = SandboxMgr.get_provider_config_schema(provider_type)

            # 按配置模式逐项校验输入配置。
            for field_name, field_schema in schema.items():
                if field_schema.get("required", False) and field_name not in config:
                    raise AdminException(f"Required field '{field_name}' is missing")

                # 校验字段类型。
                if field_name in config:
                    field_type = field_schema.get("type")
                    if field_type == "integer":
                        if not isinstance(config[field_name], int):
                            raise AdminException(f"Field '{field_name}' must be an integer")
                    elif field_type == "string":
                        if not isinstance(config[field_name], str):
                            raise AdminException(f"Field '{field_name}' must be a string")
                    elif field_type == "boolean":
                        if not isinstance(config[field_name], bool):
                            raise AdminException(f"Field '{field_name}' must be a boolean")

                    # 如果是整数，再检查取值范围。
                    if field_type == "integer" and field_name in config:
                        min_val = field_schema.get("min")
                        max_val = field_schema.get("max")
                        if min_val is not None and config[field_name] < min_val:
                            raise AdminException(f"Field '{field_name}' must be >= {min_val}")
                        if max_val is not None and config[field_name] > max_val:
                            raise AdminException(f"Field '{field_name}' must be <= {max_val}")

            # 执行提供方自己的额外校验逻辑。
            provider_classes = {
                "local": LocalProvider,
                "self_managed": SelfManagedProvider,
                "ssh": SSHProvider,
                "aliyun_codeinterpreter": AliyunCodeInterpreterProvider,
                "e2b": E2BProvider,
            }
            provider = provider_classes[provider_type]()
            is_valid, error_msg = provider.validate_config(config)
            if not is_valid:
                raise AdminException(f"Provider validation failed: {error_msg}")

            # 只有在需要切换时才更新当前激活的 provider_type。
            if set_active:
                SettingsMgr.update_by_name("sandbox.provider_type", provider_type)

            # 无论是否切换激活项，都要更新对应提供方的配置。
            config_json = json.dumps(config)
            SettingsMgr.update_by_name(f"sandbox.{provider_type}", config_json)
            from agent.sandbox.client import reload_provider

            reload_provider()

            return {"provider_type": provider_type, "config": config}
        except AdminException:
            raise
        except Exception as e:
            raise AdminException(f"Failed to set sandbox config: {str(e)}")

    @staticmethod
    def test_connection(provider_type: str, config: dict):
        """
        通过执行一段简单脚本测试沙箱提供方连通性。

        做什么：
            临时创建一个沙箱实例并运行测试代码，以确认认证信息可用、
            实例能够创建，以及代码执行能力正常。
        关键参数：
            provider_type: 提供方标识。
            config: 提供方配置字典。
        返回：
            包含标准输出、错误输出、退出码和执行耗时的测试结果字典。
        """
        try:
            from agent.sandbox.providers import (
                LocalProvider,
                SelfManagedProvider,
                SSHProvider,
                AliyunCodeInterpreterProvider,
                E2BProvider,
            )

            # 根据提供方类型实例化具体 provider。
            provider_classes = {
                "local": LocalProvider,
                "self_managed": SelfManagedProvider,
                "ssh": SSHProvider,
                "aliyun_codeinterpreter": AliyunCodeInterpreterProvider,
                "e2b": E2BProvider,
            }

            if provider_type not in provider_classes:
                raise AdminException(f"Unknown provider type: {provider_type}")

            provider = provider_classes[provider_type]()

            # 使用传入配置初始化 provider。
            if not provider.initialize(config):
                raise AdminException(f"Failed to initialize provider '{provider_type}'")

            # 创建一个临时沙箱实例用于测试。
            instance = provider.create_instance(template="python")
            if not instance:
                raise AdminException("Failed to create sandbox instance.")

            try:
                # 尽量保持探测脚本覆盖面接近真实执行，
                # 但避免使用 `sys`，因为沙箱安全分析器会拦截它。
                test_code = """
import json
import math


def main() -> dict:
    left = 2
    right = 2
    print(f"2 + 2 = {left + right}")
    print(f"JSON dump: {json.dumps({'test': 'data', 'value': 123})}")
    print(f"Math.sqrt(16) = {math.sqrt(16)}")
    print("TEST_PASSED")
    return {"ok": True, "provider_test": "TEST_PASSED"}
"""

                # 带超时地执行测试代码。
                execution_result = provider.execute_code(
                    instance_id=instance.instance_id,
                    code=test_code,
                    language="python",
                    timeout=10,
                )
            finally:
                try:
                    provider.destroy_instance(instance.instance_id)
                    logging.info(f"Cleaned up test instance {instance.instance_id}")
                except Exception as cleanup_error:
                    logging.warning(f"Failed to cleanup test instance {instance.instance_id}: {cleanup_error}")

            # 组装更易读的测试结果消息。
            success = execution_result.exit_code == 0 and "TEST_PASSED" in execution_result.stdout

            message_parts = [f"Test {success and 'PASSED' or 'FAILED'}", f"Exit code: {execution_result.exit_code}", f"Execution time: {execution_result.execution_time:.2f}s"]

            if execution_result.stdout.strip():
                stdout_preview = execution_result.stdout.strip()[:200]
                message_parts.append(f"Output: {stdout_preview}...")

            if execution_result.stderr.strip():
                stderr_preview = execution_result.stderr.strip()[:200]
                message_parts.append(f"Errors: {stderr_preview}...")

            message = " | ".join(message_parts)

            return {
                "success": success,
                "message": message,
                "details": {
                    "exit_code": execution_result.exit_code,
                    "execution_time": execution_result.execution_time,
                    "stdout": execution_result.stdout,
                    "stderr": execution_result.stderr,
                },
            }

        except AdminException:
            raise
        except Exception as e:
            import traceback

            error_details = traceback.format_exc()
            raise AdminException(f"Connection test failed: {str(e)}\\n\\nStack trace:\\n{error_details}")
