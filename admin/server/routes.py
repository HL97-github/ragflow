"""
================================================================================
管理端 HTTP 路由
================================================================================

【这个文件是干什么的？】
  定义管理端所有 HTTP 接口，包括管理员登录、用户管理、服务管理、角色管理、
  系统变量、环境信息、沙箱配置和日志级别等运维能力。
【在项目中的角色】
  - 作为管理端 Flask Blueprint 的路由入口
  - 负责接收请求、做基础参数校验，再调用 `services.py` / `roles.py`
  - 统一把成功结果或异常转换成标准 JSON 响应
【几个初学者需要知道的概念】
  - 路由函数：一个 URL 对应的处理函数
  - Blueprint：把一组路由组织到一个逻辑模块下
  - 装饰器栈：这里常见 `@login_required` 和 `@check_admin_auth`
【谁调用它？】
  - `admin_server.py` 注册蓝图后，由 Flask/Werkzeug 在收到 HTTP 请求时调用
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

import secrets
import logging
from typing import Any

from common.time_utils import current_timestamp, datetime_format
from datetime import datetime
from flask import Blueprint, Response, request
from flask_login import current_user, login_required, logout_user

from auth import login_verify, login_admin, check_admin_auth
from responses import success_response, error_response
from services import UserMgr, ServiceMgr, UserServiceMgr, SettingsMgr, ConfigMgr, EnvironmentsMgr, SandboxMgr
from roles import RoleMgr
from api.common.exceptions import AdminException
from common.versions import get_ragflow_version
from api.utils.api_utils import generate_confirmation_token
from common.log_utils import get_log_levels, set_log_level

admin_bp = Blueprint("admin", __name__, url_prefix="/api/v1/admin")


@admin_bp.route("/ping", methods=["GET"])
def ping():
    """
    返回管理端存活探针响应。

    返回：
        固定的成功响应，消息体为 `pong`。
    """
    return success_response(message="pong")


@admin_bp.route("/login", methods=["POST"])
def login():
    """
    处理管理员登录请求。

    做什么：
        从请求体读取邮箱和密码，调用鉴权逻辑登录管理员。
    返回：
        登录成功时返回用户与 token 信息；失败时返回错误响应。
    """
    if not request.json:
        return error_response("Authorize admin failed.", 400)
    try:
        email = request.json.get("email", "")
        password = request.json.get("password", "")
        return login_admin(email, password)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/logout", methods=["GET"])
@login_required
def logout():
    """
    处理管理员退出登录请求。

    做什么：
        使当前用户的访问令牌失效，并清理登录态。
    返回：
        退出成功时返回布尔值 `True`；失败时返回错误响应。
    """
    try:
        current_user.access_token = f"INVALID_{secrets.token_hex(16)}"
        current_user.save()
        logout_user()
        return success_response(True)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/auth", methods=["GET"])
@login_verify
def auth_admin():
    """
    校验当前基础认证是否通过。

    返回：
        通过时返回“管理员已授权”的成功响应；异常时返回错误响应。
    """
    try:
        return success_response(None, "Admin is authorized", 0)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users", methods=["GET"])
@login_required
@check_admin_auth
def list_users():
    """
    列出系统中的全部用户概要信息。

    返回：
        包含用户列表的成功响应；失败时返回错误响应。
    """
    try:
        users = UserMgr.get_all_users()
        return success_response(users, "Get all users", 0)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users", methods=["POST"])
@login_required
@check_admin_auth
def create_user():
    """
    创建一个新用户。

    做什么：
        校验请求体中是否包含用户名和密码，再调用用户管理逻辑完成创建。
    返回：
        创建成功时返回脱敏后的用户信息；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "username" not in data or "password" not in data:
            return error_response("Username and password are required", 400)

        username = data["username"]
        password = data["password"]
        role = data.get("role", "user")

        res = UserMgr.create_user(username, password, role)
        if res["success"]:
            user_info = res["user_info"]
            user_info.pop("password")  # 不要把密码返回给调用方。
            return success_response(user_info, "User created successfully")
        else:
            return error_response("create user failed")

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e))


@admin_bp.route("/users/<username>", methods=["DELETE"])
@login_required
@check_admin_auth
def delete_user(username):
    """
    删除指定用户及其关联数据。

    关键参数：
        username: 要删除的用户名，这里实际是邮箱。
    返回：
        删除成功时返回成功响应；失败时返回错误响应。
    """
    try:
        res = UserMgr.delete_user(username)
        if res["success"]:
            return success_response(None, res["message"])
        else:
            return error_response(res["message"])

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/password", methods=["PUT"])
@login_required
@check_admin_auth
def change_password(username):
    """
    修改指定用户的密码。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        修改成功时返回提示信息；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "new_password" not in data:
            return error_response("New password is required", 400)

        new_password = data["new_password"]
        msg = UserMgr.update_user_password(username, new_password)
        return success_response(None, msg)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/activate", methods=["PUT"])
@login_required
@check_admin_auth
def alter_user_activate_status(username):
    """
    调整指定用户的启用状态。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        更新成功时返回提示信息；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if current_user.email == username:
            return error_response(f"can't alter current user status: {username}", 409)
        if not data or "activate_status" not in data:
            return error_response("Activation status is required", 400)
        activate_status = data["activate_status"]
        msg = UserMgr.update_user_activate_status(username, activate_status)
        return success_response(None, msg)
    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/admin", methods=["PUT"])
@login_required
@check_admin_auth
def grant_admin(username):
    """
    将指定用户提升为管理员。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        授权成功时返回提示信息；失败时返回错误响应。
    """
    try:
        if current_user.email == username:
            return error_response(f"can't grant current user: {username}", 409)
        msg = UserMgr.grant_admin(username)
        return success_response(None, msg)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/admin", methods=["DELETE"])
@login_required
@check_admin_auth
def revoke_admin(username):
    """
    撤销指定用户的管理员权限。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        撤销成功时返回提示信息；失败时返回错误响应。
    """
    try:
        if current_user.email == username:
            return error_response(f"can't grant current user: {username}", 409)
        msg = UserMgr.revoke_admin(username)
        return success_response(None, msg)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>", methods=["GET"])
@login_required
@check_admin_auth
def get_user_details(username):
    """
    查询指定用户的详细信息。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        包含用户详情的成功响应；失败时返回错误响应。
    """
    try:
        user_details = UserMgr.get_user_details(username)
        return success_response(user_details)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/datasets", methods=["GET"])
@login_required
@check_admin_auth
def get_user_datasets(username):
    """
    查询指定用户可见的数据集列表。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        包含数据集列表的成功响应；失败时返回错误响应。
    """
    try:
        datasets_list = UserServiceMgr.get_user_datasets(username)
        return success_response(datasets_list)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/agents", methods=["GET"])
@login_required
@check_admin_auth
def get_user_agents(username):
    """
    查询指定用户可见的智能体列表。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        包含智能体列表的成功响应；失败时返回错误响应。
    """
    try:
        agents_list = UserServiceMgr.get_user_agents(username)
        return success_response(agents_list)

    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/services", methods=["GET"])
@login_required
@check_admin_auth
def get_services():
    """
    获取管理端识别到的全部服务状态。

    返回：
        包含服务列表的成功响应；失败时返回错误响应。
    """
    try:
        services = ServiceMgr.get_all_services()
        return success_response(services, "Get all services", 0)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/service_types/<service_type>", methods=["GET"])
@login_required
@check_admin_auth
def get_services_by_type(service_type_str):
    """
    按服务类型筛选服务列表。

    关键参数：
        service_type_str: 服务类型字符串。
    返回：
        包含筛选结果的成功响应；失败时返回错误响应。
    """
    try:
        services = ServiceMgr.get_services_by_type(service_type_str)
        return success_response(services)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/services/<service_id>", methods=["GET"])
@login_required
@check_admin_auth
def get_service(service_id):
    """
    获取单个服务的详细状态。

    关键参数：
        service_id: 服务在配置列表中的编号。
    返回：
        包含服务详情的成功响应；失败时返回错误响应。
    """
    try:
        services = ServiceMgr.get_service_details(service_id)
        return success_response(services)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/services/<service_id>", methods=["DELETE"])
@login_required
@check_admin_auth
def shutdown_service(service_id):
    """
    请求关闭指定服务。

    关键参数：
        service_id: 服务在配置列表中的编号。
    返回：
        包含关闭结果的成功响应；失败时返回错误响应。
    """
    try:
        services = ServiceMgr.shutdown_service(service_id)
        return success_response(services)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/services/<service_id>", methods=["PUT"])
@login_required
@check_admin_auth
def restart_service(service_id):
    """
    请求重启指定服务。

    关键参数：
        service_id: 服务在配置列表中的编号。
    返回：
        包含重启结果的成功响应；失败时返回错误响应。
    """
    try:
        services = ServiceMgr.restart_service(service_id)
        return success_response(services)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles", methods=["POST"])
@login_required
@check_admin_auth
def create_role():
    """
    创建一个角色。

    返回：
        创建成功时返回角色创建结果；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "role_name" not in data:
            return error_response("Role name is required", 400)
        role_name: str = data["role_name"]
        description: str = data["description"]
        res = RoleMgr.create_role(role_name, description)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles/<role_name>", methods=["PUT"])
@login_required
@check_admin_auth
def update_role(role_name: str):
    """
    更新角色描述。

    关键参数：
        role_name: 目标角色名。
    返回：
        更新成功时返回结果；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "description" not in data:
            return error_response("Role description is required", 400)
        description: str = data["description"]
        res = RoleMgr.update_role_description(role_name, description)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles/<role_name>", methods=["DELETE"])
@login_required
@check_admin_auth
def delete_role(role_name: str):
    """
    删除指定角色。

    关键参数：
        role_name: 目标角色名。
    返回：
        删除成功时返回结果；失败时返回错误响应。
    """
    try:
        res = RoleMgr.delete_role(role_name)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles", methods=["GET"])
@login_required
@check_admin_auth
def list_roles():
    """
    获取角色列表。

    返回：
        角色列表成功响应；失败时返回错误响应。
    """
    try:
        res = RoleMgr.list_roles()
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles/<role_name>/permission", methods=["GET"])
@login_required
@check_admin_auth
def get_role_permission(role_name: str):
    """
    查询角色权限。

    关键参数：
        role_name: 目标角色名。
    返回：
        权限查询结果；失败时返回错误响应。
    """
    try:
        res = RoleMgr.get_role_permission(role_name)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles/<role_name>/permission", methods=["POST"])
@login_required
@check_admin_auth
def grant_role_permission(role_name: str):
    """
    给角色授予权限。

    关键参数：
        role_name: 目标角色名。
    返回：
        授权结果成功响应；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "actions" not in data or "resource" not in data:
            return error_response("Permission is required", 400)
        actions: list = data["actions"]
        resource: str = data["resource"]
        res = RoleMgr.grant_role_permission(role_name, actions, resource)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/roles/<role_name>/permission", methods=["DELETE"])
@login_required
@check_admin_auth
def revoke_role_permission(role_name: str):
    """
    撤销角色权限。

    关键参数：
        role_name: 目标角色名。
    返回：
        撤权结果成功响应；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "actions" not in data or "resource" not in data:
            return error_response("Permission is required", 400)
        actions: list = data["actions"]
        resource: str = data["resource"]
        res = RoleMgr.revoke_role_permission(role_name, actions, resource)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<user_name>/role", methods=["PUT"])
@login_required
@check_admin_auth
def update_user_role(user_name: str):
    """
    修改用户所属角色。

    关键参数：
        user_name: 目标用户名。
    返回：
        调整结果成功响应；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "role_name" not in data:
            return error_response("Role name is required", 400)
        role_name: str = data["role_name"]
        res = RoleMgr.update_user_role(user_name, role_name)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<user_name>/permission", methods=["GET"])
@login_required
@check_admin_auth
def get_user_permission(user_name: str):
    """
    查询用户权限。

    关键参数：
        user_name: 目标用户名。
    返回：
        用户权限成功响应；失败时返回错误响应。
    """
    try:
        res = RoleMgr.get_user_permission(user_name)
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/variables", methods=["PUT"])
@login_required
@check_admin_auth
def set_variable():
    """
    设置一个系统变量。

    返回：
        设置成功时返回提示信息；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "var_name" not in data:
            return error_response("Var name is required", 400)

        if "var_value" not in data:
            return error_response("Var value is required", 400)
        var_name: str = data["var_name"]
        var_value: str = data["var_value"]

        SettingsMgr.update_by_name(var_name, var_value)
        return success_response(None, "Set variable successfully")
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/variables", methods=["GET"])
@login_required
@check_admin_auth
def get_variable():
    """
    获取系统变量。

    做什么：
        当请求体为空时列出全部变量；否则按名称查询指定变量。
    返回：
        变量列表或变量详情的成功响应；失败时返回错误响应。
    """
    try:
        if request.content_length is None or request.content_length == 0:
            # 列出全部变量。
            res = list(SettingsMgr.get_all())
            return success_response(res)

        # 获取单个变量。
        data = request.get_json()
        if not data or "var_name" not in data:
            return error_response("Var name is required", 400)
        var_name: str = data["var_name"]
        res = SettingsMgr.get_by_name(var_name)
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/configs", methods=["GET"])
@login_required
@check_admin_auth
def get_config():
    """
    获取已加载的服务配置列表。

    返回：
        配置列表成功响应；失败时返回错误响应。
    """
    try:
        res = list(ConfigMgr.get_all())
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/environments", methods=["GET"])
@login_required
@check_admin_auth
def get_environments():
    """
    获取管理端关注的关键环境变量。

    返回：
        环境变量列表成功响应；失败时返回错误响应。
    """
    try:
        res = list(EnvironmentsMgr.get_all())
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/keys", methods=["POST"])
@login_required
@check_admin_auth
def generate_user_api_key(username: str) -> tuple[Response, int]:
    """
    为指定用户生成一条新的 API Key。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        生成成功时返回 Key 详情；失败时返回错误响应。
    """
    try:
        user_details: list[dict[str, Any]] = UserMgr.get_user_details(username)
        if not user_details:
            return error_response("User not found!", 404)
        tenants: list[dict[str, Any]] = UserServiceMgr.get_user_tenants(username)
        if not tenants:
            return error_response("Tenant not found!", 404)
        tenant_id: str = tenants[0]["tenant_id"]
        key: str = generate_confirmation_token()
        obj: dict[str, Any] = {
            "tenant_id": tenant_id,
            "token": key,
            "beta": generate_confirmation_token().replace("ragflow-", "")[:32],
            "create_time": current_timestamp(),
            "create_date": datetime_format(datetime.now()),
            "update_time": None,
            "update_date": None,
        }

        if not UserMgr.save_api_key(obj):
            return error_response("Failed to generate API key!", 500)
        return success_response(obj, "API key generated successfully")
    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/keys", methods=["GET"])
@login_required
@check_admin_auth
def get_user_api_keys(username: str) -> tuple[Response, int]:
    """
    获取指定用户的全部 API Key。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
    返回：
        API Key 列表成功响应；失败时返回错误响应。
    """
    try:
        api_keys: list[dict[str, Any]] = UserMgr.get_user_api_key(username)
        return success_response(api_keys, "Get user API keys")
    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/users/<username>/keys/<key>", methods=["DELETE"])
@login_required
@check_admin_auth
def delete_user_api_key(username: str, key: str) -> tuple[Response, int]:
    """
    删除指定用户的一条 API Key。

    关键参数：
        username: 目标用户名，这里实际是邮箱。
        key: 要删除的 API Key 字符串。
    返回：
        删除成功时返回成功响应；失败时返回错误响应。
    """
    try:
        deleted = UserMgr.delete_api_key(username, key)
        if deleted:
            return success_response(None, "API key deleted successfully")
        else:
            return error_response("API key not found or could not be deleted", 404)
    except AdminException as e:
        return error_response(e.message, e.code)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/version", methods=["GET"])
@login_required
@check_admin_auth
def show_version():
    """
    获取当前管理端对应的 RAGFlow 版本。

    返回：
        包含版本号的成功响应；失败时返回错误响应。
    """
    try:
        res = {"version": get_ragflow_version()}
        return success_response(res)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/sandbox/providers", methods=["GET"])
@login_required
@check_admin_auth
def list_sandbox_providers():
    """
    列出所有可用的沙箱提供方。

    返回：
        包含提供方列表的成功响应；失败时返回错误响应。
    """
    try:
        res = SandboxMgr.list_providers()
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/sandbox/providers/<provider_id>/schema", methods=["GET"])
@login_required
@check_admin_auth
def get_sandbox_provider_schema(provider_id: str):
    """
    获取指定沙箱提供方的配置模式。

    关键参数：
        provider_id: 沙箱提供方标识。
    返回：
        包含配置字段定义的成功响应；失败时返回错误响应。
    """
    try:
        res = SandboxMgr.get_provider_config_schema(provider_id)
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/sandbox/config", methods=["GET"])
@login_required
@check_admin_auth
def get_sandbox_config():
    """
    获取当前生效的沙箱配置。

    返回：
        包含当前提供方与配置内容的成功响应；失败时返回错误响应。
    """
    try:
        res = SandboxMgr.get_config()
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/sandbox/config", methods=["POST"])
@login_required
@check_admin_auth
def set_sandbox_config():
    """
    设置沙箱提供方配置。

    做什么：
        从请求体读取提供方类型、配置内容与是否设为当前激活项，然后写入系统设置。
    返回：
        更新后的配置成功响应；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data:
            logging.error("set_sandbox_config: Request body is required")
            return error_response("Request body is required", 400)

        provider_type = data.get("provider_type")
        if not provider_type:
            logging.error("set_sandbox_config: provider_type is required")
            return error_response("provider_type is required", 400)

        config = data.get("config", {})
        set_active = data.get("set_active", True)  # 默认设为 True，以兼容旧调用方。

        logging.info(f"set_sandbox_config: provider_type={provider_type}, set_active={set_active}")
        logging.info(f"set_sandbox_config: config keys={list(config.keys())}")

        res = SandboxMgr.set_config(provider_type, config, set_active)
        return success_response(res, "Sandbox configuration updated successfully")
    except AdminException as e:
        logging.exception("set_sandbox_config AdminException")
        return error_response(str(e), 400)
    except Exception as e:
        logging.exception("set_sandbox_config unexpected error")
        return error_response(str(e), 500)


@admin_bp.route("/sandbox/test", methods=["POST"])
@login_required
@check_admin_auth
def test_sandbox_connection():
    """
    测试指定沙箱提供方的连通性。

    返回：
        包含测试结果、输出与耗时的成功响应；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data:
            return error_response("Request body is required", 400)

        provider_type = data.get("provider_type")
        if not provider_type:
            return error_response("provider_type is required", 400)

        config = data.get("config", {})
        res = SandboxMgr.test_connection(provider_type, config)
        return success_response(res)
    except AdminException as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/log_levels", methods=["GET"])
@login_required
@check_admin_auth
def get_logger_levels():
    """
    获取各个包当前的日志级别。

    返回：
        日志级别列表成功响应；失败时返回错误响应。
    """
    try:
        res = get_log_levels()
        return success_response(res, "Get log levels", 0)
    except Exception as e:
        return error_response(str(e), 500)


@admin_bp.route("/log_levels", methods=["PUT"])
@login_required
@check_admin_auth
def set_logger_level():
    """
    设置指定包的日志级别。

    返回：
        设置成功时返回新级别；失败时返回错误响应。
    """
    try:
        data = request.get_json()
        if not data or "pkg_name" not in data or "level" not in data:
            return error_response("pkg_name and level are required", 400)

        pkg_name = data["pkg_name"]
        level = data["level"]
        if not isinstance(pkg_name, str) or not isinstance(level, str):
            return error_response("pkg_name and level must be strings", 400)

        success = set_log_level(pkg_name, level)
        if success:
            return success_response({"pkg_name": pkg_name, "level": level}, "Log level updated successfully")
        else:
            return error_response(f"Invalid log level: {level}", 400)
    except Exception as e:
        return error_response(str(e), 500)
