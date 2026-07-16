"""
================================================================================
管理端登录鉴权
================================================================================

【这个文件是干什么的？】
  负责管理端管理员登录、请求鉴权、默认管理员初始化，以及管理员租户的补建。
【在项目中的角色】
  - 为 `routes.py` 提供登录校验与管理员权限校验装饰器
  - 将 JWT/访问令牌 与数据库用户记录关联起来
  - 确保系统首次启动时至少存在一个可用管理员
【几个初学者需要知道的概念】
  - `request_loader`：`flask_login` 按请求动态加载当前用户的钩子
  - access token：这里持久化到数据库，用来识别登录后的管理员
  - 装饰器：给路由函数统一加上鉴权或权限判断逻辑
【谁调用它？】
  - `admin_server.py` 在服务启动时调用初始化函数
  - `routes.py` 中的登录接口和受保护接口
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


import logging
import uuid
from functools import wraps
from datetime import datetime

from flask import jsonify, request
from flask_login import current_user, login_user

from api.common.exceptions import AdminException, UserNotFoundError
from api.common.base64 import encode_to_base64
from api.db.services import UserService
from api.db import UserTenantRole
from api.db.services.user_service import TenantService, UserTenantService
from common.constants import ActiveEnum, StatusEnum
from api.utils.crypt import decrypt
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, datetime_format, get_format_time
from common.connection_utils import sync_construct_response
from common import settings


def setup_auth(login_manager):
    """
    配置 Flask-Login 的按请求加载用户逻辑。

    关键参数：
        login_manager: Flask 登录管理器实例，用来注册 `request_loader`。
    返回：
        无。函数通过内部装饰器把鉴权钩子挂到 `login_manager` 上。
    """
    @login_manager.request_loader
    def load_user(web_request):
        """
        从请求头中解析管理员用户。

        关键参数：
            web_request: 当前 Flask 请求对象，用于读取 `Authorization` 请求头。
        返回：
            匹配到的用户对象；如果令牌缺失、无效或数据库中不存在，则返回 `None`。
        """
        # Authorization 请求头中保存的是经过 JWT 封装的访问令牌。
        # 这里先解码拿到 UUID，再去数据库查询对应用户。
        from itsdangerous.url_safe import URLSafeTimedSerializer as Serializer
        from common import settings

        authorization = web_request.headers.get("Authorization")
        if authorization:
            try:
                # 如果存在 `Bearer ` 前缀，先去掉前缀。
                jwt_token = authorization
                if jwt_token.startswith("Bearer "):
                    jwt_token = jwt_token[7:]

                jwt_token = jwt_token.strip()
                if not jwt_token:
                    logging.warning("Authentication attempt with empty JWT token")
                    return None

                # 解码 JWT，取出其中保存的 UUID access_token。
                jwt = Serializer(secret_key=settings.get_secret_key())
                access_token = str(jwt.loads(jwt_token))

                if not access_token or not access_token.strip():
                    logging.warning("Authentication attempt with empty access token after JWT decode")
                    return None

                # 数据库中的 access_token 使用 UUID，通常至少包含 32 个十六进制字符。
                if len(access_token) < 32:
                    logging.warning(f"Authentication attempt with invalid token format: {len(access_token)} chars")
                    return None

                user = UserService.query(access_token=access_token, status=StatusEnum.VALID.value)
                if user:
                    if not user[0].access_token or not user[0].access_token.strip():
                        logging.warning(f"User {user[0].email} has empty access_token in database")
                        return None
                    return user[0]
                else:
                    return None
            except Exception as e:
                logging.warning(f"load_user got exception {e}")
                return None
        else:
            return None


def init_default_admin():
    """
    初始化默认管理员账号。

    做什么：
        检查数据库中是否存在可用管理员；若不存在，则创建默认管理员并补建默认租户。
    关键参数：
        无。
    返回：
        无；如果初始化失败或系统中没有激活状态的管理员，会抛出异常。
    """
    # 先确认系统中至少存在一个激活态管理员；如果没有，就创建默认管理员。
    users = UserService.query(is_superuser=True)
    if not users:
        default_admin = {
            "id": uuid.uuid1().hex,
            "password": encode_to_base64("admin"),
            "nickname": "admin",
            "is_superuser": True,
            "email": "admin@ragflow.io",
            "creator": "system",
            "status": "1",
        }
        if not UserService.save(**default_admin):
            raise AdminException("Can't init admin.", 500)
        add_tenant_for_admin(default_admin, UserTenantRole.OWNER)
    elif not any([u.is_active == ActiveEnum.ACTIVE.value for u in users]):
        raise AdminException("No active admin. Please update 'is_active' in db manually.", 500)
    else:
        default_admin_rows = [u for u in users if u.email == "admin@ragflow.io"]
        if default_admin_rows:
            default_admin = default_admin_rows[0].to_dict()
            exist, default_admin_tenant = TenantService.get_by_id(default_admin["id"])
            if not exist:
                add_tenant_for_admin(default_admin, UserTenantRole.OWNER)


def add_tenant_for_admin(user_info: dict, role: str):
    """
    为管理员补建默认租户与租户成员关系。

    关键参数：
        user_info: 管理员用户信息字典，至少需要包含 `id`、`nickname`、`email`。
        role: 管理员在该租户中的角色，例如 `OWNER`。
    返回：
        无；会直接把租户与用户-租户关系写入数据库。
    """

    tenant = {
        "id": user_info["id"],
        "name": user_info["nickname"] + "‘s Kingdom",
        "llm_id": settings.CHAT_MDL,
        "embd_id": settings.EMBEDDING_MDL,
        "asr_id": settings.ASR_MDL,
        "parser_ids": settings.PARSERS,
        "img2txt_id": settings.VISION_MDL,
        "rerank_id": settings.RERANK_MDL,
    }
    usr_tenant = {"tenant_id": user_info["id"], "user_id": user_info["id"], "invited_by": user_info["id"], "role": role}

    # tenant_llm = get_init_tenant_llm(user_info["id"])
    TenantService.insert(**tenant)
    UserTenantService.insert(**usr_tenant)
    # TenantLLMService.insert_many(tenant_llm)
    logging.info(f"Added tenant for email: {user_info['email']}, A default tenant has been set; changing the default models after login is strongly recommended.")


def check_admin_auth(func):
    """
    校验当前登录用户是否具备管理员权限。

    关键参数：
        func: 被装饰的原始函数，通常是管理端路由处理函数。
    返回：
        一个包装后的函数；校验通过时执行原函数，否则抛出鉴权异常。
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        """
        在执行路由前检查用户存在性、管理员身份与激活状态。

        关键参数：
            *args: 透传给原函数的位置参数。
            **kwargs: 透传给原函数的关键字参数。
        返回：
            原函数的执行结果。
        """
        user = UserService.filter_by_id(current_user.id)
        if not user:
            raise UserNotFoundError(current_user.email)
        if not user.is_superuser:
            raise AdminException("Not admin", 403)
        if user.is_active == ActiveEnum.INACTIVE.value:
            raise AdminException(f"User {current_user.email} inactive", 403)

        return func(*args, **kwargs)

    return wrapper


def login_admin(email: str, password: str):
    """
    管理员登录并生成新的访问令牌。

    关键参数：
        email: 管理员邮箱。
        password: 前端传入的加密密码字符串，格式为 RSA 加密后再做 base64 编码。
    返回：
        一个标准响应对象，包含用户信息、认证令牌和欢迎消息。
    """
    users = UserService.query(email=email)
    if not users:
        raise UserNotFoundError(email)
    decrypted = decrypt(password)
    user = UserService.query_user(email, decrypted)
    if not user:
        raise AdminException("Email and password do not match!")
    if not user.is_superuser:
        raise AdminException("Not admin", 403)
    if user.is_active == ActiveEnum.INACTIVE.value:
        raise AdminException(f"User {email} inactive", 403)

    resp = user.to_json()
    user.access_token = get_uuid()
    login_user(user)
    user.update_time = (current_timestamp(),)
    user.update_date = (datetime_format(datetime.now()),)
    user.last_login_time = get_format_time()
    user.save()
    msg = "Welcome back!"
    return sync_construct_response(data=resp, auth=user.get_id(), message=msg)


def check_admin(username: str, password: str):
    """
    校验基础认证中的管理员用户名和密码。

    做什么：
        在未初始化管理员时补建默认管理员，然后用用户名密码校验是否可以通过管理端基础认证。
    关键参数：
        username: 管理员用户名，这里实际使用邮箱。
        password: 已解密后的密码明文。
    返回：
        认证成功返回 `True`，否则返回 `False`。
    """
    users = UserService.query(email=username)
    if not users:
        logging.info(f"Username: {username} is not registered!")
        user_info = {
            "id": uuid.uuid1().hex,
            "password": encode_to_base64("admin"),
            "nickname": "admin",
            "is_superuser": True,
            "email": "admin@ragflow.io",
            "creator": "system",
            "status": "1",
        }
        if not UserService.save(**user_info):
            raise AdminException("Can't init admin.", 500)

    user = UserService.query_user(username, password)
    if user:
        return True
    else:
        return False


def login_verify(f):
    """
    为接口添加基础认证校验。

    关键参数：
        f: 被装饰的路由函数。
    返回：
        一个包装函数；认证通过时执行原函数，否则直接返回错误响应。
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        """
        从 `Authorization` 中读取用户名密码，并校验管理员身份。

        关键参数：
            *args: 透传给原路由函数的位置参数。
            **kwargs: 透传给原路由函数的关键字参数。
        返回：
            认证失败时返回 HTTP 响应；认证成功时返回原路由函数的结果。
        """
        auth = request.authorization
        if not auth or "username" not in auth.parameters or "password" not in auth.parameters:
            return jsonify({"code": 401, "message": "Authentication required", "data": None}), 200

        username = auth.parameters["username"]
        password = auth.parameters["password"]
        try:
            if not check_admin(username, password):
                return jsonify({"code": 500, "message": "Access denied", "data": None}), 200
        except Exception:
            logging.exception("An error occurred during admin login verification.")
            return jsonify({"code": 500, "message": "An internal server error occurred."}), 200

        return f(*args, **kwargs)

    return decorated
