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
RAGFlow API 应用工厂与路由注册中心（后端「路由器总控台」）
================================================================================

【这个文件是干什么的？】
  `api/ragflow_server.py` 通过 `from api.apps import app` 拿到这里创建的 Quart 应用。
  本文件负责四件大事：
    1. 创建全局 HTTP 应用对象 `app`（并配置 CORS、超时、Session、错误处理）
    2. 实现登录：从 JWT / API Token / Session 解析当前用户
    3. 提供 `@login_required` 装饰器，保护需要登录的接口
    4. 自动扫描并注册各业务 Blueprint（页面 App / REST / SDK）

【在项目中的角色】
  - 位于 API 应用装配层，负责创建全局 Quart 应用并挂载各业务 Blueprint。

【几个初学者需要知道的概念】
  - Quart：类似 Flask，但是异步友好（async/await）。`app = Quart(__name__)` 就是
    「整个后端网站」的容器；请求进来后由已注册的路由函数处理。
  - Blueprint（蓝图）：把一组相关路由打包成「子模块」。例如 llm_app.py 里的
    `manager = Blueprint(...)`，最后用 `app.register_blueprint(...)` 挂到总应用上。
    好处：知识库、聊天、Agent 各自一套文件，不会全挤在一个超大脚本里。
  - `@login_required`：装饰在路由函数上。请求进来先检查有没有合法用户；
    没有就抛 Unauthorized（最终变成 401 JSON）。注意顺序：
        @manager.route(...)
        @login_required          # 必须写在 route 下面（更靠近函数）
        async def xxx(): ...

  RAGFlow 不用手写几十次 `app.register_blueprint`。启动时：
    1. `search_pages_path` 扫描目录，找到 `*_app.py`、`sdk/*.py`、`restful_apis/*.py`
    2. `register_page` 用 importlib 动态加载该文件，并注入：
         page.app = app
         page.manager = Blueprint(...)
       所以各业务文件可以直接写 `@manager.route(...)`——manager 是运行时注入的。
    3. 按文件所在路径决定 URL 前缀，再 `register_blueprint`。

  API_VERSION 常量 = "v1"（见 api/constants.py）

  ┌─────────────────────────────┬──────────────────────────────┬────────────────────────────┐
  │ 文件位置                     │ url_prefix                   │ 举例（完整路径）            │
  ├─────────────────────────────┼──────────────────────────────┼────────────────────────────┤
  │ api/apps/*_app.py           │ /v1/<模块名>                  │ GET /v1/llm/factories       │
  │ （如 llm_app.py → llm）      │                              │ （前端控制台常用）           │
  ├─────────────────────────────┼──────────────────────────────┼────────────────────────────┤
  │ api/apps/restful_apis/*.py  │ /api/v1                      │ GET /api/v1/datasets        │
  │                              │                              │ （新版 RESTful / HTTP API） │
  ├─────────────────────────────┼──────────────────────────────┼────────────────────────────┤
  │ api/apps/sdk/*.py           │ /api/v1                      │ POST /api/v1/retrieval      │
  │                              │                              │ （SDK / 开放接口兼容层）     │
  ├─────────────────────────────┼──────────────────────────────┼────────────────────────────┤
  │ backward_compat             │ /api/v1 另：/v1（部分旧路径） │ 旧路径转发到新实现          │
  └─────────────────────────────┴──────────────────────────────┴────────────────────────────┘

  记忆口诀：
    - 带 `/api/v1` 的多半是 REST/SDK（外部集成、OpenAPI）
    - 只有 `/v1/...` 的多半是 Web 控制台老接口（*_app.py）
  同一能力可能两套路径并存；新接口优先看 restful_apis。

  先扫一遍：app 创建 → login_required → register_page → 文件末尾的 pages_dir 扫描。
  再对照任意一个 restful_apis/xxx_api.py，看 `@manager.route` 如何和前缀拼成完整 URL。

【谁调用它？】
  - `api/ragflow_server.py` 通过 `from api.apps import app` 导入这里创建的全局应用对象。
  - 启动时，`api/apps/`、`api/apps/restful_apis/`、`api/apps/sdk/` 下的业务模块会被这里动态加载并注册路由。
================================================================================
"""
import logging
import os
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from quart import Blueprint, Quart, request, g, current_app, session, jsonify
from itsdangerous.url_safe import URLSafeTimedSerializer as Serializer
from quart_cors import cors
from common.constants import StatusEnum, RetCode
from api.db.db_models import close_connection, APIToken
from api.db.services import UserService
from api.utils.json_encode import CustomJSONEncoder
from api.utils import commands

from quart_auth import Unauthorized as QuartAuthUnauthorized
from werkzeug.exceptions import Unauthorized as WerkzeugUnauthorized
from quart_schema import QuartSchema
from common import settings
from api.utils.api_utils import server_error_response, get_json_result
from api.constants import API_VERSION
from common.exceptions import ModelException
from common.misc_utils import get_uuid

# 尽早加载配置（数据库/Redis/密钥等），后面 Session、SECRET_KEY 都依赖它
settings.init_settings()

__all__ = ["app"]

# 未登录时返回给客户端的默认文案（部分前端会按这个字符串识别 401）
UNAUTHORIZED_MESSAGE = "<Unauthorized '401: Unauthorized'>"


def _unauthorized_message(error):
    """从异常对象里尽量取出可读的 401 说明；失败则用默认文案。"""
    if error is None:
        return UNAUTHORIZED_MESSAGE

    description = getattr(error, "description", None)
    if description:
        return description

    # 尝试转成可读字符串返回给调用方
    try:
        return repr(error)
    except Exception:
        return UNAUTHORIZED_MESSAGE


# 创建 Quart 应用并做基础配置
# ---------------------------------------------------------------------------
app = Quart(__name__)
# 允许任意来源跨域访问（开发/前后端分离常见；生产可按需收紧）
app = cors(app, allow_origin="*")

# 启用 OpenAPI 支持
# 启用 OpenAPI / 结构化请求校验支持（quart-schema）
QuartSchema(app)

# False：/foo 与 /foo/ 都算合法，不必强制尾斜杠
app.url_map.strict_slashes = False
app.json_encoder = CustomJSONEncoder
# 未捕获异常统一走 server_error_response，返回标准 JSON 错误结构
app.errorhandler(Exception)(server_error_response)

# 为较慢的 LLM 响应配置 Quart 超时（例如 CPU 上运行的本地 Ollama）
# Quart 默认 60 秒超时，对很多 LLM 后端来说太短
# LLM 流式回答可能很慢：默认 60s 不够，可通过环境变量调大（单位：秒）
app.config["RESPONSE_TIMEOUT"] = int(os.environ.get("QUART_RESPONSE_TIMEOUT", 600))
app.config["BODY_TIMEOUT"] = int(os.environ.get("QUART_BODY_TIMEOUT", 600))

## 便于开发与调试
# app.config["LOGIN_DISABLED"] = True
# app.config["LOGIN_DISABLED"] = True  # 调试时可打开，跳过登录（勿用于生产）
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "redis"
app.config["SESSION_REDIS"] = settings.decrypt_database_config(name="redis")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 1024 * 1024 * 1024))
app.config["SECRET_KEY"] = settings.get_secret_key()
app.secret_key = settings.get_secret_key()
# 注册 flask/quart CLI 子命令（如管理脚本）
commands.register_commands(app)

from functools import wraps
from typing import ParamSpec, TypeVar
from collections.abc import Awaitable, Callable, Iterable
from werkzeug.local import LocalProxy

T = TypeVar("T")
P = ParamSpec("P")

AUTH_JWT = "JWT"
AUTH_API = "API"
AUTH_BETA = "BETA"
DEFAULT_AUTH_TYPES = (AUTH_JWT, AUTH_API)


def _normalize_auth_types(auth_types=None):
    """规范化认证types。"""
    if auth_types is None:
        return set(DEFAULT_AUTH_TYPES)
    if isinstance(auth_types, str):
        return {auth_types.upper()}
    if isinstance(auth_types, Iterable):
        return {str(auth_type).upper() for auth_type in auth_types}
    return {str(auth_types).upper()}


# 身份认证：如何从请求里「认出当前用户」
# ---------------------------------------------------------------------------
def _load_user_from_session():
    """从服务端 Session（cookie）解析当前用户——OAuth 回调后的兜底路径。

OAuth/OIDC 登录成功后会调用 ``login_user(user)``，把 ``_user_id`` 写入 session。
前端拦截器有时会清掉 Authorization 头，导致后续请求「没有 Bearer」；
这时仍要根据 cookie 里的 session 识别用户。

额外校验 access_token：若库里已是 ``INVALID_...``（登出）或长度异常，
则拒绝，避免「cookie 还在但账号已失效」的假登录。"""
    user_id = session.get("_user_id")
    if not user_id:
        return None
    # Try JWT decoding —— Web 登录后前端常带这种签名串
    try:
        users = UserService.query(id=user_id, status=StatusEnum.VALID.value)
    except Exception:
        logging.exception("load_user from session failed")
        return None
    if not users:
        return None
    user = users[0]
    access_token = str(user.access_token or "").strip()
    if not access_token or len(access_token) < 32 or access_token.startswith("INVALID_"):
        return None
    logging.debug("Authenticated request via session fallback for user_id=%s", user_id)
    g.auth_type = AUTH_JWT
    g.user = user
    return user


def _load_user(auth_types=None):
    """按优先级解析当前请求的用户，结果写入 ``g.user``。

顺序：
  1. Authorization: Bearer <JWT> → 解出 access_token，查 User 表
  2. 若不是合法 JWT → 把整段 token 当 API Token（APIToken 表）查租户用户
  3. 以上都失败 → ``_load_user_from_session()`` Session 兜底

``g.auth_via_api_token``：True 表示本次是 API Token 登录（部分接口行为可能不同）。"""
    explicit_auth_types = auth_types is not None
    auth_types = _normalize_auth_types(auth_types)
    if getattr(g, "user", None) and (not explicit_auth_types or getattr(g, "auth_type", None) in auth_types):
        return g.user

    # 如果没有 Authorization 头，且允许 JWT 鉴权，则尝试从 Session Cookie 恢复用户
    authorization = request.headers.get("Authorization")
    if not authorization:
        return _load_user_from_session() if AUTH_JWT in auth_types else None

    # 根据 Authorization 是否以 "bearer" 开头来提取 auth_token（大小写不敏感）
    if authorization[:7].lower() == "bearer ":
        parts = authorization.split(maxsplit=1)
        if len(parts) < 2:
            logging.warning("Authorization header has invalid bearer format")
            return None
        auth_token = parts[1]
    else:
        auth_token = authorization

    g.user = None
    g.auth_type = None
    g.auth_error_message = None

    # 尝试 Beta Token
    if AUTH_BETA in auth_types:
        try:
            objs = APIToken.query(beta=auth_token)
            if objs:
                user = UserService.query(id=objs[0].tenant_id, status=StatusEnum.VALID.value)
                if user:
                    g.auth_type = AUTH_BETA
                    g.user = user[0]
                    return user[0]
            g.auth_error_message = "Authentication error: API key is invalid! "
        except Exception as e_beta:
            logging.warning(f"load_user from beta token got exception {e_beta}")
            g.auth_error_message = "Authentication error: API key is invalid!"

    # 尝试解析 JWT
    if AUTH_JWT in auth_types:
        try:
            jwt = Serializer(secret_key=settings.get_secret_key())
            access_token = str(jwt.loads(auth_token))

            if not access_token or not access_token.strip():
                logging.warning("Authentication attempt with empty access token")
                return None

            if len(access_token.strip()) < 32:
                logging.warning(f"Authentication attempt with invalid token format: {len(access_token)} chars")
                return None

            user = UserService.query(access_token=access_token, status=StatusEnum.VALID.value)
            if user:
                if not user[0].access_token or not user[0].access_token.strip():
                    logging.warning(f"User {user[0].email} has empty access_token in database")
                    return None
                g.auth_type = AUTH_JWT
                g.user = user[0]
                return user[0]
            return None
        except Exception as e_jwt:
            logging.warning(f"load_user from jwt got exception {e_jwt}")

    # JWT 解析失败后，退回到 api_token 方式
    if AUTH_API in auth_types:
        try:
            objs = APIToken.query(token=auth_token)
            if objs:
                user = UserService.query(id=objs[0].tenant_id, status=StatusEnum.VALID.value)
                if user:
                    if not user[0].access_token or not user[0].access_token.strip():
                        logging.warning(f"User {user[0].email} has empty access_token in database")
                        return None
                    g.auth_type = AUTH_API
                    g.user = user[0]
                    return user[0]
                logging.warning(f"load_user: No user found for tenant_id={objs[0].tenant_id} from APIToken")
            else:
                logging.warning(f"load_user: No APIToken found for token={auth_token[:10]}...")
        except Exception as e_api_token:
            logging.warning(f"load_user from api token got exception {e_api_token}")

    return None


# LocalProxy：每次访问 `current_user` 时都重新调用 `_load_user()`，而不是启动时固定一个人
current_user = LocalProxy(_load_user)


def login_required(func: Callable[P, Awaitable[T]] = None, auth_types=None) -> Callable[P, Awaitable[T]]:
    """限制「只有已登录用户才能访问」的装饰器。

用法（顺序不能反——``@manager.route`` 必须在最外层）：

.. code-block:: python

    @manager.route('/something')
    @login_required
    async def something():
        ...

未认证时抛出 ``QuartAuthUnauthorized``，由下方 401 errorhandler 转成 JSON。
设置环境变量 ``RAGFLOW_API_TIMING`` 可打印鉴权耗时（排查慢接口用）。"""

    def decorator(func: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        """构造装饰器函数。"""
        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            """执行包装后的函数调用。"""
            timing_enabled = os.getenv("RAGFLOW_API_TIMING")
            t_start = time.perf_counter() if timing_enabled else None
            user = _load_user(auth_types)
            if timing_enabled:
                logging.info(
                    "api_timing login_required auth_ms=%.2f path=%s",
                    (time.perf_counter() - t_start) * 1000,
                    request.path,
                )
            if not user:  # or not session.get("_user_id"):
                if _normalize_auth_types(auth_types) == {AUTH_BETA}:
                    return get_json_result(
                        code=RetCode.DATA_ERROR,
                        message=getattr(g, "auth_error_message", None) or "Authorization is not valid!",
                    )
                raise QuartAuthUnauthorized()
            return await current_app.ensure_async(func)(*args, **kwargs)

        return wrapper

    if func is None:
        return decorator
    return decorator(func)


def login_user(user, remember=False, duration=None, force=False, fresh=True):
    """把用户写入 Session，完成「登录」。（OAuth 回调、账号密码登录成功时调用）

:param user: 用户对象，至少要有 ``id``、``is_active``
:param force: 若用户未激活（inactive），仍强制登录
:param fresh: Session 是否标记为「新鲜登录」（安全敏感操作可检查）
:return: 成功时返回 True；因 inactive 被拒绝时返回 False"""
    if not force and not user.is_active:
        return False

    session["_user_id"] = user.id
    session["_fresh"] = fresh
    session["_id"] = get_uuid()
    return True


def logout_user():
    """清除 Session 中的登录信息（并可触发清理 remember cookie）。"""
    if "_user_id" in session:
        session.pop("_user_id")

    if "_fresh" in session:
        session.pop("_fresh")

    if "_id" in session:
        session.pop("_id")

    COOKIE_NAME = "remember_token"
    cookie_name = current_app.config.get("REMEMBER_COOKIE_NAME", COOKIE_NAME)
    if cookie_name in request.cookies:
        session["_remember"] = "clear"
        if "_remember_seconds" in session:
            session.pop("_remember_seconds")

    return True


def search_pages_path(page_path):
    """在指定目录里找出需要自动注册为 Blueprint 的 Python 文件。

收集三类：
  - ``*_app.py``          → Web 控制台接口（前缀 /v1/<name>）
  - ``sdk/*.py``          → SDK 兼容接口（前缀 /api/v1）
  - ``restful_apis/*.py`` → 新版 REST（前缀 /api/v1）"""
    app_path_list = [path for path in page_path.glob("*_app.py") if not path.name.startswith(".")]
    api_path_list = [path for path in page_path.glob("*sdk/*.py") if not path.name.startswith(".")]
    app_path_list.extend(api_path_list)
    restful_api_path_list = [path for path in page_path.glob("*restful_apis/*.py") if not path.name.startswith(".")]
    app_path_list.extend(restful_api_path_list)
    return app_path_list


def register_page(page_path):
    """动态加载单个 API 模块，并按其类型注册到 ``app`` 上。

关键步骤（按代码顺序）：
  1. 由文件名推断 page_name（llm_app.py → llm）
  2. ``spec_from_file_location`` 加载模块；执行前注入 ``page.app`` 与 ``page.manager``
  3. 根据路径是否包含 sdk / restful_apis 决定 url_prefix：
       - 含 sdk 或 restful_apis → ``/api/v1``
       - 否则（*_app.py）       → ``/v1/<page_name>``
  4. ``app.register_blueprint(page.manager, url_prefix=...)``

因此业务文件里写的 ``@manager.route("/datasets")``，
最终可能是 ``/api/v1/datasets`` 或（若是 *_app）``/v1/xxx/datasets``。"""
    path = f"{page_path}"

    page_name = page_path.stem.removesuffix("_app")
    module_name = ".".join(page_path.parts[page_path.parts.index("api") : -1] + (page_name,))

    spec = spec_from_file_location(module_name, page_path)
    page = module_from_spec(spec)
    # 注入：业务文件可直接使用 `app` 与 `manager`，无需自行创建
    page.app = app
    page.manager = Blueprint(page_name, module_name)
    sys.modules[module_name] = page
    spec.loader.exec_module(page)
    page_name = getattr(page, "page_name", page_name)
    restful_api_path = "\\restful_apis\\" if sys.platform.startswith("win") else "/restful_apis/"
    url_prefix = f"/api/{API_VERSION}" if restful_api_path in path else f"/{API_VERSION}/{page_name}"

    app.register_blueprint(page.manager, url_prefix=url_prefix)
    return url_prefix


# 要扫描的目录（存在重复扫描时，同一文件可能被 glob 多次——以实际 glob 结果为准）
pages_dir = [
    Path(__file__).parent,
    Path(__file__).parent.parent / "api" / "apps",
    Path(__file__).parent.parent / "api" / "apps" / "restful_apis",
    Path(__file__).parent.parent / "api" / "apps" / "sdk",
]

# 启动时注册所有页面路由；client_urls_prefix 是已注册前缀列表（调试用）
client_urls_prefix = [register_page(path) for directory in pages_dir for path in search_pages_path(directory)]

# 注册已弃用 API 的兼容路由
# 旧版路径兼容（见 backward_compat.py）：保证升级后老客户端还能打通
from api.apps.backward_compat import register_backward_compat_routes

register_backward_compat_routes(app)


# 全局错误处理与请求收尾
# ---------------------------------------------------------------------------
@app.errorhandler(404)
async def not_found(error):
    """找不到路由时返回统一 JSON，而不是 HTML 404 页。"""
    logging.error(f"The requested URL {request.path} was not found")
    message = f"Not Found: {request.path}"
    response = {
        "code": RetCode.NOT_FOUND,
        "message": message,
        "data": None,
        "error": "Not Found",
    }
    return jsonify(response), RetCode.NOT_FOUND


@app.errorhandler(401)
async def unauthorized(error):
    """处理unauthorized。"""
    logging.warning("Unauthorized request")
    return get_json_result(code=RetCode.UNAUTHORIZED, message=_unauthorized_message(error)), RetCode.UNAUTHORIZED


@app.errorhandler(QuartAuthUnauthorized)
async def unauthorized_quart_auth(error):
    """处理unauthorizedquart认证。"""
    logging.warning("Unauthorized request (quart_auth)")
    return get_json_result(code=RetCode.UNAUTHORIZED, message=repr(error)), RetCode.UNAUTHORIZED


@app.errorhandler(WerkzeugUnauthorized)
async def unauthorized_werkzeug(error):
    """处理unauthorizedwerkzeug。"""
    logging.warning("Unauthorized request (werkzeug)")
    return get_json_result(code=error.code, message=error.description), RetCode.UNAUTHORIZED


@app.errorhandler(ModelException)
async def handle_model_exception(error):
    """处理handle模型exception。"""
    logging.warning("Forbidden request")
    return get_json_result(code=RetCode.BAD_REQUEST, message=repr(error)), 200


@app.teardown_request
def _db_close(exception):
    """处理数据库close。"""
    if exception:
        logging.exception(f"Request failed: {exception}")
    close_connection()
