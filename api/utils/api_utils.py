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
API 通用工具箱：统一响应、鉴权装饰器、参数校验、配置合并
================================================================================

【这个文件是干什么的？】
  几乎所有 REST 路由都会依赖这里的「通用胶水」：
    - 统一 JSON 响应：get_json_result / get_result / build_error_result 等；
    - 装饰器：validate_request、token_required、apikey_required、active_required；
    - 请求体解析：_coerce_request_data / get_request_json；
    - 业务助手：get_parser_config、verify_embedding_availability、deep_merge、
      get_mcp_tools、压力测试 is_strong_enough 等。

【在项目中的角色】
  - `api/apps/` 与 `api/apps/restful_apis/` 里大量 ``from api.utils.api_utils import ...``。
  - 把「怎么返回给前端」「怎么验 token」从具体业务函数里抽出来，避免复制粘贴。

【几个初学者需要知道的概念】
  - 装饰器 (decorator)：``@token_required`` 包一层，在真正进视图前做鉴权。
  - RetCode：业务错误码枚举（成功、参数错误、无权等），与 HTTP status 可能不同。
  - API Token vs 登录 JWT：token_required 先查 API Key，失败再尝试登录 token。
  - Async Quart：很多视图是 async，装饰器里要用 await 调协程。

【谁调用它？】
  - 几乎所有 HTTP 接口实现。
================================================================================
"""
import asyncio
import functools
import inspect
import json
import logging
import sys
import time
from copy import deepcopy
from functools import wraps
from typing import Any

import requests
from quart import (
    jsonify,
    request,
    has_app_context,
)
from werkzeug.exceptions import BadRequest as WerkzeugBadRequest

try:
    from quart.exceptions import BadRequest as QuartBadRequest
except ImportError:  # pragma: no cover - optional dependency
    QuartBadRequest = None

from peewee import OperationalError

from common.constants import ActiveEnum, LLMType
from api.utils.json_encode import CustomJSONEncoder
from common.mcp_tool_call_conn import MCPToolCallSession, close_multiple_mcp_toolcall_sessions
from api.db.services.tenant_llm_service import LLMFactoriesService
from common.connection_utils import timeout
from common.constants import RetCode
from common import settings
from common.misc_utils import thread_pool_exec

# 让 requests 库序列化 JSON 时也走项目的 CustomJSONEncoder（支持 datetime 等）
requests.models.complexjson.dumps = functools.partial(json.dumps, cls=CustomJSONEncoder)


def _safe_jsonify(payload: dict):
    """有 Quart 应用上下文时返回 Response，否则直接返回 dict（方便单测）。"""
    if has_app_context():
        return jsonify(payload)
    return payload


async def _coerce_request_data() -> dict:
    """取出请求体：优先 JSON；否则 form；结果缓存到 request._cached_payload。"""
    if hasattr(request, "_cached_payload"):
        return request._cached_payload
    payload: Any = None

    body_bytes = await request.get_data()
    has_body = bool(body_bytes)
    content_type = (request.content_type or "").lower()
    is_json = content_type.startswith("application/json")

    if not has_body:
        payload = {}
    elif is_json:
        payload = await request.get_json(force=False, silent=False)
        if isinstance(payload, dict):
            payload = payload or {}
        elif isinstance(payload, str):
            raise AttributeError("'str' object has no attribute 'get'")
        else:
            raise TypeError("JSON payload must be an object.")
    else:
        form = await request.form
        payload = form.to_dict() if form else None
        if payload is None:
            raise TypeError("Request body is not a valid form payload.")

    request._cached_payload = payload
    return payload


async def get_request_json():

    """获取请求JSON。"""
    return await _coerce_request_data()


def serialize_for_json(obj):
    """
    递归序列化对象，使其可被 JSON 编码。

    可处理 ModelMetaclass 等默认不可序列化的对象。
    """
    if hasattr(obj, "__dict__"):
        # 对带 __dict__ 的对象，尝试递归序列化其公开属性
        try:
            return {key: serialize_for_json(value) for key, value in obj.__dict__.items() if not key.startswith("_")}
        except (AttributeError, TypeError):
            return str(obj)
    elif hasattr(obj, "__name__"):
        # 类或元类返回其名称
        return f"<{obj.__module__}.{obj.__name__}>" if hasattr(obj, "__module__") else f"<{obj.__name__}>"
    elif isinstance(obj, (list, tuple)):
        return [serialize_for_json(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: serialize_for_json(value) for key, value in obj.items()}
    elif isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    else:
        # 兜底：转成字符串表示
        return str(obj)


def get_data_error_result(code=RetCode.DATA_ERROR, message="Sorry! Data missing!"):
    """获取dataerrorresult。"""
    if sys.exc_info()[0] is not None:
        logging.exception(message)
    else:
        logging.error(message)
    result_dict = {"code": code, "message": message}
    response = {}
    for key, value in result_dict.items():
        if value is None and key != "code":
            continue
        else:
            response[key] = value
    return _safe_jsonify(response)


def server_error_response(e):
    # Quart 在原始 except 之外调用该处理器，因此需要手动传入 exc_info。
    """未捕获异常的统一处理：401 特判、ES index 缺失友好提示、其余返回 EXCEPTION_ERROR。"""
    logging.error("Unhandled exception during request", exc_info=(type(e), e, e.__traceback__))
    try:
        msg = repr(e).lower()
        if getattr(e, "code", None) == 401 or ("unauthorized" in msg) or ("401" in msg):
            resp = get_json_result(code=RetCode.UNAUTHORIZED, message="Unauthorized")
            resp.status_code = RetCode.UNAUTHORIZED
            return resp
    except Exception as ex:
        logging.warning(f"error checking authorization: {ex}")

    if repr(e).find("index_not_found_exception") >= 0:
        return get_json_result(code=RetCode.EXCEPTION_ERROR, message="No chunk found, please upload file and parse it.")

    if "not_found" in str(e):
        return get_error_data_result(message="No chunk found! Check the chunk status please!")

    return get_json_result(code=RetCode.EXCEPTION_ERROR, message=repr(e))


def validate_request(*args, **kwargs):
    """装饰器：校验请求体是否包含必需参数，以及某些参数是否等于指定值/取值集合。

用法示例::

    @validate_request("name", status=("1", "0"))
    async def create(...):
        ..."""
    def process_args(input_arguments):
        """处理processargs。"""
        no_arguments = []
        error_arguments = []
        for arg in args:
            if arg not in input_arguments:
                no_arguments.append(arg)
        for k, v in kwargs.items():
            config_value = input_arguments.get(k, None)
            if config_value is None:
                no_arguments.append(k)
            elif isinstance(v, (tuple, list)):
                if config_value not in v:
                    error_arguments.append((k, set(v)))
            elif config_value != v:
                error_arguments.append((k, v))
        if no_arguments or error_arguments:
            error_string = ""
            if no_arguments:
                error_string += "required argument are missing: {}; ".format(",".join(no_arguments))
            if error_arguments:
                error_string += "required argument values: {}".format(",".join(["{}={}".format(a[0], a[1]) for a in error_arguments]))
            return error_string
        return None

    def wrapper(func):
        """执行包装后的函数调用。"""
        @wraps(func)
        async def decorated_function(*_args, **_kwargs):
            """处理decoratedfunction。"""
            exception_types = (AttributeError, TypeError, WerkzeugBadRequest)
            if QuartBadRequest is not None:
                exception_types = exception_types + (QuartBadRequest,)
            if args or kwargs:
                try:
                    input_arguments = await _coerce_request_data()
                except exception_types:
                    input_arguments = {}
            else:
                input_arguments = await _coerce_request_data()
            errs = process_args(input_arguments)
            if errs:
                return get_json_result(code=RetCode.ARGUMENT_ERROR, message=errs)
            if inspect.iscoroutinefunction(func):
                return await func(*_args, **_kwargs)
            return func(*_args, **_kwargs)

        return decorated_function

    return wrapper


def not_allowed_parameters(*params):
    """装饰器：若请求体里出现列出的参数名，立即返回 ARGUMENT_ERROR。"""
    def decorator(func):
        """构造装饰器函数。"""
        async def wrapper(*args, **kwargs):
            """执行包装后的函数调用。"""
            input_arguments = await _coerce_request_data()
            for param in params:
                if param in input_arguments:
                    return get_json_result(code=RetCode.ARGUMENT_ERROR, message=f"Parameter {param} isn't allowed")
            if inspect.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper

    return decorator


def active_required(func):
    """装饰器：要求当前登录用户 is_active，否则 403。"""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        """执行包装后的函数调用。"""
        from api.db.services import UserService
        from api.apps import current_user

        user_id = current_user.id
        usr = UserService.filter_by_id(user_id)
        # 检查 is_active
        if not usr or not usr.is_active == ActiveEnum.ACTIVE.value:
            return get_json_result(code=RetCode.FORBIDDEN, message="User isn't active, please activate first.")
        if inspect.iscoroutinefunction(func):
            return await func(*args, **kwargs)
        return func(*args, **kwargs)

    return wrapper


def add_tenant_id_to_kwargs(func):
    """装饰器：把 current_user.id 注入为 kwargs['tenant_id']。"""
    @wraps(func)
    async def wrapper(**kwargs):
        """执行包装后的函数调用。"""
        from api.apps import current_user

        kwargs["tenant_id"] = current_user.id
        if inspect.iscoroutinefunction(func):
            return await func(**kwargs)
        return func(**kwargs)

    return wrapper


def get_json_result(code: RetCode = RetCode.SUCCESS, message="success", data=None):
    """最常用的成功/失败 JSON：code + message + data。"""
    response = {"code": code, "message": message, "data": data}
    return _safe_jsonify(response)


def build_error_result(code=RetCode.FORBIDDEN, message="success"):
    """构造仅含 code/message 的错误响应，并尽量设置 HTTP status_code。"""
    response = {"code": code, "message": message}
    response = _safe_jsonify(response)
    if hasattr(response, "status_code"):
        response.status_code = code
    return response


def construct_json_result(code: RetCode = RetCode.SUCCESS, message="success", data=None):
    """与 get_json_result 类似；data 为 None 时响应里省略 data 字段。"""
    if data is None:
        return _safe_jsonify({"code": code, "message": message})
    return _safe_jsonify({"code": code, "message": message, "data": data})


def get_result(code=RetCode.SUCCESS, message="", data=None, total=None):
    """
    标准 API 响应格式::

        {
            "code": 0,
            "data": [...],        # 列表或对象，兼容旧前端
            "total": 47,          # 分页场景下可选
            "message": "..."      # 错误或状态说明
        }
    """
    response = {"code": code}

    if code == RetCode.SUCCESS:
        if data is not None:
            response["data"] = data
        if total is not None:
            response["total_datasets"] = total
    else:
        response["message"] = message or "Error"

    return _safe_jsonify(response)


def get_error_data_result(
    message="Sorry! Data missing!",
    code=RetCode.DATA_ERROR,
):
    """获取errordataresult。"""
    result_dict = {"code": code, "message": message}
    response = {}
    for key, value in result_dict.items():
        if value is None and key != "code":
            continue
        else:
            response[key] = value
    return _safe_jsonify(response)


def get_error_argument_result(message="Invalid arguments"):
    """参数错误的快捷响应。"""
    return get_result(code=RetCode.ARGUMENT_ERROR, message=message)


def get_error_permission_result(message="Permission error"):

    """获取error权限result。"""
    return get_result(code=RetCode.PERMISSION_ERROR, message=message)


def get_error_operating_result(message="Operating error"):

    """获取erroroperatingresult。"""
    return get_result(code=RetCode.OPERATING_ERROR, message=message)


def generate_confirmation_token():
    """生成confirmation令牌。"""
    import secrets

    return "ragflow-" + secrets.token_urlsafe(32)


def get_parser_config(chunk_method, parser_config):
    """按分块方法 (chunk_method) 合并默认 parser 配置与用户传入配置。

未传 chunk_method 时默认 "naive"；结果会处理 parent_child → children_delimiter。"""
    if not chunk_method:
        chunk_method = "naive"

    # 为各类分块方法定义默认配置
    base_defaults = {
        "table_context_size": 0,
        "image_context_size": 0,
    }
    key_mapping = {
        "naive": {
            "layout_recognize": "DeepDOC",
            "chunk_token_num": 512,
            "delimiter": "\n",
            "auto_keywords": 0,
            "auto_questions": 0,
            "html4excel": False,
            "topn_tags": 3,
            "raptor": {
                "use_raptor": True,
                "prompt": "Please summarize the following paragraphs. Be careful with the numbers, do not make things up. Paragraphs as following:\n      {cluster_content}\nThe above is the content you need to summarize.",
                "max_token": 256,
                "threshold": 0.1,
                "max_cluster": 64,
                "random_seed": 0,
            },
            "graphrag": {
                "use_graphrag": True,
                "entity_types": [
                    "organization",
                    "person",
                    "geo",
                    "event",
                    "category",
                ],
                "method": "light",
                "batch_chunk_token_size": 4096,
                "retry_attempts": 2,
                "retry_backoff_seconds": 2.0,
                "retry_backoff_max_seconds": 60.0,
                "build_subgraph_timeout_per_chunk_seconds": 300,
                "build_subgraph_min_timeout_seconds": 600,
                "merge_timeout_seconds": 180,
                "resolution_timeout_seconds": 1800,
                "community_timeout_seconds": 1800,
                "lock_acquire_timeout_seconds": 600,
            },
            "parent_child": {
                "use_parent_child": False,
                "children_delimiter": "\n",
            },
        },
        "qa": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "tag": None,
        "resume": None,
        "manual": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "table": None,
        "paper": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "book": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "laws": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "presentation": {"raptor": {"use_raptor": False}, "graphrag": {"use_graphrag": False}},
        "one": None,
        "knowledge_graph": {
            "chunk_token_num": 8192,
            "delimiter": r"\n",
            "entity_types": ["organization", "person", "location", "event", "time"],
            "raptor": {"use_raptor": False},
            "graphrag": {"use_graphrag": False},
        },
        "email": None,
        "picture": None,
    }

    default_config = key_mapping[chunk_method]

    # 未传 parser_config 时，返回 base_defaults 与默认值合并后的结果
    if not parser_config:
        if default_config is None:
            merged_config = deep_merge(base_defaults, {})
        else:
            merged_config = deep_merge(base_defaults, default_config)
    elif default_config is None:
        # 当前分块方法没有专属默认值时，只与 base_defaults 合并
        merged_config = deep_merge(base_defaults, parser_config)
    else:
        # 确保 raptor / graphrag 等嵌套字段在缺省时也有默认值
        merged_config = deep_merge(base_defaults, default_config)
        merged_config = deep_merge(merged_config, parser_config)

    # 为执行层拍平 parent_child 配置，直接产出 children_delimiter
    pc = merged_config.get("parent_child", {})
    if pc.get("use_parent_child"):
        merged_config["children_delimiter"] = pc.get("children_delimiter", "\n")
    elif pc:
        merged_config["children_delimiter"] = ""

    return merged_config


def get_data_openai(id=None, created=None, model=None, prompt_tokens=0, completion_tokens=0, content=None, finish_reason=None, object="chat.completion", param=None, stream=False):
    """组装 OpenAI 兼容的 chat.completion / chunk 响应结构。"""
    total_tokens = prompt_tokens + completion_tokens

    if stream:
        usage = None
        if finish_reason is not None:
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            }
        return {
            "id": f"{id}",
            "object": "chat.completion.chunk",
            "created": created if created is not None else int(time.time()),
            "model": model,
            "system_fingerprint": "",
            "usage": usage,
            "choices": [
                {
                    "delta": {
                        "content": content,
                        "role": "assistant",
                        "function_call": None,
                        "tool_calls": None,
                    },
                    "finish_reason": finish_reason,
                    "index": 0,
                    "logprobs": None,
                }
            ],
        }

    return {
        "id": f"{id}",
        "object": object,
        "created": created if created is not None else int(time.time()),
        "model": model,
        "param": param,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "completion_tokens_details": {
                "reasoning_tokens": 0,
                "accepted_prediction_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
        },
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "logprobs": None,
                "finish_reason": finish_reason,
                "index": 0,
            }
        ],
    }


def check_duplicate_ids(ids, id_type="item"):
    """
    检查列表里是否有重复 ID，并返回去重结果与错误信息。

    参数:
        ids: 待检查的 ID 列表。
        id_type: 错误信息里使用的 ID 类型名，例如 ``document`` / ``dataset`` / ``chunk``。

    返回:
        ``(unique_ids, error_messages)``
            - ``unique_ids``：去重后的 ID 列表
            - ``error_messages``：重复项对应的错误信息列表
    """
    id_count = {}
    duplicate_messages = []

    # 统计每个 ID 出现次数
    for id_value in ids:
        id_count[id_value] = id_count.get(id_value, 0) + 1

    # 找出重复项
    for id_value, count in id_count.items():
        if count > 1:
            duplicate_messages.append(f"Duplicate {id_type} ids: {id_value}")

    # 返回去重结果与错误信息
    return list(set(ids)), duplicate_messages


def verify_embedding_availability(embd_id: str, tenant_id: str) -> tuple[bool, str | None]:
    """验证embeddingavailability。"""
    from api.db.joint_services.tenant_model_service import resolve_model_config

    """
    校验某个租户下 embedding 模型是否可用。

    这里会综合校验模型标识是否合法，以及租户是否拥有该模型的使用权限。

    参数:
        embd_id: embedding 模型标识，格式通常为 ``model_name@factory``。
        tenant_id: 用于鉴权的租户 ID。

    返回:
        ``(ok, error)``
            - ``ok`` 为 ``True`` 表示模型可用且已授权
            - ``ok`` 为 ``False`` 时，``error`` 为失败原因
            - 成功时 ``error`` 为 ``None``

    异常:
        ``OperationalError`` 会在函数内部捕获并转换为错误消息返回。
    """
    try:
        resolve_model_config(tenant_id, LLMType.EMBEDDING, embd_id)
    except LookupError as e:
        return False, str(e)
    except OperationalError as e:
        logging.exception(e)
        return False, "Database operation failed"
    except Exception as e:
        logging.exception(e)
        return False, "Internal server error"

    return True, None


def deep_merge(default: dict, custom: dict) -> dict:
    """
    递归合并两个字典，且始终以 ``custom`` 的值为准。

    会先深拷贝 ``default``，再用栈迭代地合并嵌套字典；若 ``custom`` 中
    的某个值不是字典，则直接整体覆盖 ``default`` 中对应项。

    参数:
        default: 含默认值的基础字典。
        custom: 需要覆盖默认值的字典。

    返回:
        合并后的新字典，不会修改入参本身。
    """
    merged = deepcopy(default)
    stack = [(merged, custom)]

    while stack:
        base_dict, override_dict = stack.pop()

        for key, val in override_dict.items():
            if key in base_dict and isinstance(val, dict) and isinstance(base_dict[key], dict):
                stack.append((base_dict[key], val))
            else:
                base_dict[key] = val

    return merged


def remap_dictionary_keys(source_data: dict, key_aliases: dict = None) -> dict:
    """
    按映射规则重命名字典键名。

    参数:
        source_data: 原始字典。
        key_aliases: 可选的自定义映射规则；传入后会覆盖默认映射。

    返回:
        键名已转换、值保持不变的新字典。
    """
    DEFAULT_KEY_MAP = {
        "chunk_num": "chunk_count",
        "doc_num": "document_count",
        "parser_id": "chunk_method",
        "embd_id": "embedding_model",
    }

    transformed_data = {}
    mapping = key_aliases or DEFAULT_KEY_MAP

    for original_key, value in source_data.items():
        mapped_key = mapping.get(original_key, original_key)
        transformed_data[mapped_key] = value

    return transformed_data


def group_by(list_of_dict, key):
    """按某个字段把 dict 列表分组，返回 {字段值: [item, ...]}。"""
    res = {}
    for item in list_of_dict:
        if item[key] in res.keys():
            res[item[key]].append(item)
        else:
            res[item[key]] = [item]
    return res


def get_mcp_tools(mcp_servers: list, timeout: float | int = 10) -> tuple[dict, str]:
    """连接若干 MCP Server，拉取 tools 列表，并合并本地缓存里的 enabled 标志。"""
    results = {}
    tool_call_sessions = []
    try:
        for mcp_server in mcp_servers:
            server_key = mcp_server.id

            cached_tools = mcp_server.variables.get("tools", {})

            tool_call_session = MCPToolCallSession(mcp_server, mcp_server.variables)
            tool_call_sessions.append(tool_call_session)

            try:
                tools = tool_call_session.get_tools(timeout)
            except Exception:
                tools = []

            results[server_key] = []
            for tool in tools:
                tool_dict = tool.model_dump()
                cached_tool = cached_tools.get(tool_dict["name"], {})

                tool_dict["enabled"] = cached_tool.get("enabled", True)
                results[server_key].append(tool_dict)

        return results, ""
    except Exception as e:
        return {}, str(e)
    finally:
        # 性能提示：这里同步关闭会阻塞；后续可考虑挪到后台线程或任务队列。
        close_multiple_mcp_toolcall_sessions(tool_call_sessions)


async def is_strong_enough(chat_model, embedding_model):
    """对 chat / embedding 模型做并发压测（次数由 settings.STRONG_TEST_COUNT 控制）。

用于 GraphRAG 等重任务开跑前确认模型端承载能力；失败则取消任务并抛出异常。"""
    count = settings.STRONG_TEST_COUNT
    if not chat_model or not embedding_model:
        return
    if isinstance(count, int) and count <= 0:
        return

    @timeout(60, 2)
    async def _is_strong_enough():
        """判断是否满足strongenough。"""
        nonlocal chat_model, embedding_model
        if embedding_model:
            await asyncio.wait_for(thread_pool_exec(embedding_model.encode, ["Are you strong enough!?"]), timeout=10)

        if chat_model:
            res = await asyncio.wait_for(chat_model.async_chat("Nothing special.", [{"role": "user", "content": "Are you strong enough!?"}]), timeout=30)
            if "**ERROR**" in res:
                raise Exception(res)

    # GraphRAG 重任务启动前做压力测试
    tasks = [asyncio.create_task(_is_strong_enough()) for _ in range(count)]
    try:
        await asyncio.gather(*tasks, return_exceptions=False)
    except Exception as e:
        logging.error(f"Pressure test failed: {e}")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def get_allowed_llm_factories() -> list:
    """返回允许使用的 LLM 厂商列表；若配置了 ALLOWED_LLM_FACTORIES 则过滤。"""
    factories = list(LLMFactoriesService.get_all(reverse=True, order_by="rank"))
    if settings.ALLOWED_LLM_FACTORIES is None:
        return factories

    return [factory for factory in factories if factory.name in settings.ALLOWED_LLM_FACTORIES]
