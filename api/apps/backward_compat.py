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
旧版 API 兼容层（Backward Compatibility）
================================================================================

【这个文件是干什么的？】
  REST 重构后路径/方法变了，但仍有客户端打旧地址。本文件把「旧路由」注册上，
  内部直接调用对应的新版 restful_apis 处理函数，避免老集成立刻挂掉。

【在项目中的角色】
  - 位于 API 路由兼容层，专门承接旧路径并转发到新的 REST 或页面实现。

【几个初学者需要知道的概念】
  - manager           → 挂到 /api/v1   （大部分旧 REST）
  - legacy_v1_manager → 挂到 /v1       （极少数历史路径，如 /v1/system/healthz）

  每条路由上方有「旧路径 → 新路径」中文注释；函数体内一般只做转发 + deprecation 日志。
  启动时由 api/apps/__init__.py 调用 register_backward_compat_routes(app)。

【谁调用它？】
  - `api/apps/__init__.py` 会在应用启动时调用 `register_backward_compat_routes(app)` 注册这些兼容路由。
  - 老版本客户端命中旧 URL 时，最终会间接走到本文件里的转发逻辑。
================================================================================
"""
"""
已弃用 API 端点的兼容层。

这个模块为 RESTful API 迁移过程中被废弃的旧路由继续提供支持。
每个旧路由都会转发到对应的新 API 实现。

已弃用 API 及其替代关系：
- POST /api/v1/agents/{agent_id}/completions -> POST /api/v1/agents/chat/completions
- POST /api/v1/agents_openai/{agent_id}/chat/completions -> POST /api/v1/agents/chat/completions
- POST /api/v1/chats/{chat_id}/completions -> POST /api/v1/chat/completions
- POST /api/v1/chats_openai/{chat_id}/chat/completions -> POST /api/v1/openai/{chat_id}/chat/completions
- GET /api/v1/datasets/{dataset_id}/knowledge_graph -> GET /api/v1/datasets/{dataset_id}/graph
- DELETE /api/v1/datasets/{dataset_id}/knowledge_graph -> DELETE /api/v1/datasets/{dataset_id}/graph
- POST /api/v1/datasets/{dataset_id}/run_graphrag -> POST /api/v1/datasets/{dataset_id}/index?type=graph
- GET /api/v1/datasets/{dataset_id}/trace_graphrag -> GET /api/v1/datasets/{dataset_id}/index?type=graph
- POST /api/v1/datasets/{dataset_id}/run_raptor -> POST /api/v1/datasets/{dataset_id}/index?type=raptor
- GET /api/v1/datasets/{dataset_id}/trace_raptor -> GET /api/v1/datasets/{dataset_id}/index?type=raptor
- PUT /api/v1/chats/{chat_id}/sessions/{session_id} -> PATCH /api/v1/chats/{chat_id}/sessions/{session_id}
- DELETE /api/v1/chats -> DELETE /api/v1/chats/{chat_id}（通过请求体传参）
- POST /api/v1/file/convert -> POST /api/v1/files/link-to-datasets
- POST /v1/document/upload_info -> POST /api/v1/documents/upload
- GET /api/v1/file/* -> GET /api/v1/files*
- POST /api/v1/file/* -> POST /api/v1/files*
- GET /api/v1/document/get/{doc_id} -> GET /api/v1/documents/{doc_id}/preview
- GET /api/v1/document/download/{doc_id} -> GET /api/v1/agents/attachments/{doc_id}/download
- GET /v1/document/download/{attachment_id} -> GET /api/v1/agents/attachments/{attachment_id}/download
- GET /v1/system/healthz -> GET /api/v1/system/healthz
- POST /api/v1/sessions/related_questions -> POST /api/v1/chat/recommandation
- PUT（chunk 更新）-> PATCH（chunk 更新）
"""

import logging

from quart import Blueprint, jsonify, request

from api.apps import login_required
from api.apps.restful_apis import agent_api, chat_api, chunk_api, dataset_api, document_api, file2document_api, file_api, openai_api
from api.apps.restful_apis.system_api import run_health_checks
from api.apps.services import dataset_api_service, file_api_service
from api.utils.api_utils import add_tenant_id_to_kwargs, get_data_error_result, get_json_result, get_request_json

manager = Blueprint("backward_compat", __name__)
legacy_v1_manager = Blueprint("backward_compat_legacy_v1", __name__)


def _index_result(success, result):
    """索引类接口统一包装：成功返回 data，失败返回错误 message。"""
    if success:
        return get_json_result(data=result)
    return get_data_error_result(message=result)


# =============================================================================
# 系统接口
# =============================================================================


@legacy_v1_manager.route("/system/healthz", methods=["GET"])
async def deprecated_system_healthz():
    """
    已弃用：请改用 `GET /api/v1/system/healthz`。

    旧路径：`GET /v1/system/healthz`
    新路径：`GET /api/v1/system/healthz`
    """
    logging.warning("API endpoint /v1/system/healthz is deprecated. Please use /api/v1/system/healthz instead.")
    result, all_ok = run_health_checks()
    return jsonify(result), (200 if all_ok else 500)


# =============================================================================
# 对话补全接口
# =============================================================================


@manager.route("/chats/<chat_id>/completions", methods=["POST"])
@login_required
async def deprecated_chat_completions(chat_id):
    """
    已弃用：请改用 `POST /api/v1/chat/completions`。

    旧路径：`POST /api/v1/chats/{chat_id}/completions`
    新路径：`POST /api/v1/chat/completions`
    """
    logging.warning(
        "API endpoint /api/v1/chats/%s/completions is deprecated. Please use /api/v1/chat/completions instead.",
        chat_id,
    )
    # 转发到新的 API 实现
    return await chat_api.session_completion(chat_id)


# POST /api/v1/chats_openai/<chat_id>/chat/completions - 【已弃用】→ /api/v1/openai/.../chat/completions
@manager.route("/chats_openai/<chat_id>/chat/completions", methods=["POST"])
@login_required
async def deprecated_openai_chat_completions(chat_id):
    """
    已弃用：请改用 `POST /api/v1/openai/{chat_id}/chat/completions`。

    旧路径：`POST /api/v1/chats_openai/{chat_id}/chat/completions`
    新路径：`POST /api/v1/openai/{chat_id}/chat/completions`
    """
    logging.warning(
        "API endpoint /api/v1/chats_openai/%s/chat/completions is deprecated. Please use /api/v1/openai/%s/chat/completions instead.",
        chat_id,
        chat_id,
    )
    # 转发到新的 API 实现
    return await openai_api.openai_chat_completions(chat_id)


# POST /api/v1/agents_openai/<agent_id>/chat/completions - 【已弃用】→ /api/v1/agents/chat/completions
@manager.route("/agents_openai/<agent_id>/chat/completions", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_agents_openai_chat_completions(agent_id, tenant_id=None):
    """
    已弃用：请改用带 `openai-compatible=true` 的
    `POST /api/v1/agents/chat/completions`。

    旧路径：`POST /api/v1/agents_openai/{agent_id}/chat/completions`
    新路径：`POST /api/v1/agents/chat/completions`
    """
    logging.warning(
        "API endpoint /api/v1/agents_openai/%s/chat/completions is deprecated. Please use /api/v1/agents/chat/completions with `openai-compatible` instead.",
        agent_id,
    )
    req = dict(await get_request_json())
    req["openai-compatible"] = True
    request._cached_payload = req
    return await agent_api.agent_chat_completion(tenant_id=tenant_id, agent_id=agent_id)


# =============================================================================
# 数据集图谱与索引接口
# =============================================================================


@manager.route("/datasets/<dataset_id>/knowledge_graph", methods=["GET"])
@login_required
async def deprecated_get_knowledge_graph(dataset_id):
    """
    已弃用：请改用 `GET /api/v1/datasets/{dataset_id}/graph`。

    旧路径：`GET /api/v1/datasets/{dataset_id}/knowledge_graph`
    新路径：`GET /api/v1/datasets/{dataset_id}/graph`
    """
    logging.warning(
        "API endpoint /api/v1/datasets/%s/knowledge_graph is deprecated. Please use /api/v1/datasets/%s/graph instead.",
        dataset_id,
        dataset_id,
    )
    return await dataset_api.get_knowledge_graph(dataset_id=dataset_id)


# DELETE /api/v1/datasets/<dataset_id>/knowledge_graph - 【已弃用】→ DELETE .../graph
@manager.route("/datasets/<dataset_id>/knowledge_graph", methods=["DELETE"])
@login_required
async def deprecated_delete_knowledge_graph(dataset_id):
    """
    已弃用：请改用 `DELETE /api/v1/datasets/{dataset_id}/graph`。

    旧路径：`DELETE /api/v1/datasets/{dataset_id}/knowledge_graph`
    新路径：`DELETE /api/v1/datasets/{dataset_id}/graph`
    """
    logging.warning(
        "API endpoint DELETE /api/v1/datasets/%s/knowledge_graph is deprecated. Please use DELETE /api/v1/datasets/%s/graph instead.",
        dataset_id,
        dataset_id,
    )
    return await dataset_api.delete_knowledge_graph(dataset_id=dataset_id)


# POST /api/v1/datasets/<dataset_id>/run_graphrag - 【已弃用】→ POST .../index?type=graph
@manager.route("/datasets/<dataset_id>/run_graphrag", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_run_graphrag(dataset_id, tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/datasets/{dataset_id}/index?type=graph`。

    旧路径：`POST /api/v1/datasets/{dataset_id}/run_graphrag`
    新路径：`POST /api/v1/datasets/{dataset_id}/index?type=graph`
    """
    logging.warning(
        "API endpoint /api/v1/datasets/%s/run_graphrag is deprecated. Please use /api/v1/datasets/%s/index?type=graph instead.",
        dataset_id,
        dataset_id,
    )
    return _index_result(*dataset_api_service.run_index(dataset_id, tenant_id, "graph"))


# GET /api/v1/datasets/<dataset_id>/trace_graphrag - 【已弃用】→ GET .../index?type=graph
@manager.route("/datasets/<dataset_id>/trace_graphrag", methods=["GET"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_trace_graphrag(dataset_id, tenant_id=None):
    """
    已弃用：请改用 `GET /api/v1/datasets/{dataset_id}/index?type=graph`。

    旧路径：`GET /api/v1/datasets/{dataset_id}/trace_graphrag`
    新路径：`GET /api/v1/datasets/{dataset_id}/index?type=graph`
    """
    logging.warning(
        "API endpoint /api/v1/datasets/%s/trace_graphrag is deprecated. Please use /api/v1/datasets/%s/index?type=graph instead.",
        dataset_id,
        dataset_id,
    )
    return _index_result(*dataset_api_service.trace_index(dataset_id, tenant_id, "graph"))


# POST /api/v1/datasets/<dataset_id>/run_raptor - 【已弃用】→ POST .../index?type=raptor
@manager.route("/datasets/<dataset_id>/run_raptor", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_run_raptor(dataset_id, tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/datasets/{dataset_id}/index?type=raptor`。

    旧路径：`POST /api/v1/datasets/{dataset_id}/run_raptor`
    新路径：`POST /api/v1/datasets/{dataset_id}/index?type=raptor`
    """
    logging.warning(
        "API endpoint /api/v1/datasets/%s/run_raptor is deprecated. Please use /api/v1/datasets/%s/index?type=raptor instead.",
        dataset_id,
        dataset_id,
    )
    return _index_result(*dataset_api_service.run_index(dataset_id, tenant_id, "raptor"))


# GET /api/v1/datasets/<dataset_id>/trace_raptor - 【已弃用】→ GET .../index?type=raptor
@manager.route("/datasets/<dataset_id>/trace_raptor", methods=["GET"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_trace_raptor(dataset_id, tenant_id=None):
    """
    已弃用：请改用 `GET /api/v1/datasets/{dataset_id}/index?type=raptor`。

    旧路径：`GET /api/v1/datasets/{dataset_id}/trace_raptor`
    新路径：`GET /api/v1/datasets/{dataset_id}/index?type=raptor`
    """
    logging.warning(
        "API endpoint /api/v1/datasets/%s/trace_raptor is deprecated. Please use /api/v1/datasets/%s/index?type=raptor instead.",
        dataset_id,
        dataset_id,
    )
    return _index_result(*dataset_api_service.trace_index(dataset_id, tenant_id, "raptor"))


# =============================================================================
# 对话会话接口
# =============================================================================


@manager.route("/chats/<chat_id>/sessions/<session_id>", methods=["PUT"])
@login_required
async def deprecated_update_session(chat_id, session_id):
    """
    已弃用：请改用 `PATCH /api/v1/chats/{chat_id}/sessions/{session_id}`。

    旧路径：`PUT /api/v1/chats/{chat_id}/sessions/{session_id}`
    新路径：`PATCH /api/v1/chats/{chat_id}/sessions/{session_id}`
    """
    logging.warning(
        "API endpoint PUT /api/v1/chats/%s/sessions/%s is deprecated. Please use PATCH /api/v1/chats/%s/sessions/%s instead.",
        chat_id,
        session_id,
        chat_id,
        session_id,
    )
    # 转发到新的 API 实现
    return await chat_api.update_session(chat_id, session_id)


# =============================================================================
# 文件接口（旧 `/api/v1/file/*` -> 新 `/api/v1/files*`）
# =============================================================================


@manager.route("/file/get/<file_id>", methods=["GET"])
@login_required
async def deprecated_file_get(file_id):
    """
    已弃用：请改用 `GET /api/v1/files/{file_id}`。

    旧路径：`GET /api/v1/file/get/{file_id}`
    新路径：`GET /api/v1/files/{file_id}`
    """
    logging.warning(
        "API endpoint /api/v1/file/get/%s is deprecated. Please use /api/v1/files/%s instead.",
        file_id,
        file_id,
    )
    # 转发到新的 API 实现（下载）
    return await file_api.download(file_id=file_id)


# GET /api/v1/file/list - 【已弃用】列文件 → GET /api/v1/files
@manager.route("/file/list", methods=["GET"])
@login_required
async def deprecated_file_list():
    """
    已弃用：请改用 `GET /api/v1/files`。

    旧路径：`GET /api/v1/file/list?...`
    新路径：`GET /api/v1/files?...`
    """
    logging.warning("API endpoint /api/v1/file/list is deprecated. Please use /api/v1/files instead.")
    # 转发到新的 API 实现
    return await file_api.list_files()


# GET /api/v1/file/all_parent_folder - 【已弃用】祖先目录 → /api/v1/files/.../ancestors
@manager.route("/file/all_parent_folder", methods=["GET"])
@login_required
async def deprecated_file_all_parent_folder():
    """
    已弃用：请改用 `GET /api/v1/files/{file_id}/ancestors`。

    旧路径：`GET /api/v1/file/all_parent_folder?file_id=...`
    新路径：`GET /api/v1/files/{file_id}/ancestors`
    """
    file_id = request.args.get("file_id")
    if not file_id:
        return get_data_error_result(message="`file_id` query parameter is required")
    logging.warning(
        "API endpoint /api/v1/file/all_parent_folder is deprecated. Please use /api/v1/files/%s/ancestors instead.",
        file_id,
    )
    # 转发到新的 API 实现
    return await file_api.ancestors(file_id=file_id)


# GET /api/v1/file/parent_folder - 【已弃用】父目录 → /api/v1/files/.../parent
@manager.route("/file/parent_folder", methods=["GET"])
@login_required
async def deprecated_file_parent_folder():
    """
    已弃用：请改用 `GET /api/v1/files/{file_id}/parent`。

    旧路径：`GET /api/v1/file/parent_folder?file_id=...`
    新路径：`GET /api/v1/files/{file_id}/parent`
    """
    file_id = request.args.get("file_id")
    if not file_id:
        return get_data_error_result(message="`file_id` query parameter is required")
    logging.warning(
        "API endpoint /api/v1/file/parent_folder is deprecated. Please use /api/v1/files/%s/parent instead.",
        file_id,
    )
    # 转发到新的 API 实现
    return await file_api.parent_folder(file_id=file_id)


# GET /api/v1/file/root_folder - 【已弃用】根目录（已并入 files 列表接口）
@manager.route("/file/root_folder", methods=["GET"])
@login_required
async def deprecated_file_root_folder():
    """
    已弃用：根目录现在可通过 `GET /api/v1/files?parent_id=...` 访问。

    旧路径：`GET /api/v1/file/root_folder`
    新路径：`GET /api/v1/files?parent_id=<root_id>`
    """
    logging.warning("API endpoint /api/v1/file/root_folder is deprecated. Please use /api/v1/files with appropriate parent_id instead.")
    # 转发到新的 API 实现，并通过空 `parent_id` 获取根目录
    return await file_api.list_files()


# POST /api/v1/file/create - 【已弃用】建文件夹 → POST /api/v1/files
@manager.route("/file/create", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_file_create(tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/files`。

    旧路径：`POST /api/v1/file/create`
    新路径：`POST /api/v1/files`
    """
    logging.warning("API endpoint /api/v1/file/create is deprecated. Please use POST /api/v1/files instead.")
    # 转发到新的 API 实现
    return await file_api.create_or_upload(tenant_id=tenant_id)


# POST /api/v1/file/upload - 【已弃用】上传 → POST /api/v1/files
@manager.route("/file/upload", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_file_upload(tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/files`（使用 multipart/form-data）。

    旧路径：`POST /api/v1/file/upload`
    新路径：`POST /api/v1/files`
    """
    logging.warning("API endpoint /api/v1/file/upload is deprecated. Please use POST /api/v1/files with multipart/form-data instead.")
    # 转发到新的 API 实现
    return await file_api.create_or_upload(tenant_id=tenant_id)


# POST /api/v1/file/convert - 【已弃用】关联到知识库 → /api/v1/files/link-to-datasets
@manager.route("/file/convert", methods=["POST"])
@login_required
async def deprecated_file_convert():
    """
    已弃用：请改用 `POST /api/v1/files/link-to-datasets`。

    旧路径：`POST /api/v1/file/convert`
    新路径：`POST /api/v1/files/link-to-datasets`
    """
    logging.warning("API endpoint /api/v1/file/convert is deprecated. Please use POST /api/v1/files/link-to-datasets instead.")
    return await file2document_api.convert()


# POST /api/v1/file/mv - 【已弃用】移动 → POST /api/v1/files/move
@manager.route("/file/mv", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_file_mv(tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/files/move`。

    旧路径：`POST /api/v1/file/mv`
    新路径：`POST /api/v1/files/move`
    """
    logging.warning("API endpoint /api/v1/file/mv is deprecated. Please use POST /api/v1/files/move instead.")
    # 转发到新的 API 实现
    return await file_api.move(tenant_id=tenant_id)


# POST /api/v1/file/rename - 【已弃用】重命名（已并入文件更新能力）
@manager.route("/file/rename", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_file_rename(tenant_id=None):
    """
    已弃用：请改用携带 `new_name` 的 `POST /api/v1/files/move`。

    旧路径：`POST /api/v1/file/rename`
    新路径：`POST /api/v1/files/move`
    """
    logging.warning("API endpoint /api/v1/file/rename is deprecated. Please use POST /api/v1/files/move with `new_name` instead.")
    # 将旧 API 请求格式转换为新格式
    req = await request.get_json()
    # 旧 API 使用 `file_id` 和 `name`，新 API 使用 `src_file_ids` 和 `new_name`
    src_file_ids = [req.get("file_id")]
    new_name = req.get("name")
    # 使用转换后的参数直接调用底层服务
    try:
        success, result = await file_api_service.move_files(tenant_id, src_file_ids, None, new_name)
        if success:
            return get_json_result(data=result)
        else:
            return get_data_error_result(message=result)
    except Exception as e:
        logging.exception(e)
        return get_data_error_result(message="Internal server error")


# POST /api/v1/file/rm - 【已弃用】删除 → DELETE /api/v1/files
@manager.route("/file/rm", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_file_rm(tenant_id=None):
    """
    已弃用：请改用 `DELETE /api/v1/files`。

    旧路径：`POST /api/v1/file/rm`
    新路径：`DELETE /api/v1/files`
    """
    logging.warning("API endpoint /api/v1/file/rm is deprecated. Please use DELETE /api/v1/files instead.")
    # 将旧的 POST + body 形式转成新的 DELETE 语义
    # 新 API 期望 JSON 请求体里带 `ids`
    return await file_api.delete(tenant_id=tenant_id)


# =============================================================================
# 相关推荐问题接口
# =============================================================================


@manager.route("/sessions/related_questions", methods=["POST"])
@login_required
async def deprecated_related_questions():
    """
    已弃用：请改用 `POST /api/v1/chat/recommendation`。

    旧路径：`POST /api/v1/sessions/related_questions`
    新路径：`POST /api/v1/chat/recommendation`
    """
    logging.warning("API endpoint /api/v1/sessions/related_questions is deprecated. Please use /api/v1/chat/recommendation instead.")
    # 转发到新的 API 实现
    return await chat_api.recommendation()


# =============================================================================
# Chunk 更新接口（PUT -> PATCH）
# =============================================================================


@manager.route("/datasets/<dataset_id>/documents/<document_id>/chunks/<chunk_id>", methods=["PUT"])
@login_required
async def deprecated_update_chunk(dataset_id, document_id, chunk_id):
    """
    已弃用：请改用
    `PATCH /api/v1/datasets/{dataset_id}/documents/{document_id}/chunks/{chunk_id}`。

    旧路径：`PUT /api/v1/datasets/{dataset_id}/documents/{document_id}/chunks/{chunk_id}`
    新路径：`PATCH /api/v1/datasets/{dataset_id}/documents/{document_id}/chunks/{chunk_id}`
    """
    logging.warning(
        "API endpoint PUT /api/v1/datasets/%s/documents/%s/chunks/%s is deprecated. Please use PATCH instead.",
        dataset_id,
        document_id,
        chunk_id,
    )
    # 转发到新的 API 实现
    return await chunk_api.update_chunk(dataset_id=dataset_id, document_id=document_id, chunk_id=chunk_id)


# =============================================================================
# 文件上传信息接口
# =============================================================================


@manager.route("/file/upload_info", methods=["POST"])
@login_required
async def deprecated_file_upload_info():
    """
    已弃用：请改用 `POST /api/v1/documents/upload`。

    旧路径：`POST /api/v1/file/upload_info`
    新路径：`POST /api/v1/documents/upload`
    """
    from api.apps import current_user

    logging.warning("API endpoint /api/v1/file/upload_info is deprecated. Please use POST /api/v1/documents/upload instead.")
    # 转发到新的 API 实现
    # 这里是直接调用函数，因此需要显式传入 tenant_id
    tenant_id = current_user.id
    return await document_api.upload_info(tenant_id=tenant_id)


@legacy_v1_manager.route("/document/upload_info", methods=["POST"])
@login_required
async def deprecated_legacy_document_upload_info():
    """
    已弃用：请改用 `POST /api/v1/documents/upload`。

    旧路径：`POST /v1/document/upload_info`
    新路径：`POST /api/v1/documents/upload`
    """
    from api.apps import current_user

    logging.warning("API endpoint /v1/document/upload_info is deprecated. Please use POST /api/v1/documents/upload instead.")
    tenant_id = current_user.id
    return await document_api.upload_info(tenant_id=tenant_id)


# =============================================================================
# 文档接口
# =============================================================================


@manager.route("/datasets/<dataset_id>/documents/<document_id>", methods=["PUT"])
@login_required
async def deprecated_update_document(dataset_id, document_id):
    """
    已弃用：请改用 `PATCH /api/v1/datasets/{dataset_id}/documents/{document_id}`。

    旧路径：`PUT /api/v1/datasets/{dataset_id}/documents/{document_id}`
    新路径：`PATCH /api/v1/datasets/{dataset_id}/documents/{document_id}`
    """
    logging.warning(
        "API endpoint PUT /api/v1/datasets/%s/documents/%s is deprecated. Please use PATCH instead.",
        dataset_id,
        document_id,
    )
    # 转发到新的 API 实现
    return await document_api.update_document(dataset_id=dataset_id, document_id=document_id)


# GET /api/v1/document/get/<doc_id> - 【已弃用】预览 → /api/v1/documents/<doc_id>/preview
@manager.route("/document/get/<doc_id>", methods=["GET"])
@login_required
async def deprecated_document_get(doc_id):
    """
    已弃用：请改用 `GET /api/v1/documents/{doc_id}/preview`。

    旧路径：`GET /api/v1/document/get/{doc_id}`
    新路径：`GET /api/v1/documents/{doc_id}/preview`
    """
    logging.warning(
        "API endpoint /api/v1/document/get/%s is deprecated. Please use /api/v1/documents/%s/preview instead.",
        doc_id,
        doc_id,
    )
    return await document_api.get(doc_id)


# GET /api/v1/document/download/<doc_id> - 【已弃用】下载 → /api/v1/documents/<doc_id>/download
@manager.route("/document/download/<doc_id>", methods=["GET"])
@login_required
async def deprecated_document_download(doc_id):
    """
    已弃用：请改用 `GET /api/v1/agents/attachments/{attachment_id}/download`。

    旧路径：`GET /api/v1/document/download/{doc_id}`
    新路径：`GET /api/v1/agents/attachments/{doc_id}/download`
    """
    logging.warning(
        "API endpoint /api/v1/document/download/%s is deprecated. Please use /api/v1/agents/attachments/%s/download instead.",
        doc_id,
        doc_id,
    )
    return await agent_api.download_attachment(attachment_id=doc_id)


# GET /v1/document/download/<attachment_id> - 【已弃用】→ /api/v1/documents/.../download
@legacy_v1_manager.route("/document/download/<attachment_id>", methods=["GET"])
@login_required
async def document_download_v1(attachment_id):
    """
    `/v1` 下文档下载接口的兼容别名。

    旧路径：`GET /v1/document/download/{attachment_id}`
    新路径：`GET /api/v1/agents/attachments/{attachment_id}/download`
    """
    logging.warning(
        "API endpoint /v1/document/download/%s is deprecated. Please use /api/v1/agents/attachments/%s/download instead.",
        attachment_id,
        attachment_id,
    )
    return await agent_api.download_attachment(attachment_id=attachment_id)


# =============================================================================
# Agent 对话接口
# =============================================================================


@manager.route("/agents/<agent_id>/completions", methods=["POST"])
@login_required
@add_tenant_id_to_kwargs
async def deprecated_agent_completions(agent_id, tenant_id=None):
    """
    已弃用：请改用 `POST /api/v1/agents/chat/completions`。

    旧路径：`POST /api/v1/agents/{agent_id}/completions`
    新路径：`POST /api/v1/agents/chat/completions`
    """
    logging.warning(
        "API endpoint /api/v1/agents/%s/completions is deprecated. Please use /api/v1/agents/chat/completions instead.",
        agent_id,
    )
    return await agent_api.agent_chat_completion(tenant_id=tenant_id, agent_id=agent_id)


def register_backward_compat_routes(app_instance):
    """
    将所有兼容旧版的路由注册到应用实例上。
    """
    app_instance.register_blueprint(manager, url_prefix="/api/v1")
    app_instance.register_blueprint(legacy_v1_manager, url_prefix="/v1")
    logging.info("Backward compatibility routes registered successfully.")
