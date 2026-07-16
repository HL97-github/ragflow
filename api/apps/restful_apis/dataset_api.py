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
Dataset（知识库）REST API
================================================================================

【这个文件是干什么的？】
  提供知识库的创建、删除、更新、检索配置、标签聚合、元数据字段、索引任务和图谱相关接口。

【在项目中的角色】
  - 是 `/api/v1/datasets/...` 这组接口的入口，承接知识库管理页的大部分操作。
  - 负责把请求参数校验后转交 `api.apps.services.dataset_api_service` 等服务层处理。

【几个初学者需要知道的概念】
  - Dataset / Knowledge Base：代码里经常互换使用，都是知识库的意思。
  - Parser Config：控制文档解析、分块、元数据抽取等行为的配置对象。
  - Embedding Model：把文本转成向量的模型，知识库建立索引时会用到。

【谁调用它？】
  - 知识库列表页、详情页、设置页，以及知识库相关的前端操作。
================================================================================
"""

import logging

from peewee import OperationalError
from quart import request
from common.constants import RetCode
from api.apps import login_required, current_user
from api.utils.api_utils import get_error_argument_result, get_error_data_result, get_json_result, get_result, add_tenant_id_to_kwargs
from api.utils.pagination_utils import validate_rest_api_page_size
from api.utils.validation_utils import (
    CreateDatasetReq,
    DeleteDatasetReq,
    ListDatasetReq,
    SearchDatasetReq,
    SearchDatasetsReq,
    UpdateDatasetReq,
    validate_and_parse_json_request,
    validate_and_parse_request_args,
)
from api.apps.services import dataset_api_service


# ----- 标签与元数据 -----
# GET /api/v1/datasets/tags/aggregation - 跨知识库聚合标签统计
@manager.route("/datasets/tags/aggregation", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def aggregate_tags(tenant_id):
    """处理aggregatetags。"""
    dataset_ids = request.args.get("dataset_ids", "").split(",")
    dataset_ids = [d for d in dataset_ids if d]
    if not dataset_ids:
        return get_error_data_result(message="Lack of dataset_ids in query parameters")

    try:
        success, result = dataset_api_service.aggregate_tags(dataset_ids, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/metadata/flattened - 获取扁平化元数据字段列表
@manager.route("/datasets/metadata/flattened", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_flattened_metadata(tenant_id):
    """获取flattened元数据。"""
    dataset_ids = request.args.get("dataset_ids", "").split(",")
    dataset_ids = [d for d in dataset_ids if d]
    if not dataset_ids:
        return get_error_data_result(message="Lack of dataset_ids in query parameters")

    try:
        success, result = dataset_api_service.get_flattened_metadata(dataset_ids, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# ----- 知识库 CRUD -----
# POST /api/v1/datasets - 创建知识库
@manager.route("/datasets", methods=["POST"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def create(tenant_id: str = None):
    """
    创建新的知识库。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
      - in: body
        name: body
        description: 知识库创建参数。
        required: true
        schema:
          type: object
          required:
            - name
          properties:
            name:
              type: string
              description: 知识库名称（必填）。
            avatar:
              type: string
              description: 可选的 Base64 编码头像图片。
            description:
              type: string
              description: 可选的知识库描述。
            embedding_model:
              type: string
              description: 可选的嵌入模型名称；若省略则使用租户默认嵌入模型。
            permission:
              type: string
              enum: ['me', 'team']
              description: 知识库可见性（仅自己可见或团队共享）。
            chunk_method:
              type: string
              enum: ["naive", "book", "email", "laws", "manual", "one", "paper",
                     "picture", "presentation", "qa", "table", "tag"]
              description: 分块方式；若省略则默认使用 "naive"。
            parser_config:
              type: object
              description: 可选的解析器配置；服务端会补齐默认值。
    responses:
      200:
        description: 操作成功。
        schema:
          type: object
          properties:
            data:
              type: object
    """
    req, err = await validate_and_parse_json_request(request, CreateDatasetReq)
    if err is not None:
        return get_error_argument_result(err)

    try:
        if not tenant_id:
            tenant_id = current_user.id
        success, result = await dataset_api_service.create_dataset(tenant_id, req)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except LookupError as e:
        return get_error_argument_result(str(e))
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# DELETE /api/v1/datasets - 批量删除知识库
@manager.route("/datasets", methods=["DELETE"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def delete(tenant_id):
    """
    删除知识库。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
      - in: body
        name: body
        description: 知识库删除参数。
        required: true
        schema:
          type: object
          required:
            - ids
          properties:
            ids:
              type: array or null
              items:
                type: string
              description: |
                指定要删除的知识库：
                - 若为 `null`，则删除全部知识库。
                - 若为 ID 数组，则只删除指定知识库。
                - 若为空数组，则不删除任何知识库。
    responses:
      200:
        description: 操作成功。
        schema:
          type: object
    """
    req, err = await validate_and_parse_json_request(request, DeleteDatasetReq)
    if err is not None:
        return get_error_argument_result(err)

    try:
        success, result = await dataset_api_service.delete_datasets(tenant_id, req.get("ids"), req.get("delete_all", False))
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except OperationalError as e:
        logging.exception(e)
        return get_error_data_result(message="Database operation failed")
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# PUT /api/v1/datasets/<dataset_id> - 更新知识库配置
@manager.route("/datasets/<dataset_id>", methods=["PUT"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def update(tenant_id, dataset_id):
    """
    更新知识库。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: path
        name: dataset_id
        type: string
        required: true
        description: 要更新的知识库 ID。
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
      - in: body
        name: body
        description: 知识库更新参数。
        required: true
        schema:
          type: object
          properties:
            name:
              type: string
              description: 知识库新名称。
            avatar:
              type: string
              description: 更新后的 Base64 头像编码。
            description:
              type: string
              description: 更新后的知识库描述。
            embedding_model:
              type: string
              description: 更新后的嵌入模型名称。
            permission:
              type: string
              enum: ['me', 'team']
              description: 更新后的知识库权限。
            chunk_method:
              type: string
              enum: ["naive", "book", "email", "laws", "manual", "one", "paper",
                     "picture", "presentation", "qa", "table", "tag"
                     ]
              description: 更新后的分块方式。
            pagerank:
              type: integer
              description: 更新后的 PageRank。
            parser_config:
              type: object
              description: 更新后的解析器配置。
    responses:
      200:
        description: 操作成功。
        schema:
          type: object
    """
    # 模型导出时的字段名转换：
    # | 原字段          | 导出后字段 |
    # |----------------|-----------|
    # | embedding_model| embd_id   |
    # | chunk_method   | parser_id |
    extras = {"dataset_id": dataset_id}
    req, err = await validate_and_parse_json_request(request, UpdateDatasetReq, extras=extras, exclude_unset=True)
    if err is not None:
        return get_error_argument_result(err)

    try:
        success, result = await dataset_api_service.update_dataset(tenant_id, dataset_id, req)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except OperationalError as e:
        logging.exception(e)
        return get_error_data_result(message="Database operation failed")
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets - 分页列出知识库
@manager.route("/datasets", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def list_datasets(tenant_id):
    """
    列出知识库。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: query
        name: id
        type: string
        required: false
        description: 用于筛选的知识库 ID。
      - in: query
        name: name
        type: string
        required: false
        description: 用于筛选的知识库名称。
      - in: query
        name: page
        type: integer
        required: false
        default: 1
        description: 页码。
      - in: query
        name: page_size
        type: integer
        required: false
        default: 30
        description: 每页条数。
      - in: query
        name: orderby
        type: string
        required: false
        default: "create_time"
        description: 排序字段。
      - in: query
        name: desc
        type: boolean
        required: false
        default: true
        description: 是否倒序排列。
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
    responses:
      200:
        description: 操作成功。
        schema:
          type: array
          items:
            type: object
    """
    args, err = validate_and_parse_request_args(request, ListDatasetReq)
    if err is not None:
        return get_error_argument_result(err)

    try:
        success, result = dataset_api_service.list_datasets(tenant_id, args)
        if success:
            return get_result(data=result.get("data"), total=result.get("total"))
        else:
            return get_error_data_result(message=result)
    except OperationalError as e:
        logging.exception(e)
        return get_error_data_result(message="Database operation failed")
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id> - 获取知识库详情
@manager.route("/datasets/<dataset_id>", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_dataset(tenant_id, dataset_id):
    """获取数据集。"""
    try:
        success, result = dataset_api_service.get_dataset(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/ingestions/summary - 获取入库任务汇总
@manager.route("/datasets/<dataset_id>/ingestions/summary", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_ingestion_summary(tenant_id, dataset_id):
    """获取ingestionsummary。"""
    try:
        success, result = dataset_api_service.get_ingestion_summary(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/tags - 列出知识库标签
@manager.route("/datasets/<dataset_id>/tags", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def list_tags(tenant_id, dataset_id):
    """列出tags。"""
    try:
        success, result = dataset_api_service.list_tags(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# DELETE /api/v1/datasets/<dataset_id>/tags - 删除知识库标签
@manager.route("/datasets/<dataset_id>/tags", methods=["DELETE"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def delete_tags(tenant_id, dataset_id):
    """删除tags。"""
    req = await request.get_json()
    if not req or "tags" not in req:
        return get_error_data_result(message="Lack of tags in request body")
    if not isinstance(req["tags"], list) or not all(isinstance(t, str) for t in req["tags"]):
        return get_error_argument_result("tags must be a list of strings")

    try:
        success, result = dataset_api_service.delete_tags(dataset_id, tenant_id, req["tags"])
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# PUT /api/v1/datasets/<dataset_id>/tags - 重命名知识库标签
@manager.route("/datasets/<dataset_id>/tags", methods=["PUT"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def rename_tag(tenant_id, dataset_id):
    """处理renametag。"""
    req = await request.get_json()
    if not req or "from_tag" not in req or "to_tag" not in req:
        return get_error_data_result(message="Lack of from_tag or to_tag in request body")
    if not isinstance(req["from_tag"], str) or not isinstance(req["to_tag"], str):
        return get_error_argument_result("from_tag and to_tag must be strings")

    if not req["from_tag"].strip() or not req["to_tag"].strip():
        return get_error_argument_result("from_tag and to_tag must not be empty")

    try:
        success, result = dataset_api_service.rename_tag(dataset_id, tenant_id, req["from_tag"], req["to_tag"])
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# ----- 检索与图谱 -----
# POST /api/v1/datasets/search - 跨知识库检索
@manager.route("/datasets/search", methods=["POST"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def search_datasets(tenant_id):
    """在多个知识库之间执行检索测试。

    `POST /api/v1/datasets/search`
    JSON 请求体：`{"dataset_ids": list[str]（必填）, "question": str（必填）, "doc_ids": list[str], "top_k": int, "page": int, "size": int,
               "similarity_threshold": float, "vector_similarity_weight": float, "use_kg": bool,
               "cross_languages": list[str], "keyword": bool, "meta_data_filter": dict}`
    成功返回：`{"code": 0, "data": {"chunks": [...], "total": int, "labels": [...]}}`
    错误返回：无效请求体时为 `ARGUMENT_ERROR (101)`；无权限或内部错误时为 `DATA_ERROR (102)`。
    """
    req, err = await validate_and_parse_json_request(request, SearchDatasetsReq)
    if err is not None:
        return get_error_argument_result(err)
    success, result = await dataset_api_service.search_datasets(tenant_id, req)
    if success:
        return get_result(data=result)
    else:
        return get_error_data_result(message=result)


# POST /api/v1/datasets/<dataset_id>/search - 在单个知识库内检索
@manager.route("/datasets/<dataset_id>/search", methods=["POST"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def search(tenant_id, dataset_id):
    """在单个知识库内执行检索测试。

    `POST /api/v1/datasets/<dataset_id>/search`
    JSON 请求体：`{"question": str（必填）, "doc_ids": list[str], "top_k": int, "page": int, "size": int,
               "similarity_threshold": float, "vector_similarity_weight": float, "use_kg": bool,
               "cross_languages": list[str], "keyword": bool, "meta_data_filter": dict}`
    成功返回：`{"code": 0, "data": {"chunks": [...], "total": int, "labels": [...]}}`
    错误返回：无效请求体时为 `ARGUMENT_ERROR (101)`；无权限或内部错误时为 `DATA_ERROR (102)`。
    """
    req, err = await validate_and_parse_json_request(request, SearchDatasetReq)
    if err is not None:
        return get_error_argument_result(err)
    req["dataset_ids"] = [dataset_id]
    try:
        success, result = await dataset_api_service.search_datasets(tenant_id, req)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except Exception as e:
        logging.exception(e)
        if "not_found" in str(e):
            return get_error_data_result(message="No chunk found! Check the chunk status please!")
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/graph - 获取知识图谱数据
@manager.route("/datasets/<dataset_id>/graph", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def get_knowledge_graph(tenant_id, dataset_id):
    """获取知识库的知识图谱。

    `GET /api/v1/datasets/<dataset_id>/graph`
    查询参数：可选过滤参数。
    成功返回：`{"code": 0, "data": {...}}`
    错误返回：无权限时为 `AUTHENTICATION_ERROR`；内部错误时为 `DATA_ERROR`。
    """
    try:
        success, result = await dataset_api_service.get_knowledge_graph(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/any_artifact", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def has_any_wiki(tenant_id, dataset_id):
    """探测该知识库是否存在已编译的 Artifact 页面。

    `GET /api/v1/datasets/<dataset_id>/any_artifact`
    成功返回：`{"code": 0, "data": {"has": bool}}`
    前端会据此决定是否在知识库侧边栏展示 Artifact 页签。
    """
    try:
        success, result = await dataset_api_service.has_any_wiki(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/artifacts", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def list_wiki_pages(tenant_id, dataset_id):
    """列出知识库 Artifact 页签下的页面。

    `GET /api/v1/datasets/<dataset_id>/artifacts?page=1&page_size=200&page_type=entity&topic=topic`
    成功返回：`{"code": 0, "data": {"total": int, "items": [{slug, title, page_type}]}}`
    """
    try:
        page = int(request.args.get("page", 1) or 1)
        page_size = int(request.args.get("page_size", 200) or 200)
    except (TypeError, ValueError):
        return get_error_argument_result("page and page_size must be integers")
    page_type = (request.args.get("page_type") or "").strip() or None
    topic = (request.args.get("topic") or "").strip() or None

    try:
        success, result = await dataset_api_service.list_wiki_pages(
            dataset_id,
            tenant_id,
            page=page,
            page_size=page_size,
            page_type=page_type,
            topic=topic,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/artifacts_topics", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def list_wiki_topics(tenant_id, dataset_id):
    """列出知识库 Artifact 页签下的 Wiki 主题。

    `GET /api/v1/datasets/<dataset_id>/artifacts_topics?page=1&page_size=200`
    成功返回：`{"code": 0, "data": {"total": int, "items": [{topic, title, slug}]}}`
    """
    try:
        page = int(request.args.get("page", 1) or 1)
        page_size = int(request.args.get("page_size", 200) or 200)
    except (TypeError, ValueError):
        return get_error_argument_result("page and page_size must be integers")

    try:
        success, result = await dataset_api_service.list_wiki_topics(
            dataset_id,
            tenant_id,
            page=page,
            page_size=page_size,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/artifacts/graph", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def get_wiki_graph(tenant_id, dataset_id):
    """返回该知识库画布图谱的一个增量切片。

    `GET /api/v1/datasets/<dataset_id>/artifacts/graph[?node=<slug>]`
    - 省略 `node`：返回以高权重实体为中心的概览图，并向外扩展直到达到 `MAX_LOADING_ENTITY` 上限。
    - 提供 `node`：返回以该实体为中心的子图，包含所有出边关系及其 `to` 目标（同样受上限约束）。

    成功返回：`{"code": 0, "data": {"entities":[…],"relations":[…]}}`。
    """
    try:
        node = request.args.get("node", None)
        if isinstance(node, str):
            node = node.strip() or None
        success, result = await dataset_api_service.get_wiki_graph(
            dataset_id,
            tenant_id,
            node=node,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/artifacts", methods=["DELETE"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def clear_wiki(tenant_id, dataset_id):
    """清空该知识库在 ES 中的所有 Artifact 相关索引行。

    `DELETE /api/v1/datasets/<dataset_id>/artifacts`
    会删除 artifact 流水线写入的各类 `compile_kwd` 行
    （MAP 提取 / REDUCE 结果 / PLAN / 草稿 / 页面 / 主题 / 图谱行）。
    成功返回：`{"code": 0, "data": {"deleted": {kwd: result}}}`
    """
    try:
        success, result = await dataset_api_service.clear_wiki(
            dataset_id,
            tenant_id,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/artifacts/<page_type>/<path:slug>", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def get_wiki_page(tenant_id, dataset_id, page_type, slug):
    """按 `(page_type, slug)` 获取单个 Artifact 页面。

    `GET /api/v1/datasets/<dataset_id>/artifacts/<page_type>/<slug>`
    `slug` 是 page_type 后面的尾段，和 `content_md_rendered` 中
    Markdown 链接 `artifact/<kb_id>/<page_type>/<slug>` 里使用的形式一致。
    成功返回：`{"code": 0, "data": page_dict | null}`
    """
    try:
        success, result = await dataset_api_service.get_wiki_page(
            dataset_id,
            tenant_id,
            page_type,
            slug,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/any_skill", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def has_any_skill(tenant_id, dataset_id):
    """探测该知识库是否存在已编译的 Corpus2Skill 树。

    `GET /api/v1/datasets/<dataset_id>/any_skill`
    成功返回：`{"code": 0, "data": {"has": bool}}`
    """
    try:
        success, result = await dataset_api_service.has_any_skill(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/skills", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def get_skill_tree(tenant_id, dataset_id):
    """获取该知识库聚合后的递归 Corpus2Skill 树。

    `GET /api/v1/datasets/<dataset_id>/skills`
    成功返回：`{"code": 0, "data": skill_all_row | null}`
    """
    try:
        success, result = await dataset_api_service.get_skill_tree(
            dataset_id,
            tenant_id,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/datasets/<dataset_id>/skills/<path:skill_kwd>", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def get_skill_page(tenant_id, dataset_id, skill_kwd):
    """按 `skill_kwd` 获取单个 Corpus2Skill 节点的完整 Markdown。

    `GET /api/v1/datasets/<dataset_id>/skills/<skill_kwd>`
    成功返回：`{"code": 0, "data": skill_row | null}`
    """
    try:
        success, result = await dataset_api_service.get_skill_page(
            dataset_id,
            tenant_id,
            skill_kwd,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# 这两个 artifact-commit 端点已在这里退役：
#   获取页面提交记录：GET /datasets/<dataset_id>/artifacts/<page_type>/<path:slug>/commits
#   获取单个提交详情：GET /datasets/<dataset_id>/artifacts/commits/<commit_id>
# 它们的功能现在由通用的 file-commit 路由提供：
#   按 slug 查询提交：GET /datasets/<dataset_id>/commits?slug=<page_type>/<name>
#   按 commit_id 查询提交：GET /datasets/<dataset_id>/commits/<commit_id>
# 参见 `api/apps/restful_apis/file_commit_api.py` 和
# `api/db/services/file_commit_service.py`
#（`record_page_edit` / `list_page_commits` / `get_page_commit_detail`）。


@manager.route("/datasets/<dataset_id>/artifacts/<page_type>/<path:slug>", methods=["PUT"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def update_wiki_page(tenant_id, dataset_id, page_type, slug):
    """原地编辑单个 Artifact 页面。

    `PUT /api/v1/datasets/<dataset_id>/artifacts/<page_type>/<slug>`
    请求体：`{"content_md": "<markdown>"}`

    这里只会更新页面行本身；canvas / entity / relation 行会保持旧值，
    直到下一次 Artifact 编译。成功后会返回重新读取的页面字典，
    以便弹窗干净地刷新预览。
    """
    try:
        req = await request.get_json()
        if not isinstance(req, dict):
            return get_error_argument_result("Body must be a JSON object.")
        content_md = req.get("content_md")
        if not isinstance(content_md, str):
            return get_error_argument_result("'content_md' must be a string.")
        # 提交元数据两个字段都是可选的。
        # 若未传 title，服务端会在 `record_edit` 内默认使用 `"Edit <slug>"`。
        title = req.get("title")
        comments = req.get("comments")
        if title is not None and not isinstance(title, str):
            return get_error_argument_result("'title' must be a string.")
        if comments is not None and not isinstance(comments, str):
            return get_error_argument_result("'comments' must be a string.")
        success, result = await dataset_api_service.update_wiki_page(
            dataset_id,
            tenant_id,
            page_type,
            slug,
            content_md,
            user_id=getattr(current_user, "id", None),
            title=title,
            comments=comments,
        )
        if success:
            return get_result(data=result)
        return get_result(data=False, message=result, code=RetCode.AUTHENTICATION_ERROR)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# ----- 索引与嵌入 -----
# POST /api/v1/datasets/<dataset_id>/index - 触发知识库索引构建
@manager.route("/datasets/<dataset_id>/index", methods=["POST"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def run_index(tenant_id, dataset_id):
    """运行index。"""
    index_type = request.args.get("type", "")
    index_type = index_type.lower()
    try:
        success, result = dataset_api_service.run_index(dataset_id, tenant_id, index_type)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/index - 查询索引构建进度
@manager.route("/datasets/<dataset_id>/index", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def trace_index(tenant_id, dataset_id):
    """追踪index。"""
    index_type = request.args.get("type", "")
    index_type = index_type.lower()
    try:
        success, result = dataset_api_service.trace_index(dataset_id, tenant_id, index_type)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# DELETE /api/v1/datasets/<dataset_id>/<index_type> - 删除指定类型索引
@manager.route("/datasets/<dataset_id>/<index_type>", methods=["DELETE"])  # noqa: F821
# DELETE /api/v1/datasets/<dataset_id>/index - 删除知识库全部索引
@manager.route("/datasets/<dataset_id>/index", methods=["DELETE"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def delete_index(tenant_id, dataset_id, index_type=None):
    """删除index。"""
    index_type = (index_type or request.args.get("type", "")).lower()
    if index_type not in dataset_api_service._VALID_INDEX_TYPES:
        return get_error_argument_result(f"Invalid index type '{index_type}'")
    # `wipe` 用来控制是否删除已持久化的索引产物（图谱行 /
    # raptor 摘要）。默认值 true 保持历史行为：
    # 传 `wipe=false` 时，只取消正在运行的任务，同时保留
    # 既有进度，便于后续继续恢复。
    wipe_arg = (request.args.get("wipe", "true") or "true").strip().lower()
    wipe = wipe_arg not in ("false", "0", "no", "off")
    try:
        success, result = dataset_api_service.delete_index(dataset_id, tenant_id, index_type, wipe=wipe)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# POST /api/v1/datasets/<dataset_id>/embedding/check - 检查嵌入模型与维度
@manager.route("/datasets/<dataset_id>/embedding/check", methods=["POST"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def check_embedding(tenant_id, dataset_id):
    """检查embedding。"""
    try:
        req = await request.get_json()
        if not req or not req.get("embd_id"):
            return get_error_data_result(message="`embd_id` is required.")
        status, result = dataset_api_service.check_embedding(dataset_id, tenant_id, req)
        if status is True:
            return get_result(data=result)
        elif status == "not_effective":
            return get_json_result(code=result["code"], message=result["message"], data=result["data"])
        else:
            return get_error_data_result(message=result)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# ----- 入库日志 -----
# GET /api/v1/datasets/<dataset_id>/ingestions - 列出入库操作日志
@manager.route("/datasets/<dataset_id>/ingestions", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def list_ingestion_logs(tenant_id, dataset_id):
    """列出ingestionlogs。"""
    try:
        page = int(request.args.get("page", 0))
        page_size = validate_rest_api_page_size(int(request.args.get("page_size", 0)))
        orderby = request.args.get("orderby", "create_time")
        desc = request.args.get("desc", "true").lower() != "false"
        operation_status = request.args.getlist("operation_status")
        create_date_from = request.args.get("create_date_from", None)
        create_date_to = request.args.get("create_date_to", None)
        log_type = request.args.get("log_type", "dataset")
        keywords = request.args.get("keywords", None)
        success, result = dataset_api_service.list_ingestion_logs(dataset_id, tenant_id, page, page_size, orderby, desc, operation_status, create_date_from, create_date_to, log_type, keywords)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/ingestions/<log_id> - 获取单条入库日志详情
@manager.route("/datasets/<dataset_id>/ingestions/<log_id>", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_ingestion_log(tenant_id, dataset_id, log_id):
    """获取ingestionlog。"""
    try:
        success, result = dataset_api_service.get_ingestion_log(dataset_id, tenant_id, log_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# GET /api/v1/datasets/<dataset_id>/metadata/config - 获取自动元数据提取配置
@manager.route("/datasets/<dataset_id>/metadata/config", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_auto_metadata(tenant_id, dataset_id):
    """
    获取数据集的自动元数据配置。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: path
        name: dataset_id
        type: string
        required: true
        description: 数据集 ID。
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
    responses:
      200:
        description: 操作成功。
        schema:
          type: object
    """
    try:
        success, result = dataset_api_service.get_auto_metadata(dataset_id, tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


# PUT /api/v1/datasets/<dataset_id>/metadata/config - 更新自动元数据提取配置
@manager.route("/datasets/<dataset_id>/metadata/config", methods=["PUT"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def update_auto_metadata(tenant_id, dataset_id):
    """
    更新数据集的自动元数据配置。
    ---
    tags:
      - Datasets
    security:
      - ApiKeyAuth: []
    parameters:
      - in: path
        name: dataset_id
        type: string
        required: true
        description: 数据集 ID。
      - in: header
        name: Authorization
        type: string
        required: true
        description: 用于认证的 Bearer Token。
      - in: body
        name: body
        description: 自动元数据配置。
        required: true
        schema:
          type: object
    responses:
      200:
        description: 操作成功。
        schema:
          type: object
    """
    from api.utils.validation_utils import AutoMetadataConfig

    cfg, err = await validate_and_parse_json_request(request, AutoMetadataConfig)
    if err is not None:
        return get_error_argument_result(err)

    try:
        success, result = await dataset_api_service.update_auto_metadata(dataset_id, tenant_id, cfg)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except ValueError as e:
        return get_error_argument_result(str(e))
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")
