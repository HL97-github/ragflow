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
模型查询与默认模型接口
================================================================================

【这个文件是干什么的？】
  这个模块提供模型列表查询和默认模型配置接口，主要面向租户查看自己已添加的
  模型，以及读取或设置默认聊天/向量/重排等模型。

【在项目中的角色】
  - 暴露与“租户模型配置”相关的 REST API。
  - 负责基础权限判断和请求参数解析。
  - 把具体业务委托给 `models_api_service`。

【几个初学者需要知道的概念】
  - 默认模型：系统在未显式指定模型时的兜底模型配置。
  - 已添加模型：租户已经绑定到自己账号下的可用模型实例。
  - `owner_tenant_id`：团队场景下，允许在有权限时查看所属租户的模型。

【谁调用它？】
  - 前端模型设置页面。
  - 需要读取默认模型配置的管理接口或页面。
================================================================================
"""

import logging

from quart import request

from api.apps import login_required
from api.apps.services import models_api_service
from api.db.services.user_service import TenantService
from api.utils.api_utils import (
    add_tenant_id_to_kwargs,
    get_error_argument_result,
    get_error_data_result,
    get_result,
)


@manager.route("/models", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_added_models(tenant_id: str):
    """
    列出指定租户已添加的全部模型。
    ---
    tags:
      - Models
    security:
      - ApiKeyAuth: []
    parameters:
      - in: query
        name: owner_tenant_id
        type: string
        required: false
        description: "If provided, list models from the owner tenant's scope after access validation."
      - in: query
        name: type
        type: string
        required: false
        description: "Model type filter (chat, embedding, rerank, asr, vision, tts, ocr)."
      - in: header
        name: Authorization
        type: string
        required: true
        description: Bearer token for authentication.
    responses:
      200:
        description: List of added models.
        schema:
          type: object
          properties:
            data:
              type: object
              properties:
                models:
                  type: array
                  items:
                    type: object
                    properties:
                      model_provider:
                        type: string
                      model_instance:
                        type: string
                      model_name:
                        type: string
                      model_id:
                        type: string
                      model_type:
                        type: string
                      enable:
                        type: boolean
    """
    model_type_filter = request.args.get("type")
    owner_tenant_id = request.args.get("owner_tenant_id")
    try:
        target_tenant_id = tenant_id
        if owner_tenant_id:
            if owner_tenant_id != tenant_id:
                joined_tenants = TenantService.get_joined_tenants_by_user_id(tenant_id)
                allowed_tenant_ids = {tenant_id, *(tenant["tenant_id"] for tenant in joined_tenants)}
                if owner_tenant_id not in allowed_tenant_ids:
                    return get_error_data_result(message="Permission denied")
            target_tenant_id = owner_tenant_id

        success, result = models_api_service.list_tenant_added_models(target_tenant_id, model_type_filter)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/models/default", methods=["GET"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
def get_default_models(tenant_id: str):
    """
    列出租户当前配置的默认模型。
    ---
    tags:
      - Models
    security:
      - ApiKeyAuth: []
    parameters:
      - in: header
        name: Authorization
        type: string
        required: true
        description: Bearer token for authentication.
    responses:
      200:
        description: List of default models.
        schema:
          type: object
          properties:
            data:
              type: object
              properties:
                models:
                  type: array
                  items:
                    type: object
                    properties:
                      model_provider:
                        type: string
                      model_instance:
                        type: string
                      model_name:
                        type: string
                      model_id:
                        type: string
                      model_type:
                        type: string
                      enable:
                        type: boolean
    """
    try:
        success, result = models_api_service.list_tenant_default_models(tenant_id)
        if success:
            return get_result(data=result)
        else:
            return get_error_data_result(message=result)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")


@manager.route("/models/default", methods=["PATCH"])  # noqa: F821
@login_required
@add_tenant_id_to_kwargs
async def set_default_models(tenant_id: str):
    """
    设置或清空租户某一类默认模型。
    ---
    tags:
      - Models
    security:
      - ApiKeyAuth: []
    parameters:
      - in: header
        name: Authorization
        type: string
        required: true
        description: Bearer token for authentication.
      - in: body
        name: body
        description: Model configuration.
        required: true
        schema:
          type: object
          required:
            - model_type
          properties:
            model_provider:
              type: string
              description: Provider name. Required when setting a model; omit to clear.
            model_instance:
              type: string
              description: Instance name. Required when setting a model; omit to clear.
            model_name:
              type: string
              description: Model name. Required when setting a model; omit to clear.
            model_id:
              type: string
              description: Tenant model id. If provided, it takes precedence over model_provider/model_instance/model_name.
            model_type:
              type: string
              description: "Model type: chat, embedding, rerank, asr, vision, tts, ocr"
    responses:
      200:
        description: Default model updated.
        schema:
          type: object
    """
    data = await request.get_json()
    if not data or "model_type" not in data:
        return get_error_argument_result(message="model_type is required")

    model_provider = data.get("model_provider", "")
    model_instance = data.get("model_instance", "")
    model_name = data.get("model_name", "")
    model_id = data.get("model_id", "")
    model_type = data["model_type"]

    try:
        success, msg = models_api_service.set_tenant_default_models(tenant_id, model_provider, model_instance, model_name, model_type, model_id)
        if success:
            logging.info(f"success: {success}, msg: {msg}")
            return get_result(message=msg)
        else:
            return get_error_data_result(message=msg)
    except Exception as e:
        logging.exception(e)
        return get_error_data_result(message="Internal server error")
