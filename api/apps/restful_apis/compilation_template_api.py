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
编译模板只读接口
================================================================================

【这个文件是干什么的？】
  这个模块提供编译模板相关的只读接口，包括内置模板列表和 Wiki 预设模板列表。

【在项目中的角色】
  - 暴露前端模板选择器需要的基础数据。
  - 在数据库尚未初始化时兜底从文件系统加载内置模板。
  - 统一把模板数据补齐成前端可直接消费的格式。

【几个初学者需要知道的概念】
  - 编译模板：定义实体、关系、规则等结构化抽取配置的模板。
  - 内置模板：项目随代码提供的默认模板。
  - Wiki 预设：用于 Wiki 页面结构生成的示例骨架。

【谁调用它？】
  - 前端模板面板。
  - 模板编辑器和模板组装界面。
================================================================================
"""


from quart import Response

from api.apps import current_user, login_required
from api.apps.restful_apis.utils.compilation_template_validation import validate_template_payload
from api.db.services.compilation_template_service import CompilationTemplateService
from api.utils.api_utils import get_json_result, server_error_response


_validate_template_payload = validate_template_payload


@manager.route("/compilation_templates/builtins", methods=["GET"])  # noqa: F821
@login_required
def list_builtin_templates() -> Response:
    """返回内置模板清单。

    这些模板会作为“新增模板组”面板中每个子模板的预填充来源。模板组本身始终由
    用户创建，系统并不会提供内置模板组。
    """
    try:
        templates = CompilationTemplateService.list_builtins()
        if not templates:
            CompilationTemplateService.seed_builtins_from_files()
            templates = CompilationTemplateService.list_builtins()
        if not templates:
            templates = [
                {
                    "id": template["id"],
                    "kind": template["kind"],
                    "display_name": template["name"],
                    "description": template.get("description", ""),
                    "config": template["config"],
                }
                for template in CompilationTemplateService.load_builtins_from_files()
            ]
        templates = CompilationTemplateService.fill_default_llm_for_templates(templates, current_user.id)
        return get_json_result(data=templates)
    except Exception as exc:
        return server_error_response(exc)


@manager.route("/compilation_templates/wiki_presets", methods=["GET"])  # noqa: F821
@login_required
def list_wiki_presets() -> Response:
    """返回 Wiki 页面结构预设。

    预设从 `api/db/init_data/compilation_templates/wiki/*.yaml` 按请求实时加载，
    每条记录都带有 `id`（文件名去后缀）、`topic`、`instruction` 和
    `page_example`，供模板编辑器预填“页面结构示例”和“全局规则”等字段。
    这类数据不依赖数据库初始化。
    """
    try:
        presets = CompilationTemplateService.load_wiki_presets_from_files()
        return get_json_result(data=presets)
    except Exception as exc:
        return server_error_response(exc)
