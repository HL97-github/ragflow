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
编译模板服务
================================================================================

【这个文件是干什么的？】
这个模块负责管理 `CompilationTemplate` 表，并提供系统内置模板、
租户自定义模板以及 wiki 预设模板的读取与整理能力。

【在项目中的角色】
它是编译模板能力的数据服务核心。上层接口、知识库解析配置页、
以及编排逻辑在需要读取模板配置、补默认模型或加载磁盘模板时，都会经过这里。

【几个初学者需要知道的概念】
1. 这里的“模板”指结构化的编译/解析配置，不是前端页面模板。
2. `builtin` 模板来自仓库里的 YAML 文件，属于系统预置能力。
3. 老模板数据未必带 `llm_id`，所以读路径上会补一个默认值，避免前端看到空字段。

【谁调用它？】
通常由模板管理 API、知识库配置逻辑、初始化种子脚本和编排器调用。
================================================================================
"""


import logging
import os

from peewee import fn
from ruamel.yaml import YAML

from api.db.db_models import CompilationTemplate, DB
from api.db.services.common_service import CommonService
from common.constants import StatusEnum
from common.file_utils import get_project_base_directory


class CompilationTemplateService(CommonService):
    """编译模板表与内置模板文件的统一服务入口。"""

    model = CompilationTemplate

    @classmethod
    def fill_config_default_llm(cls, config: dict, tenant_id: str | None) -> dict:
        """为模板配置补齐默认 `llm_id`，但不直接回写数据库。"""
        if not isinstance(config, dict) or config.get("llm_id") or not tenant_id:
            return config
        try:
            from api.db.services.user_service import TenantService

            ok, tenant = TenantService.get_by_id(tenant_id)
            if ok and getattr(tenant, "tenant_llm_id", None):
                config = dict(config)
                config["llm_id"] = tenant.tenant_llm_id
        except Exception:
            logging.exception(
                "compilation_template: llm_id default-fill lookup failed for tenant=%s",
                tenant_id,
            )
        return config

    @classmethod
    def fill_default_llm_for_templates(cls, templates: list[dict], tenant_id: str | None) -> list[dict]:
        """批量为模板列表补齐默认 `llm_id`。"""
        if not tenant_id:
            return templates
        filled = []
        for template in templates:
            item = dict(template)
            item["config"] = cls.fill_config_default_llm(item.get("config") or {}, tenant_id)
            filled.append(item)
        return filled

    @classmethod
    def _sort_builtins(cls, templates: list[dict]) -> list[dict]:
        """对内置模板做稳定排序，方便前端展示。"""
        return sorted(
            templates,
            key=lambda template: (
                template.get("kind") == "empty" or template.get("id") == "empty",
                template.get("display_name") or template.get("name") or "",
            ),
        )

    @classmethod
    @DB.connection_context()
    def ensure_table(cls) -> None:
        """在目标表不存在时创建数据表。"""
        if not cls.model.table_exists():
            cls.model.create_table(safe=True)

    @classmethod
    def _to_saved_dict(cls, template: CompilationTemplate) -> dict:
        """把数据库模型转换成对外暴露的字典结构。"""
        data = template.to_dict()
        config = data.get("config") or {}
        # 在读取时懒补 `llm_id`，把租户默认聊天模型带给前端，
        # 这样旧模板（创建时还没有这个字段）也能拿到一个值。
        # 这里只是读路径上的默认值，不会修改数据库中的原始记录。
        # 如果租户本身也没有默认聊天模型，就继续保持缺省，让调用方自行兜底。
        if isinstance(config, dict) and not config.get("llm_id"):
            tenant_id = data.get("tenant_id")
            if tenant_id:
                try:
                    from api.db.services.user_service import TenantService

                    ok, tenant = TenantService.get_by_id(tenant_id)
                    if ok and getattr(tenant, "tenant_llm_id", None):
                        config = dict(config)
                        config["llm_id"] = tenant.tenant_llm_id
                except Exception:
                    logging.exception(
                        "compilation_template: llm_id lazy-fill lookup failed for tenant=%s",
                        tenant_id,
                    )
        return {
            "id": data["id"],
            "name": data["name"],
            "description": data.get("description") or "",
            "kind": data["kind"],
            "config": cls.fill_config_default_llm(config, data.get("tenant_id")),
            "create_time": data.get("create_time"),
            "update_time": data.get("update_time"),
        }

    @classmethod
    def _to_builtin_dict(cls, template: CompilationTemplate) -> dict:
        """把内置模板模型转换成更适合前端使用的字典。"""
        data = template.to_dict()
        return {
            "id": data["id"],
            "kind": data["kind"],
            "display_name": data["name"],
            "description": data.get("description") or "",
            "config": data.get("config") or {},
        }

    @classmethod
    @DB.connection_context()
    def list_saved(cls, tenant_id: str, keywords: str = "", kind: str = "", orderby: str = "create_time", desc: bool = True) -> list[dict]:
        """列出租户保存的自定义模板。"""
        query = cls.model.select().where(
            cls.model.tenant_id == tenant_id,
            cls.model.status == StatusEnum.VALID.value,
        )
        if keywords:
            query = query.where(cls.model.name.contains(keywords))
        if kind:
            query = query.where(cls.model.kind == kind)
        if not hasattr(cls.model, orderby):
            orderby = "create_time"
        order_field = getattr(cls.model, orderby)
        query = query.order_by(order_field.desc() if desc else order_field.asc())
        return [cls._to_saved_dict(template) for template in query]

    @classmethod
    @DB.connection_context()
    def list_builtins(cls) -> list[dict]:
        """列出数据库中的全部内置模板。"""
        cls.ensure_table()
        query = cls.model.select().where(cls.model.is_builtin, cls.model.status == StatusEnum.VALID.value).order_by(cls.model.create_time.asc(), cls.model.name.asc())
        return cls._sort_builtins([cls._to_builtin_dict(template) for template in query])

    @classmethod
    @DB.connection_context()
    def get_saved(cls, template_id: str, tenant_id: str) -> dict | None:
        """读取租户下指定 ID 的模板。"""
        template = cls.model.get_or_none(
            cls.model.id == template_id,
            cls.model.tenant_id == tenant_id,
            cls.model.status == StatusEnum.VALID.value,
        )
        return cls._to_saved_dict(template) if template else None

    @classmethod
    @DB.connection_context()
    def name_exists(cls, tenant_id: str, name: str, exclude_id: str = "") -> bool:
        """判断租户下是否已存在同名模板。"""
        query = cls.model.select(fn.COUNT(cls.model.id)).where(
            cls.model.tenant_id == tenant_id,
            cls.model.name == name,
            cls.model.status == StatusEnum.VALID.value,
        )
        if exclude_id:
            query = query.where(cls.model.id != exclude_id)
        return query.scalar() > 0

    @classmethod
    @DB.connection_context()
    def upsert_builtin(cls, template: dict) -> None:
        """把一条内置模板写入数据库；已存在则更新。"""
        template_id = template["id"]
        existing = cls.model.get_or_none(cls.model.id == template_id)
        data = {
            "id": template_id,
            "tenant_id": None,
            "name": template["name"],
            "description": template.get("description", ""),
            "kind": template["kind"],
            "config": template["config"],
            "is_builtin": True,
            "status": StatusEnum.VALID.value,
        }
        if existing:
            cls.update_by_id(template_id, data)
        else:
            cls.insert(**data)

    @classmethod
    def seed_builtins_from_files(cls) -> None:
        """从磁盘模板文件读取并写入全部内置模板。"""
        cls.ensure_table()
        for template in cls.load_builtins_from_files():
            cls.upsert_builtin(template)

    @classmethod
    def load_builtins_from_files(cls) -> list[dict]:
        """从仓库中的 YAML 文件加载内置编译模板。"""
        template_dir = os.path.join(get_project_base_directory(), "api", "db", "init_data", "compilation_templates")
        if not os.path.exists(template_dir):
            logging.warning("Missing compilation templates: %s", template_dir)
            return []

        templates = []
        yaml = YAML(typ="safe", pure=True)
        for filename in sorted(os.listdir(template_dir)):
            if not filename.endswith((".yaml", ".yml")):
                continue
            template_path = os.path.join(template_dir, filename)
            try:
                with open(template_path, "r", encoding="utf-8") as f:
                    template = yaml.load(f) or {}
                kind = template.get("kind")
                display_name = template.get("display_name")
                config = template.get("config")
                if not kind or not display_name or not isinstance(config, dict):
                    logging.warning("Skipping invalid compilation template file: %s", template_path)
                    continue
                templates.append(
                    {
                        "id": os.path.splitext(filename)[0],
                        "name": display_name,
                        "description": template.get("description", ""),
                        "kind": kind,
                        "config": config,
                    }
                )
            except Exception as e:
                logging.exception("Add compilation template error for %s: %s", template_path, e)
        return cls._sort_builtins(templates)

    @classmethod
    def load_wiki_presets_from_files(cls) -> list[dict]:
        """从 ``api/db/init_data/compilation_templates/wiki/*.yaml`` 加载 wiki 页面结构预设。

        每个文件都会生成一条预设字典，包含 ``topic``、``instruction``、
        ``page_example`` 等字段；另外还会从文件名派生 ``id``，
        这样即使多个预设拥有相同的 ``topic``，前端列表也能稳定区分。
        这种“同 topic 多预设”本来就是设计目标，界面会再按 topic 分组。

        这里每次调用都直接读文件系统，不做数据库 seed，也不做 ES 缓存。
        因为这类数据是只读参考数据，请求量也低。错误隔离策略与
        :meth:`load_builtins_from_files` 一致：单个坏文件只记日志并跳过，
        不影响其余文件继续加载。最终按文件名排序，保证结果稳定。
        """
        wiki_dir = os.path.join(
            get_project_base_directory(),
            "api",
            "db",
            "init_data",
            "compilation_templates",
            "wiki",
        )
        if not os.path.exists(wiki_dir):
            logging.warning("Missing wiki presets directory: %s", wiki_dir)
            return []

        presets: list[dict] = []
        yaml = YAML(typ="safe", pure=True)
        for filename in sorted(os.listdir(wiki_dir)):
            if not filename.endswith((".yaml", ".yml")):
                continue
            path = os.path.join(wiki_dir, filename)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    doc = yaml.load(f) or {}
            except Exception:
                logging.exception("wiki preset load failed for %s", path)
                continue
            if not isinstance(doc, dict):
                logging.warning("wiki preset skipped (not a mapping): %s", path)
                continue
            # 缺失字段统一退化为空字符串，避免前端每一行都写空值判断。
            presets.append(
                {
                    "id": os.path.splitext(filename)[0],
                    "topic": str(doc.get("topic") or "").strip(),
                    "instruction": str(doc.get("instruction") or ""),
                    "page_example": str(doc.get("page_example") or ""),
                }
            )
        return presets
