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
知识库（api/db/services/knowledgebase_service.py）
================================================================================

【这个文件是干什么的？】
  知识库创建、权限校验、文档数量与解析器/Embedding 配置。

【在项目中的角色】
  api/db/services/ 业务数据访问层。

【几个初学者需要知道的概念】
  KnowledgebaseService

【谁调用它？】
  kb_app、dataset API
================================================================================
"""


from datetime import datetime

from peewee import fn, JOIN

from api.db import TenantPermission
from api.db.db_models import DB, Document, Knowledgebase, User, UserCanvas
from api.db.services.common_service import CommonService
from common.time_utils import current_timestamp, datetime_format
from api.db.services import duplicate_name
from api.db.services.user_service import TenantService
from common.misc_utils import get_uuid
from common.constants import StatusEnum
from api.constants import DATASET_NAME_LIMIT
from api.utils.api_utils import get_parser_config, get_data_error_result


def _base_model_name(embd_id: str) -> str:
    """去掉 embd_id 中的 provider/instance 后缀，返回基础模型名。"""
    parts = embd_id.rsplit("@", 2)
    return parts[0]


def validate_dataset_embedding_models(kbs):
    """校验给定数据集是否全部使用同一个 embedding 模型（或全部未配置）。

    失败时返回错误信息字符串，成功时返回 ``None``。
    """
    # 要么所有数据集都有 embedding 模型，要么都没有；不允许混用。
    embd_ids = [kb.embd_id for kb in kbs if kb.embd_id]
    has_embd = len(embd_ids) > 0
    if has_embd and len(embd_ids) != len(kbs):
        return "Cannot search across datasets where some have embedding models and others do not."
    if has_embd:
        embd_nms = list({_base_model_name(eid) for eid in embd_ids})
        if len(embd_nms) > 1:
            return f"Datasets use different embedding models: {[kb.embd_id for kb in kbs]}"
    return None


class KnowledgebaseService(CommonService):
    """知识库创建、权限校验、文档数量与解析器配置。"""

    """管理数据集操作的服务类。

    该类继承 CommonService，为数据集管理提供专用能力，
    包括文档解析状态跟踪、访问控制和配置管理等。
    负责处理列表、创建、更新、删除等操作，
    同时管理知识库关联的文档与权限。

    该类实现了一组完整的方法，用于：
    - 校验文档解析状态
    - 知识库访问控制
    - 解析器配置管理
    - 基于租户的数据集组织

    属性：
        model: 用于数据库操作的 Knowledgebase 模型类。
    """

    model = Knowledgebase

    @classmethod
    def _visibility_and_status_filter(cls, joined_tenant_ids, user_id):
        """
        构造一个表示知识库可见性的 Peewee 过滤表达式
        ，并附带有效状态约束。

        可见性规则：
        - `joined_tenant_ids` 中任一租户拥有的团队知识库（`permission == TenantPermission.TEAM`）
        - 当前用户自己拥有的知识库（`tenant_id == user_id`）
        并且始终要求 `StatusEnum.VALID`。
        """
        return ((cls.model.tenant_id.in_(joined_tenant_ids) & (cls.model.permission == TenantPermission.TEAM.value)) | (cls.model.tenant_id == user_id)) & (cls.model.status == StatusEnum.VALID.value)

    @classmethod
    @DB.connection_context()
    def accessible4deletion(cls, kb_id, user_id):
        """检查指定用户是否可以删除某个数据集。

        该方法通过检查用户是否为数据集创建者，
        来判断其是否有删除权限。

        Args:
            kb_id (str): 待检查数据集的唯一标识。
            user_id (str): 尝试删除该数据集的用户唯一标识。

        Returns:
            bool: 若用户有权限删除该数据集则为 True，
                  否则为 False；可能是无权限，也可能是数据集不存在。

        示例：
            >>> KnowledgebaseService.accessible4deletion("kb123", "user456")
            True

        注意：
            - 该方法只检查创建者权限
            - 返回 False 可能表示：
                1. 数据集不存在
                2. 用户不是该数据集的创建者
        """
        # 检查用户是否可以删除该数据集
        docs = cls.model.select(cls.model.id).where(cls.model.id == kb_id, cls.model.created_by == user_id).paginate(0, 1)
        docs = docs.dicts()
        if not docs:
            return False
        return True

    @classmethod
    @DB.connection_context()
    def is_parsed_done(cls, kb_id):
        # 检查数据集中的所有文档是否都已完成解析
        #
        # 参数：
        #     kb_id: 知识库 ID
        #
        # 返回：
        #     如果所有文档都已解析成功，则返回 (True, None)
        #     如果任一文档尚未完成解析，则返回 (False, error_message)
        """判断是否满足parseddone。"""
        from common.constants import TaskStatus
        from api.db.services.document_service import DocumentService

        # 获取数据集信息
        kbs = cls.query(id=kb_id)
        if not kbs:
            return False, "Knowledge base not found"
        kb = kbs[0]

        # 获取数据集内全部文档
        docs, _ = DocumentService.get_by_kb_id(kb_id, 1, 1000, "create_time", True, "", [], [])

        # 检查每个文档的解析状态
        for doc in docs:
            # 如果文档仍在解析中，不允许创建对话
            if doc["run"] == TaskStatus.RUNNING.value or doc["run"] == TaskStatus.CANCEL.value or doc["run"] == TaskStatus.FAIL.value:
                return False, f"Document '{doc['name']}' in dataset '{kb.name}' is still being parsed. Please wait until all documents are parsed before starting a chat."
            # 如果文档尚未解析且没有分块，也不允许创建对话
            if doc["run"] == TaskStatus.UNSTART.value and doc["chunk_num"] == 0:
                return False, f"Document '{doc['name']}' in dataset '{kb.name}' has not been parsed yet. Please parse all documents before starting a chat."

        return True, None

    @classmethod
    @DB.connection_context()
    def list_documents_by_ids(cls, kb_ids):
        # 获取给定数据集 ID 对应的文档 ID
        # 参数：
        #     kb_ids: 数据集 ID 列表
        # 返回：
        #     文档 ID 列表
        """列出文档列表byids。"""
        doc_ids = cls.model.select(Document.id.alias("document_id")).join(Document, on=(cls.model.id == Document.kb_id)).where(cls.model.id.in_(kb_ids))
        doc_ids = list(doc_ids.dicts())
        doc_ids = [doc["document_id"] for doc in doc_ids]
        return doc_ids

    @classmethod
    @DB.connection_context()
    def get_by_tenant_ids(cls, joined_tenant_ids, user_id, page_number, items_per_page, orderby, desc, keywords, parser_id=None):
        # 按租户 ID 获取知识库，并支持分页和过滤
        # 参数：
        #     joined_tenant_ids: 租户 ID 列表
        #     user_id: 当前用户 ID
        #     page_number: 分页页码
        #     items_per_page: 每页数量
        #     orderby: 排序字段
        #     desc: 是否倒序
        #     keywords: 搜索关键词
        #     parser_id: 可选的 parser ID 过滤条件
        # 返回：
        #     (knowledge_base_list, total_count) 元组
        """获取by租户ids。"""
        fields = [
            cls.model.id,
            cls.model.avatar,
            cls.model.name,
            cls.model.language,
            cls.model.description,
            cls.model.tenant_id,
            cls.model.permission,
            cls.model.doc_num,
            cls.model.token_num,
            cls.model.chunk_num,
            cls.model.parser_id,
            cls.model.embd_id,
            User.nickname,
            User.avatar.alias("tenant_avatar"),
            cls.model.update_time,
        ]
        if keywords:
            kbs = (
                cls.model.select(*fields)
                .join(User, on=(cls.model.tenant_id == User.id))
                .where(
                    cls._visibility_and_status_filter(joined_tenant_ids, user_id),
                    fn.LOWER(cls.model.name).contains(keywords.lower()),
                )
            )
        else:
            kbs = (
                cls.model.select(*fields)
                .join(User, on=(cls.model.tenant_id == User.id))
                .where(
                    cls._visibility_and_status_filter(joined_tenant_ids, user_id),
                )
            )
        if parser_id:
            kbs = kbs.where(cls.model.parser_id == parser_id)
        if desc:
            kbs = kbs.order_by(cls.model.getter_by(orderby).desc())
        else:
            kbs = kbs.order_by(cls.model.getter_by(orderby).asc())

        count = kbs.count()

        if page_number and items_per_page:
            kbs = kbs.paginate(page_number, items_per_page)

        return list(kbs.dicts()), count

    @classmethod
    @DB.connection_context()
    def get_all_kb_by_tenant_ids(cls, tenant_ids, user_id):
        # 会获取所有有权限访问的知识库，请谨慎使用。
        """获取allkbby租户ids。"""
        fields = [
            cls.model.name,
            cls.model.avatar,
            cls.model.language,
            cls.model.permission,
            cls.model.doc_num,
            cls.model.token_num,
            cls.model.chunk_num,
            cls.model.status,
            cls.model.create_date,
            cls.model.update_date,
        ]
        # 查找团队知识库和自有知识库
        kbs = cls.model.select(*fields).where(cls._visibility_and_status_filter(tenant_ids, user_id))
        # 按 create_time 升序排序
        kbs.order_by(cls.model.create_time.asc())
        # 深分页可能较慢，后续再优化。
        offset, limit = 0, 50
        res = []
        while True:
            kb_batch = kbs.offset(offset).limit(limit)
            _temp = list(kb_batch.dicts())
            if not _temp:
                break
            res.extend(_temp)
            offset += limit
        return res

    @classmethod
    @DB.connection_context()
    def get_kb_ids(cls, tenant_id):
        # 获取租户下的所有数据集 ID
        # 参数：
        #     tenant_id: 租户 ID
        # 返回：
        #     数据集 ID 列表
        """获取kbids。"""
        fields = [
            cls.model.id,
        ]
        kbs = cls.model.select(*fields).where(cls.model.tenant_id == tenant_id)
        kb_ids = [kb.id for kb in kbs]
        return kb_ids

    @classmethod
    @DB.connection_context()
    def get_detail(cls, kb_id):
        # 获取数据集的详细信息
        # 参数：
        #     kb_id: 知识库 ID
        # 返回：
        #     包含数据集详情的字典
        """获取detail。"""
        fields = [
            cls.model.id,
            cls.model.embd_id,
            cls.model.avatar,
            cls.model.name,
            cls.model.language,
            cls.model.description,
            cls.model.permission,
            cls.model.doc_num,
            cls.model.token_num,
            cls.model.chunk_num,
            cls.model.parser_id,
            cls.model.pipeline_id,
            UserCanvas.title.alias("pipeline_name"),
            UserCanvas.avatar.alias("pipeline_avatar"),
            cls.model.parser_config,
            cls.model.pagerank,
            cls.model.graphrag_task_id,
            cls.model.graphrag_task_finish_at,
            cls.model.raptor_task_id,
            cls.model.raptor_task_finish_at,
            cls.model.mindmap_task_id,
            cls.model.mindmap_task_finish_at,
            cls.model.artifact_task_id,
            cls.model.artifact_task_finish_at,
            cls.model.skill_task_id,
            cls.model.skill_task_finish_at,
            cls.model.create_time,
            cls.model.update_time,
        ]
        kbs = (
            cls.model.select(*fields)
            .join(UserCanvas, on=(cls.model.pipeline_id == UserCanvas.id), join_type=JOIN.LEFT_OUTER)
            .where((cls.model.id == kb_id), (cls.model.status == StatusEnum.VALID.value))
            .dicts()
        )
        if not kbs:
            return None
        return kbs[0]

    @classmethod
    @DB.connection_context()
    def update_parser_config(cls, id, config):
        # 更新数据集的解析器配置
        # 参数：
        #     id: Knowledge base ID
        #     config: 新的解析器配置
        """更新parser配置。"""
        e, m = cls.get_by_id(id)
        if not e:
            raise LookupError(f"dataset({id}) not found.")

        def dfs_update(old, new):
            # 深度更新嵌套配置
            """处理dfsupdate。"""
            for k, v in new.items():
                if k not in old:
                    old[k] = v
                    continue
                if isinstance(v, dict):
                    assert isinstance(old[k], dict)
                    dfs_update(old[k], v)
                elif isinstance(v, list):
                    assert isinstance(old[k], list)
                    old[k] = list(set(old[k] + v))
                else:
                    old[k] = v

        dfs_update(m.parser_config, config)
        cls.update_by_id(id, {"parser_config": m.parser_config})

    @classmethod
    @DB.connection_context()
    def delete_field_map(cls, id):
        """删除fieldmap。"""
        e, m = cls.get_by_id(id)
        if not e:
            raise LookupError(f"dataset({id}) not found.")

        m.parser_config.pop("field_map", None)
        cls.update_by_id(id, {"parser_config": m.parser_config})

    @classmethod
    @DB.connection_context()
    def get_field_map(cls, ids):
        # 获取知识库的字段映射
        # 参数：
        #     ids: 数据集 ID 列表
        # 返回：
        #     字段映射字典
        """获取fieldmap。"""
        conf = {}
        for k in cls.get_by_ids(ids):
            if k.parser_config and "field_map" in k.parser_config:
                conf.update(k.parser_config["field_map"])
        return conf

    @classmethod
    @DB.connection_context()
    def get_by_name(cls, kb_name, tenant_id):
        # 根据名称和租户 ID 获取数据集
        # 参数：
        #     kb_name: 知识库名称
        #     tenant_id: 租户 ID
        # 返回：
        #     (exists, knowledge_base) 元组
        """获取by名称。"""
        kb = cls.model.select().where((cls.model.name == kb_name) & (cls.model.tenant_id == tenant_id) & (cls.model.status == StatusEnum.VALID.value))
        if kb:
            return True, kb[0]
        return False, None

    @classmethod
    @DB.connection_context()
    def get_all_ids(cls):
        # 获取所有数据集 ID
        # 返回：
        #     所有数据集 ID 列表

        """获取allids。"""
        return [m["id"] for m in cls.model.select(cls.model.id).dicts()]

    @classmethod
    @DB.connection_context()
    def create_with_name(cls, *, name: str, tenant_id: str, parser_id: str | None = None, **kwargs):
        """按名称创建数据集（知识库），并带上 kb_app 默认值。

        这里封装了 kb_app.create 使用的创建逻辑，便于其他调用方
        （包括 RESTFul 接口）复用同样的行为。

        Returns:
            (ok: bool, model_or_msg): 成功时返回 (True, Knowledgebase 模型实例)；
                                      失败时返回 (False, error_message)。
        """
        # 校验名称
        if not isinstance(name, str):
            return False, get_data_error_result(message="Dataset name must be string.")
        dataset_name = name.strip()
        if dataset_name == "":
            return False, get_data_error_result(message="Dataset name can't be empty.")
        if len(dataset_name.encode("utf-8")) > DATASET_NAME_LIMIT:
            return False, get_data_error_result(message=f"Dataset name length is {len(dataset_name)} which is large than {DATASET_NAME_LIMIT}")

        # 在租户内去重名称
        dataset_name = duplicate_name(
            cls.query,
            name=dataset_name,
            tenant_id=tenant_id,
            status=StatusEnum.VALID.value,
        )

        # 校验租户存在
        ok, _t = TenantService.get_by_id(tenant_id)
        if not ok:
            return False, get_data_error_result(message="Tenant not found.")

        # 组装载荷
        kb_id = get_uuid()
        payload = {
            "id": kb_id,
            "name": dataset_name,
            "tenant_id": tenant_id,
            "created_by": tenant_id,
            "parser_id": (parser_id or "naive"),
            **kwargs,  # 包含 description、language、permission、avatar、parser_config 等可选字段
        }

        # 更新 parser_config（始终用校验后的默认/合并配置覆盖）
        payload["parser_config"] = get_parser_config(parser_id, kwargs.get("parser_config"))
        payload["parser_config"]["llm_id"] = _t.llm_id

        return True, payload

    @classmethod
    @DB.connection_context()
    def get_list(cls, joined_tenant_ids, user_id, page_number, items_per_page, orderby, desc, id, name, keywords, parser_id=None):
        # 获取知识库列表，并支持过滤和分页
        # 参数：
        #     joined_tenant_ids: 租户 ID 列表
        #     user_id: 当前用户 ID
        #     page_number: 分页页码
        #     items_per_page: 每页数量
        #     orderby: 排序字段
        #     desc: 是否倒序
        #     id: 可选的 ID 过滤条件
        #     name: 可选的名称过滤条件
        #     keywords: 可选的关键词过滤条件
        #     parser_id: 可选的 parser ID 过滤条件
        # 返回：
        #     知识库列表
        #     知识库总数
        """获取list。"""
        kbs = cls.model.select()
        if id:
            kbs = kbs.where(cls.model.id == id)
        if name:
            kbs = kbs.where(cls.model.name == name)
        if keywords:
            kbs = kbs.where(fn.LOWER(cls.model.name).contains(keywords.lower()))
        if parser_id:
            kbs = kbs.where(cls.model.parser_id == parser_id)

        kbs = kbs.where(cls._visibility_and_status_filter(joined_tenant_ids, user_id))

        if desc:
            kbs = kbs.order_by(cls.model.getter_by(orderby).desc())
        else:
            kbs = kbs.order_by(cls.model.getter_by(orderby).asc())

        total = kbs.count()
        kbs = kbs.paginate(page_number, items_per_page)

        return list(kbs.dicts()), total

    @classmethod
    @DB.connection_context()
    def accessible(cls, kb_id, user_id):
        # 检查用户是否可访问某个数据集
        # 参数：
        #     kb_id: 知识库 ID
        #     user_id: 用户 ID
        # 返回：
        #     表示是否可访问的布尔值
        """处理accessible。"""
        e, kb = cls.get_by_id(kb_id)
        if not e:
            return False

        if kb.status != StatusEnum.VALID.value:
            return False

        if kb.tenant_id == user_id:
            return True

        if kb.permission != TenantPermission.TEAM.value:
            return False

        joined_tenants = TenantService.get_joined_tenants_by_user_id(user_id)
        return any(tenant["tenant_id"] == kb.tenant_id for tenant in joined_tenants)

    @classmethod
    @DB.connection_context()
    def get_kb_by_id(cls, kb_id, user_id):
        # 根据数据集 ID 和用户 ID 获取数据集
        # 参数：
        #     kb_id: 知识库 ID
        #     user_id: 用户 ID
        # 返回：
        #     包含数据集信息的列表
        """获取kbbyid。"""
        e, kb = cls.get_by_id(kb_id)
        if not e or not cls.accessible(kb_id, user_id):
            return []
        return [kb.to_dict()]

    @classmethod
    @DB.connection_context()
    def get_kb_by_name(cls, kb_name, user_id):
        # 根据数据集名称和用户 ID 获取数据集
        # 参数：
        #     kb_name: 知识库名称
        #     user_id: 用户 ID
        # 返回：
        #     包含数据集信息的列表
        """获取kbby名称。"""
        kbs = cls.query(name=kb_name, status=StatusEnum.VALID.value)
        for kb in kbs:
            if cls.accessible(kb.id, user_id):
                return [kb.to_dict()]
        return []

    @classmethod
    @DB.connection_context()
    def atomic_increase_doc_num_by_id(cls, kb_id):
        """处理atomicincrease文档numbyid。"""
        data = {}
        data["update_time"] = current_timestamp()
        data["update_date"] = datetime_format(datetime.now())
        data["doc_num"] = cls.model.doc_num + 1
        num = cls.model.update(data).where(cls.model.id == kb_id).execute()
        return num

    @classmethod
    @DB.connection_context()
    def update_document_number_in_init(cls, kb_id, doc_num):
        """
        仅在系统初始化时使用该函数。
        """
        ok, kb = cls.get_by_id(kb_id)
        if not ok:
            return
        kb.doc_num = doc_num

        dirty_fields = kb.dirty_fields
        if cls.model._meta.combined.get("update_time") in dirty_fields:
            dirty_fields.remove(cls.model._meta.combined["update_time"])

        if cls.model._meta.combined.get("update_date") in dirty_fields:
            dirty_fields.remove(cls.model._meta.combined["update_date"])

        try:
            kb.save(only=dirty_fields)
        except ValueError as e:
            if str(e) == "no data to save!":
                pass  # 这是允许的
            else:
                raise e

    @classmethod
    @DB.connection_context()
    def decrease_document_num_in_delete(cls, kb_id, doc_num_info: dict):
        """处理decrease文档numindelete。"""
        kb_row = cls.model.get_by_id(kb_id)
        if not kb_row:
            raise RuntimeError(f"kb_id {kb_id} does not exist")
        update_dict = {
            "doc_num": kb_row.doc_num - doc_num_info["doc_num"],
            "chunk_num": kb_row.chunk_num - doc_num_info["chunk_num"],
            "token_num": kb_row.token_num - doc_num_info["token_num"],
            "update_time": current_timestamp(),
            "update_date": datetime_format(datetime.now()),
        }
        return cls.model.update(update_dict).where(cls.model.id == kb_id).execute()

    @classmethod
    @DB.connection_context()
    def get_null_tenant_embd_id_row(cls):
        """获取null租户embdidrow。"""
        fields = [cls.model.id, cls.model.tenant_id, cls.model.embd_id]
        objs = cls.model.select(*fields).where(cls.model.tenant_embd_id.is_null())
        return list(objs)
