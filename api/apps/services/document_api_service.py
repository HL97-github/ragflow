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
文档接口服务辅助函数
================================================================================

【这个文件是干什么的？】
  这个模块集中封装“文档更新”场景下常用的服务层辅助函数，例如重命名文档、
  修改切块方式、重置重解析状态、映射接口返回字段，以及校验可修改字段。

【在项目中的角色】
  - 作为 REST API 与底层 `DocumentService` 之间的轻量桥接层。
  - 把文档更新时常见的重复逻辑收敛成可复用函数。
  - 统一索引、解析状态、返回字段名等细节处理。

【几个初学者需要知道的概念】
  - 文档重解析：当切块方式或解析配置变化后，需要清空旧结果并重新入库。
  - 文档索引：除了数据库记录，还会同步到检索索引中。
  - API 字段映射：内部字段名与外部接口字段名不一定一致。

【谁调用它？】
  - `api/apps/restful_apis/` 下与文档管理相关的接口模块。
  - 其他需要复用文档更新逻辑的服务层代码。
================================================================================
"""

import logging

from api.db.services.document_service import DocumentService
from api.db.services.file2document_service import File2DocumentService
from api.db.services.file_service import FileService
from api.utils import validation_utils
from common import settings
from common.constants import TaskStatus
from api.utils.api_utils import get_error_data_result, server_error_response, get_parser_config
from api.utils.validation_utils import UpdateDocumentReq
from rag.nlp import rag_tokenizer, search


def update_document_name_only(document_id, req_doc_name):
    """
    仅更新文档名称，不做额外校验。

    :param document_id: 文档 ID
    :param req_doc_name: 请求里传入的新文档名
    :return: 成功时返回 `None`，失败时返回 JSON 错误结果
    """
    if not DocumentService.update_by_id(document_id, {"name": req_doc_name}):
        return get_error_data_result(message="Database error (Document rename)!")

    informs = File2DocumentService.get_by_document_id(document_id)
    if informs:
        e, file = FileService.get_by_id(informs[0].file_id)
        if e and file:
            FileService.update_by_id(file.id, {"name": req_doc_name})
    # 同步更新检索索引中的标题字段，避免名称改了但搜索结果仍是旧值。
    tenant_id = DocumentService.get_tenant_id(document_id)
    title_tks = rag_tokenizer.tokenize(req_doc_name)
    es_body = {
        "docnm_kwd": req_doc_name,
        "title_tks": title_tks,
        "title_sm_tks": rag_tokenizer.fine_grained_tokenize(title_tks),
    }
    ok, doc = DocumentService.get_by_id(document_id)
    if not ok:
        return get_error_data_result(message=f"Not able to find document by id:{document_id}")
    if settings.docStoreConn.index_exist(search.index_name(tenant_id), doc.kb_id):
        settings.docStoreConn.update(
            {"doc_id": document_id},
            es_body,
            search.index_name(tenant_id),
            doc.kb_id,
        )
    return None


def update_chunk_method(req, doc, tenant_id):
    """
    仅更新文档切块方式，不做额外校验。

    当切块方式变化时，会重置文档解析进度并清理旧切块；如果解析器没变但之前
    走的是 pipeline 流程，也会清空旧 pipeline，切回直接解析路径。

    Args:
        req: 包含 `chunk_method` 和 `parser_config` 的请求字典。
        doc: 数据库中的文档对象。
        tenant_id: 当前租户 ID，用于定位文档索引。

    Returns:
        成功时返回 `None`，失败时返回错误结果字典。
    """
    if doc.parser_id.lower() != req["chunk_method"].lower():
        # 切块方式变了，必须重置文档并触发重新解析。
        result = reset_document_for_reparse(doc, tenant_id, parser_id=req["chunk_method"], pipeline_id="")
        if result:
            return result
    elif doc.pipeline_id:
        # 显式指定 chunk_method 代表走直接解析器路径，即使方法名没变也要清空旧 pipeline。
        result = reset_document_for_reparse(doc, tenant_id, pipeline_id="")
        if result:
            return result
    if not req.get("parser_config"):
        req["parser_config"] = get_parser_config(req["chunk_method"], req.get("parser_config"))
        DocumentService.update_parser_config(doc.id, req["parser_config"])
    return None


def reset_document_for_reparse(doc, tenant_id, parser_id=None, pipeline_id=None):
    """
    重置文档状态，为重新解析做准备。

    这个函数会按需更新 `parser_id` / `pipeline_id`，清空解析进度、删除旧切块，
    并移除切块过程中生成的图片资源。

    Args:
        doc: 数据库中的文档对象。
        tenant_id: 当前租户 ID，用于定位文档索引。
        parser_id: 可选的新解析器 ID；为 `None` 时保留原值。
        pipeline_id: 可选的新 pipeline ID；为 `None` 时保留原值。

    Returns:
        成功时返回 `None`，失败时返回错误结果字典。
    """

    # 先构造需要回写到数据库的基础字段。
    update_fields = {
        "progress": 0,
        "progress_msg": "",
        "run": TaskStatus.UNSTART.value,
    }
    if parser_id is not None:
        update_fields["parser_id"] = parser_id
    if pipeline_id is not None:
        update_fields["pipeline_id"] = pipeline_id

    # 更新文档主记录。
    e = DocumentService.update_by_id(doc.id, update_fields)
    if not e:
        return get_error_data_result(message="Document not found!")

    # 删除索引数据前，先把文档统计量回滚。注意即使 token_num 为 0，也可能仍有
    # pipeline 编译结果，所以索引清理不能只靠计数器判断。
    if doc.token_num > 0:
        try:
            e = DocumentService.increment_chunk_num(
                doc.id,
                doc.kb_id,
                doc.token_num * -1,
                doc.chunk_num * -1,
                doc.process_duration * -1,
            )
        except LookupError:
            return get_error_data_result(message="Document not found!")
        if not e:
            return get_error_data_result(message="Document not found!")
    settings.docStoreConn.delete({"doc_id": doc.id}, search.index_name(tenant_id), doc.kb_id)

    # 清理切块附带生成的图片资源。
    try:
        DocumentService.delete_chunk_images(doc, tenant_id)
    except Exception as e:
        logging.error(f"error when delete chunk images:{e}")

    return None


def update_document_status_only(status: int, doc, kb):
    """
    仅更新文档启用状态，不做额外校验。

    除了更新数据库中的 `status`，还会同步更新索引里的可用标记。

    Args:
        status: 新状态值，`0` 表示禁用，`1` 表示启用。
        doc: 数据库中的文档对象。
        kb: 所属知识库对象。

    Returns:
        成功时返回 `None`，失败时返回错误结果字典。
    """
    if doc.status is None or (int(doc.status) != status):
        try:
            if not DocumentService.update_by_id(doc.id, {"status": str(status)}):
                return get_error_data_result(message="Database error (Document update)!")
            settings.docStoreConn.update(
                {"doc_id": doc.id, "must_not": {"exists": "compile_kwd"}},
                {"available_int": status},
                search.index_name(kb.tenant_id),
                doc.kb_id,
            )
        except Exception as e:
            return server_error_response(e)
    return None


def validate_document_update_fields(update_doc_req: UpdateDocumentReq, doc, req):
    """
    统一校验文档更新请求中的关键字段。

    会依次检查不可修改字段、文档名称冲突，以及切块方式是否合法。

    Args:
        update_doc_req: 已经过基础结构校验的请求对象。
        doc: 数据库中的文档对象。
        req: 原始请求字典。

    Returns:
        校验失败时返回 `(错误信息, 错误码)`，通过时返回 `(None, None)`。
    """
    # 先检查不允许修改的字段。
    error_msg, error_code = validation_utils.validate_immutable_fields(update_doc_req, doc)
    if error_msg:
        return error_msg, error_code

    # 如果请求里带了新名称，再检查名称是否合法且是否冲突。
    if "name" in req and req["name"] != doc.name:
        docs_from_name = DocumentService.query(name=req["name"], kb_id=doc.kb_id)
        error_msg, error_code = validation_utils.validate_document_name(req["name"], doc, docs_from_name)
        if error_msg:
            return error_msg, error_code

    # 如果显式修改切块方式，也要校验该方法是否可用。
    if "chunk_method" in req:
        error_msg, error_code = validation_utils.validate_chunk_method(doc, req["chunk_method"])
        if error_msg:
            return error_msg, error_code

    return None, None


def map_doc_keys(doc):
    """
    把文档字段名转换为外部 API 使用的格式。

    例如内部的 `chunk_num` 会映射成接口返回中的 `chunk_count`。

    Args:
        doc: 数据库中的文档对象。

    Returns:
        一个适合接口返回的字段字典。
    """
    renamed_doc = _process_key_mappings(doc)
    if "run" in renamed_doc.keys():
        renamed_doc = _process_run_mapping(renamed_doc, renamed_doc["run"])
    return renamed_doc


def map_doc_keys_with_run_status(doc, run_status):
    """
    映射文档字段，并显式指定返回中的运行状态。

    内部字段名会先转换成接口字段名，再把 `run` 映射成对外可读的状态值。

    Args:
        doc: 数据库中的文档对象，或已经转成字典的文档数据。
        run_status: 显式指定的运行状态值；若为空，会回落到默认未开始状态。

    Returns:
        一个适合接口返回的字段字典。
    """
    renamed_doc = _process_key_mappings(doc)
    renamed_doc = _process_run_mapping(renamed_doc, run_status)
    return renamed_doc


def _process_key_mappings(doc):
    """
    执行文档字段名的基础映射。

    这个函数只负责把内部命名改成外部接口命名，不处理运行状态。

    Args:
        doc: 数据库中的文档对象，或普通字典。

    Returns:
        映射后的字典。
    """
    key_mapping = {
        "chunk_num": "chunk_count",
        "kb_id": "dataset_id",
        "token_num": "token_count",
        "parser_id": "chunk_method",
    }

    # 同时兼容 ORM 对象和普通字典两种输入。
    items = doc.to_dict().items() if hasattr(doc, "to_dict") else doc.items()

    renamed_doc = {}
    for key, value in items:
        new_key = key_mapping.get(key, key)
        renamed_doc[new_key] = value
    return renamed_doc


def _process_run_mapping(doc, run_status):
    """
    把内部运行状态码转换成接口返回的文本状态。

    Args:
        doc: 数据库中的文档对象，或普通字典。
        run_status: 可选的运行状态值；若为空则默认映射成 `UNSTART`。

    Returns:
        填好 `run` 字段后的字典。
    """
    run_mapping = {
        "0": "UNSTART",
        "1": "RUNNING",
        "2": "CANCEL",
        "3": "DONE",
        "4": "FAIL",
    }

    # 没有合法状态值时，默认按“未开始”处理。
    if run_status is None or run_status not in run_mapping.keys():
        run_status = "0"

    doc["run"] = run_mapping[run_status]
    return doc
