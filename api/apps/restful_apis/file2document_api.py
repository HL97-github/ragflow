"""
================================================================================
File2Document（文件关联知识库）REST API
================================================================================

【这个文件是干什么的？】
  提供“把文件柜中的文件关联到知识库”这一组接口，让已有文件直接变成知识库文档，而不用重新上传一遍。

【在项目中的角色】
  - 连接文件管理与知识库文档管理两套模型。
  - 在关联过程中补建文档记录、文件到文档映射，以及必要的权限检查。

【几个初学者需要知道的概念】
  - File2Document：文件记录与知识库文档记录之间的映射表。
  - Replace / Add：替换已有关联，或在保留旧关联的基础上新增关联。
  - Folder Expand：如果传入的是文件夹，需要递归展开到最内层文件再逐个处理。

【谁调用它？】
  - 文件柜中“关联到知识库”的前端操作。
================================================================================
"""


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
#  limitations under the License
#

import asyncio
import logging
from pathlib import Path

from quart import request

from api.common.check_team_permission import check_file_team_permission, check_kb_team_permission
from api.db.services.file2document_service import File2DocumentService
from api.db.services.file_service import FileService

from api.apps import login_required, current_user
from api.db.services.knowledgebase_service import KnowledgebaseService
from api.utils.api_utils import get_data_error_result, get_json_result, get_request_json, server_error_response, validate_request
from common.constants import RetCode
from common.misc_utils import get_uuid
from api.db import FileType
from api.db.services.document_service import DocumentService

logger = logging.getLogger(__name__)


def _convert_files(file_ids, kb_ids, user_id, mode):
    """同步执行关联工作：补建缺失关联，或替换已有的关联。"""
    replace_existing = mode == "replace"
    for id in file_ids:
        e, file = FileService.get_by_id(id)
        if not e:
            continue

        existing_links = File2DocumentService.get_by_file_id(id)
        existing_kb_ids = set()
        if replace_existing:
            for inform in existing_links:
                doc_id = inform.document_id
                e, doc = DocumentService.get_by_id(doc_id)
                if e and doc:
                    tenant_id = DocumentService.get_tenant_id(doc_id)
                    if not tenant_id:
                        raise RuntimeError("Tenant not found!")
                    if not DocumentService.remove_document(doc, tenant_id):
                        raise RuntimeError("Database error (Document removal)!")
                File2DocumentService.delete_by_document_id(doc_id)
            if existing_links:
                File2DocumentService.delete_by_file_id(id)
        else:
            for inform in existing_links:
                e, doc = DocumentService.get_by_id(inform.document_id)
                if e and doc:
                    existing_kb_ids.add(doc.kb_id)

        for kb_id in kb_ids:
            if kb_id in existing_kb_ids:
                continue
            e, kb = KnowledgebaseService.get_by_id(kb_id)
            if not e:
                continue
            doc = DocumentService.insert(
                {
                    "id": get_uuid(),
                    "kb_id": kb.id,
                    "parser_id": FileService.get_parser(file.type, file.name, kb.parser_id),
                    "pipeline_id": kb.pipeline_id,
                    "parser_config": kb.parser_config,
                    "created_by": user_id,
                    "type": file.type,
                    "name": file.name,
                    "suffix": Path(file.name).suffix.lstrip("."),
                    "location": file.location,
                    "size": file.size,
                }
            )
            File2DocumentService.insert(
                {
                    "id": get_uuid(),
                    "file_id": id,
                    "document_id": doc.id,
                }
            )


@manager.route("/files/link-to-datasets", methods=["POST"])  # noqa: F821
@login_required
@validate_request("file_ids", "kb_ids")
async def convert():
    """转换相关数据。"""
    req = await get_request_json()
    kb_ids = req["kb_ids"]
    file_ids = req["file_ids"]
    mode = (request.args.get("mode", "replace") or "replace").lower()
    if mode not in {"replace", "add"}:
        return get_json_result(code=RetCode.ARGUMENT_ERROR, message="mode must be 'add' or 'replace'")

    try:
        files = FileService.get_by_ids(file_ids)
        files_set = {file.id: file for file in files}

        # 在正式开始前，先校验所有文件都存在
        for file_id in file_ids:
            if not files_set.get(file_id):
                logger.warning(
                    "user_id=%s resource_type=file resource_id=%s action=validate_file_lookup result=not_found file_ids=%s kb_ids=%s",
                    current_user.id,
                    file_id,
                    file_ids,
                    kb_ids,
                )
                return get_data_error_result(message="File not found!")

        # 在调度后台任务前，先校验所有知识库 ID 都存在
        kb_map = {}
        for kb_id in kb_ids:
            e, kb = KnowledgebaseService.get_by_id(kb_id)
            if not e:
                logger.warning(
                    "user_id=%s resource_type=dataset resource_id=%s action=validate_dataset_lookup result=not_found file_ids=%s kb_ids=%s",
                    current_user.id,
                    kb_id,
                    file_ids,
                    kb_ids,
                )
                return get_data_error_result(message="Can't find this dataset!")
            kb_map[kb_id] = kb

        # 如果传入的是文件夹，就递归展开成最内层文件 ID
        all_file_ids = []
        for file_id in file_ids:
            file = files_set[file_id]
            if file.type == FileType.FOLDER.value:
                all_file_ids.extend(FileService.get_all_innermost_file_ids(file_id, []))
            else:
                all_file_ids.append(file_id)

        user_id = current_user.id
        for file_id in all_file_ids:
            e, file = FileService.get_by_id(file_id)
            if not e or not file:
                logger.warning(
                    "user_id=%s resource_type=file resource_id=%s action=validate_expanded_file_lookup result=not_found file_ids=%s kb_ids=%s",
                    user_id,
                    file_id,
                    file_ids,
                    kb_ids,
                )
                return get_data_error_result(message="File not found!")
            if not check_file_team_permission(file, user_id):
                logger.warning(
                    "user_id=%s resource_type=file resource_id=%s action=authorize_file result=denied file_ids=%s kb_ids=%s",
                    user_id,
                    file_id,
                    file_ids,
                    kb_ids,
                )
                return get_data_error_result(message="No authorization.")

        for kb_id, kb in kb_map.items():
            if not check_kb_team_permission(kb, user_id):
                logger.warning(
                    "user_id=%s resource_type=dataset resource_id=%s action=authorize_dataset result=denied file_ids=%s kb_ids=%s",
                    user_id,
                    kb_id,
                    file_ids,
                    kb_ids,
                )
                return get_data_error_result(message="No authorization.")

        # 把阻塞型数据库操作放到线程里执行，避免卡住事件循环。
        # 对大文件夹来说，这样能在后台任务刚调度出去时尽快返回，
        # 从而降低 504 Gateway Timeout 的风险。
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, _convert_files, all_file_ids, kb_ids, user_id, mode)
        future.add_done_callback(lambda f: logging.error("_convert_files failed: %s", f.exception()) if f.exception() else None)
        logger.info(
            "user_id=%s resource_type=file_to_dataset_link resource_id=batch action=schedule_convert result=scheduled file_ids=%s kb_ids=%s",
            user_id,
            all_file_ids,
            kb_ids,
        )
        return get_json_result(data=True)
    except Exception as e:
        return server_error_response(e)
