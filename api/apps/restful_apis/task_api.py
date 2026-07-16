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
Task（后台任务）REST API
================================================================================

【这个文件是干什么的？】
  提供后台任务的停止与取消接口，主要用于终止文档解析、索引构建或其他异步工作。

【在项目中的角色】
  - 负责把“用户发起的停止任务请求”落到 Redis 取消标记与数据库任务状态上。
  - 让前端可以主动终止长时间运行的后台任务。

【几个初学者需要知道的概念】
  - Cancel Flag：写入 Redis 的取消标记，后台 worker 会据此尽快停下。
  - Task Progress：数据库中任务的进度和状态信息，UI 会读取它展示当前状态。
  - Document Run Status：某些任务归属于文档，取消时还需要同步更新文档状态。

【谁调用它？】
  - 文档解析、索引构建等任务列表页上的“停止/取消”操作。
================================================================================
"""

import logging
from datetime import datetime

from api.apps import login_required
from api.db.services.task_service import TaskService, CANVAS_DEBUG_DOC_ID, GRAPH_RAPTOR_FAKE_DOC_ID
from api.utils.api_utils import (
    get_json_result,
    get_request_json,
    validate_request,
)
from common.constants import RetCode, TaskStatus
from rag.utils.redis_conn import REDIS_CONN


# POST /api/v1/tasks/<task_id>/cancel - 取消指定后台任务
@manager.route("/tasks/<task_id>/cancel", methods=["POST"])  # noqa: F821
@login_required
async def cancel_task(task_id):
    """取消一个正在运行的后台任务。"""
    return await _cancel_task(task_id)


# PATCH /api/v1/tasks/<task_id> - 更新任务（目前仅支持 stop 动作）
@manager.route("/tasks/<task_id>", methods=["PATCH"])  # noqa: F821
@login_required
@validate_request("action")
async def patch_task(task_id):
    """部分更新任务。"""
    req = await get_request_json()
    action = req.get("action")

    if action != "stop":
        return get_json_result(
            code=RetCode.ARGUMENT_ERROR,
            message=f"Invalid action '{action}'. Only 'stop' is supported.",
        )

    return await _cancel_task(task_id)


async def _cancel_task(task_id):
    """
    写入 Redis 取消标记，并把任务进度更新为 -1（已取消）；如果任务关联了
    文档，还会把该文档的运行状态同步标记为 `CANCEL`。
    """
    try:
        REDIS_CONN.set(f"{task_id}-cancel", "x")
    except Exception as e:
        logging.exception("Failed to set cancel flag for task %s: %s", task_id, str(e))
        return get_json_result(
            code=RetCode.CONNECTION_ERROR,
            message="Failed to stop task",
        )

    exists, task = TaskService.get_by_id(task_id)
    if not exists:
        return get_json_result(data=True)

    # 追加一条取消说明，方便用户在 `progress_msg` 里看到是谁停掉了任务。
    try:
        cancel_msg = f"\n{datetime.now().strftime('%H:%M:%S')} Task stopped by user."
        # 只有任务仍处在非终态时，才把进度切到 -1，
        # 这里与 `TaskService.update_progress` 的语义保持一致。
        TaskService.model.update(
            progress_msg=TaskService.model.progress_msg + cancel_msg,
            progress=-1,
        ).where((TaskService.model.id == task_id) & (TaskService.model.progress >= 0) & (TaskService.model.progress < 1)).execute()
    except Exception as e:
        logging.warning("Failed to update task %s progress after cancellation: %s", task_id, str(e))

    # 如果该任务归属于某个文档，还要把文档的运行状态一起标成取消，
    # 这样前端界面才能正确显示。
    try:
        from api.db.services.document_service import DocumentService

        doc_id = task.doc_id
        if doc_id and doc_id not in (CANVAS_DEBUG_DOC_ID, GRAPH_RAPTOR_FAKE_DOC_ID):
            _, doc = DocumentService.get_by_id(doc_id)
            if doc and str(doc.run) in (TaskStatus.RUNNING.value, TaskStatus.SCHEDULE.value):
                cancel_doc_msg = f"\n{datetime.now().strftime('%H:%M:%S')} Task stopped by user."
                DocumentService.update_by_id(
                    doc_id,
                    {"run": TaskStatus.CANCEL.value, "progress": 0, "progress_msg": (doc.progress_msg or "") + cancel_doc_msg},
                )
                logging.debug("Appended cancellation marker to progress_msg on task cancel: task_id=%s doc_id=%s", task_id, doc_id)
    except Exception as e:
        logging.warning("Failed to update document run status for task %s: %s", task_id, str(e))

    logging.info(f"Cancel task succeeded: task_id={task_id} doc_id={task.doc_id}")
    return get_json_result(data=True)
