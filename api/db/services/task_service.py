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
解析任务服务（api/db/services/task_service.py）
================================================================================

【这个文件是干什么的？】
  Task 表（文档解析子任务）的 CRUD、进度更新、取消标记，
  以及把文档拆成多个 Task 写入 Redis 队列（queue_tasks / queue_dataflow）。

【在项目中的角色】
  api/db/services/；对接 Redis 队列与 task_executor 进程。

【几个初学者需要知道的概念】
  TaskService.get_task / update_progress 看状态机；queue_tasks 看如何分页拆任务。

【谁调用它？】
  - document_service（开始解析时入队）
  - task_executor（取任务、回写进度）
  - 取消解析相关 API
================================================================================
"""
import logging
import os
import random
import xxhash
from datetime import datetime

from api.db.db_utils import bulk_insert_into_db
from deepdoc.parser import PdfParser
from peewee import JOIN
from api.db.db_models import DB, File2Document, File
from api.db import FileType
from api.db.db_models import Task, Document, Knowledgebase, Tenant
from api.db.services.common_service import CommonService
from api.db.services.document_service import DocumentService
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, get_format_time
from common.constants import StatusEnum, TaskStatus, MAXIMUM_PAGE_NUMBER, MAXIMUM_TASK_PAGE_NUMBER
from deepdoc.parser.excel_parser import RAGFlowExcelParser
from rag.utils.redis_conn import REDIS_CONN
from common import settings
from rag.nlp import search

CANVAS_DEBUG_DOC_ID = "dataflow_x"
GRAPH_RAPTOR_FAKE_DOC_ID = "graph_raptor_x"
TASK_MAX_LOG_LENGTH = int(os.environ.get("TASK_MAX_LOG_LENGTH", 3000))  # TEXT MAX is 64 KiB bytes!
DOC_CHUNKING_COUNTER_TTL_SECONDS = 7 * 24 * 3600


def _doc_chunking_pending_key(doc_id: str) -> str:

    """处理文档chunkingpending密钥。"""
    return f"doc:chunking_pending:{doc_id}"


def _doc_chunking_aborted_key(doc_id: str) -> str:

    """处理文档chunkingaborted密钥。"""
    return f"doc:chunking_aborted:{doc_id}"


def _doc_chunking_done_key(task_id: str) -> str:

    """处理文档chunkingdone密钥。"""
    return f"doc:chunking_done:{task_id}"


def seed_doc_chunking_counter(doc_id: str, pending_count: int) -> bool:
    """处理seed文档chunkingcounter。"""
    if not doc_id or pending_count <= 0:
        return False
    try:
        REDIS_CONN.delete(_doc_chunking_aborted_key(doc_id))
        return REDIS_CONN.set(
            _doc_chunking_pending_key(doc_id),
            str(pending_count),
            exp=DOC_CHUNKING_COUNTER_TTL_SECONDS,
        )
    except Exception:
        logging.exception("Failed to seed chunking counter for doc %s", doc_id)
        return False


def clear_doc_chunking_counter(doc_id: str) -> None:
    """清理文档chunkingcounter。"""
    if not doc_id:
        return
    try:
        REDIS_CONN.delete(_doc_chunking_pending_key(doc_id))
    except Exception:
        logging.exception("Failed to clear chunking counter for doc %s", doc_id)


def abort_doc_chunking_counter(doc_id: str) -> None:
    """处理abort文档chunkingcounter。"""
    if not doc_id:
        return
    try:
        REDIS_CONN.delete(_doc_chunking_pending_key(doc_id))
        REDIS_CONN.set(
            _doc_chunking_aborted_key(doc_id),
            "1",
            exp=DOC_CHUNKING_COUNTER_TTL_SECONDS,
        )
    except Exception:
        logging.exception("Failed to abort chunking counter for doc %s", doc_id)


def is_doc_chunking_aborted(doc_id: str) -> bool:
    """判断是否满足文档chunkingaborted。"""
    if not doc_id:
        return False
    try:
        return bool(REDIS_CONN.get(_doc_chunking_aborted_key(doc_id)))
    except Exception:
        logging.exception("Failed to read chunking abort marker for doc %s", doc_id)
        return False


def credit_doc_chunking_task(doc_id: str, task_id: str) -> int | None:
    """处理credit文档chunking任务。"""
    if not doc_id or not task_id:
        return None
    try:
        first_credit = REDIS_CONN.set_if_absent(
            _doc_chunking_done_key(task_id),
            "1",
            exp=DOC_CHUNKING_COUNTER_TTL_SECONDS,
        )
        if not first_credit:
            return 1
        pending_key = _doc_chunking_pending_key(doc_id)
        if REDIS_CONN.get(pending_key) is None:
            return -1
        return REDIS_CONN.decrby(pending_key, 1)
    except Exception:
        logging.exception("Failed to credit chunking task %s for doc %s", task_id, doc_id)
        return None


def trim_header_by_lines(text: str, max_length) -> str:
    # 在保留换行的前提下，将头部文本裁剪到最大长度
    # 参数：
    #     text: 待裁剪文本
    #     max_length: 允许的最大长度
    # 返回：
    #     裁剪后的文本
    """处理trimheaderbylines。"""
    len_text = len(text)
    if len_text <= max_length:
        return text
    for i in range(len_text):
        if text[i] == "\n" and len_text - i <= max_length:
            return text[i + 1 :]
    return text


class TaskService(CommonService):
    """管理文档处理任务的服务类。

    该类继承 CommonService，为文档处理任务提供专门能力，
    包括任务创建、进度跟踪和分块管理。
    它负责处理多种文档类型（PDF、Excel 等）及其
    完整处理生命周期。

    该类实现了一个健壮的任务队列系统，带有重试机制与进度
    跟踪能力，同时支持同步和异步任务执行。

    属性：
        model: 用于数据库操作的 Task 模型类。
    """

    model = Task

    @classmethod
    @DB.connection_context()
    def get_task(cls, task_id, doc_ids=[]):
        """根据任务 ID 获取详细任务信息。

        该方法会拉取完整的任务详情，包括关联文档、
        数据集和租户信息，同时处理任务重试逻辑与
        进度更新。

        Args:
            task_id (str): 待获取任务的唯一标识。

        Returns:
            dict: 包含任务全部信息及相关元数据的详情字典。
                 如果任务不存在或已超过重试上限，则返回 None。
        """
        doc_id = cls.model.doc_id
        if doc_id == CANVAS_DEBUG_DOC_ID and doc_ids:
            doc_id = doc_ids[0]

        fields = [
            cls.model.id,
            cls.model.doc_id,
            cls.model.from_page,
            cls.model.to_page,
            cls.model.task_type,
            cls.model.retry_count,
            Document.kb_id,
            Document.parser_id,
            Document.parser_config,
            Document.name,
            Document.type,
            Document.location,
            Document.size,
            Knowledgebase.tenant_id,
            Knowledgebase.language,
            Knowledgebase.embd_id,
            Knowledgebase.tenant_embd_id,
            Knowledgebase.pagerank,
            Knowledgebase.parser_config.alias("kb_parser_config"),
            Tenant.img2txt_id,
            Tenant.asr_id,
            Tenant.llm_id,
            Tenant.tenant_llm_id,
            cls.model.update_time,
        ]
        docs = (
            cls.model.select(*fields)
            .join(Document, on=(doc_id == Document.id))
            .join(Knowledgebase, on=(Document.kb_id == Knowledgebase.id))
            .join(Tenant, on=(Knowledgebase.tenant_id == Tenant.id))
            .where(cls.model.id == task_id)
        )
        docs = list(docs.dicts())
        if not docs:
            return None
        doc = docs[0]

        msg = f"\n{datetime.now().strftime('%H:%M:%S')} Task has been received."
        prog = random.random() / 10.0
        if doc["retry_count"] >= 3:
            msg = "\nERROR: Task is abandoned after 3 times attempts."
            prog = -1

        cls.model.update(
            progress_msg=cls.model.progress_msg + msg,
            progress=prog,
            retry_count=doc["retry_count"] + 1,
        ).where(cls.model.id == doc["id"]).execute()

        if docs[0]["retry_count"] >= 3:
            abort_doc_chunking_counter(docs[0]["doc_id"])
            DocumentService.update_by_id(docs[0]["doc_id"], {"progress": -1, "run": TaskStatus.FAIL.value, "update_time": current_timestamp(), "update_date": get_format_time()})
            return None

        return doc

    @classmethod
    @DB.connection_context()
    def get_tasks(cls, doc_id: str):
        """获取与某个文档关联的全部任务。

        该方法获取指定文档的所有处理任务，按页码
        和创建时间排序，返回任务进度及 chunk 信息。

        Args:
            doc_id (str): 文档的唯一标识。

        Returns:
            list[dict]: 包含任务详情的字典列表。
                       若未找到任务则返回 None。
        """
        fields = [
            cls.model.id,
            cls.model.from_page,
            cls.model.progress,
            cls.model.digest,
            cls.model.chunk_ids,
        ]
        tasks = cls.model.select(*fields).order_by(cls.model.from_page.asc(), cls.model.create_time.desc()).where(cls.model.doc_id == doc_id)
        tasks = list(tasks.dicts())
        if not tasks:
            return None
        return tasks

    @classmethod
    @DB.connection_context()
    def get_tasks_progress_by_doc_ids(cls, doc_ids: list[str]):
        """获取与指定多个文档关联的全部任务。

        该方法获取给定文档 ID 列表对应的所有处理任务，按
        创建时间排序，并包含进度与 chunk 信息。

        Args:
            doc_ids (str): 文档唯一标识列表。

        Returns:
            list[dict]: 包含任务详情的字典列表。
                       若未找到任务则返回 None。
        """
        fields = [cls.model.id, cls.model.doc_id, cls.model.from_page, cls.model.progress, cls.model.progress_msg, cls.model.digest, cls.model.chunk_ids, cls.model.create_time]
        tasks = cls.model.select(*fields).order_by(cls.model.create_time.desc()).where(cls.model.doc_id.in_(doc_ids))
        tasks = list(tasks.dicts())
        if not tasks:
            return None
        return tasks

    @classmethod
    @DB.connection_context()
    def update_chunk_ids(cls, id: str, chunk_ids: str):
        """更新任务关联的 chunk ID。

        该方法更新任务的 chunk_ids 字段，该字段用于存储
        已处理文档分块的 ID，格式为空格分隔字符串。

        Args:
            id (str): 任务唯一标识。
            chunk_ids (str): 以空格分隔的 chunk 标识字符串。
        """
        cls.model.update(chunk_ids=chunk_ids).where(cls.model.id == id).execute()

    @classmethod
    @DB.connection_context()
    def get_ongoing_doc_name(cls):
        """Get names of documents that are currently being processed.

        该方法获取当前处于处理中状态的文档信息，
        包括其存储位置和关联 ID，并通过数据库锁保证
        访问任务信息时的线程安全。

        Returns:
            list[tuple]: 元组列表，每项包含 (parent_id/kb_id, location)
                        ，表示当前正在处理的文档；如果
                        没有文档在处理中，则返回空列表。
        """
        with DB.lock("get_task", -1):
            docs = (
                cls.model.select(*[Document.id, Document.kb_id, Document.location, File.parent_id])
                .join(Document, on=(cls.model.doc_id == Document.id))
                .join(
                    File2Document,
                    on=(File2Document.document_id == Document.id),
                    join_type=JOIN.LEFT_OUTER,
                )
                .join(
                    File,
                    on=(File2Document.file_id == File.id),
                    join_type=JOIN.LEFT_OUTER,
                )
                .where(
                    Document.status == StatusEnum.VALID.value,
                    Document.run == TaskStatus.RUNNING.value,
                    ~(Document.type == FileType.VIRTUAL.value),
                    cls.model.progress < 1,
                    cls.model.create_time >= current_timestamp() - 1000 * 600,
                )
            )
            docs = list(docs.dicts())
            if not docs:
                return []

            return list(
                set(
                    [
                        (
                            d["parent_id"] if d["parent_id"] else d["kb_id"],
                            d["location"],
                        )
                        for d in docs
                    ]
                )
            )

    @classmethod
    @DB.connection_context()
    def do_cancel(cls, id):
        """Check if a task should be cancelled based on its document status.

        该方法通过检查任务关联文档的状态，判断任务是否应被取消。
        如果文档被标记为取消，或进度为负，则任务应被取消。
        这是取消判断的依据。

        Args:
            id (str): The unique identifier of the task to check.

        Returns:
            bool: 若任务应取消则返回 True，否则返回 False。
        """
        task = cls.model.get_by_id(id)
        _, doc = DocumentService.get_by_id(task.doc_id)
        return doc.run == TaskStatus.CANCEL.value or doc.progress < 0

    @classmethod
    @DB.connection_context()
    def update_progress(cls, id, info):
        """更新任务的进度信息。

        该方法同时更新任务的进度消息和完成百分比。
        它会处理平台差异（macOS 与其他平台），并在必要时使用数据库锁
        来保证线程安全。

        更新规则：
            - progress_msg: 始终将新消息追加到旧消息后，并把结果裁剪到最多 3000 行。
            - progress: 仅在以下情况下更新：(a) 新进度 >= 1（允许从 -1 恢复），或
                        (b) 当前进度 != -1，且（新进度为 -1 或大于已有值）。

        Args:
            id (str): The unique identifier of the task to update.
            info (dict): 包含进度信息的字典，键包括：
                        - progress_msg (str, optional): 需要追加的进度消息
                        - progress (float, optional): 进度百分比（0.0 到 1.0）
        """
        task = cls.model.get_by_id(id)
        if not task:
            logging.warning("Update_progress error: task not found")
            return

        if os.environ.get("MACOS"):
            if info["progress_msg"]:
                progress_msg = trim_header_by_lines(task.progress_msg + "\n" + info["progress_msg"], TASK_MAX_LOG_LENGTH)
                cls.model.update(progress_msg=progress_msg).where(cls.model.id == id).execute()
            if "progress" in info:
                prog = info["progress"]
                cls.model.update(progress=prog).where((cls.model.id == id) & ((prog >= 1) | ((cls.model.progress != -1) & ((prog == -1) | (prog > cls.model.progress))))).execute()
        else:
            with DB.lock("update_progress", -1):
                if info["progress_msg"]:
                    progress_msg = trim_header_by_lines(task.progress_msg + "\n" + info["progress_msg"], TASK_MAX_LOG_LENGTH)
                    cls.model.update(progress_msg=progress_msg).where(cls.model.id == id).execute()
                if "progress" in info:
                    prog = info["progress"]
                    cls.model.update(progress=prog).where((cls.model.id == id) & ((prog >= 1) | ((cls.model.progress != -1) & ((prog == -1) | (prog > cls.model.progress))))).execute()

        begin_at = task.begin_at
        if begin_at is not None:
            process_duration = (datetime.now() - begin_at).total_seconds()
            cls.model.update(process_duration=process_duration).where(cls.model.id == id).execute()
        if info.get("progress") == -1:
            doc_info = {"progress": -1, "run": TaskStatus.FAIL.value, "update_time": current_timestamp(), "update_date": get_format_time()}
            if info.get("progress_msg"):
                doc_info["progress_msg"] = trim_header_by_lines((task.progress_msg or "") + "\n" + info["progress_msg"], TASK_MAX_LOG_LENGTH)
            DocumentService.model.update(doc_info).where(
                (DocumentService.model.id == task.doc_id) & ((DocumentService.model.run.is_null(True)) | (DocumentService.model.run != TaskStatus.CANCEL.value))
            ).execute()

    @classmethod
    @DB.connection_context()
    def delete_by_doc_ids(cls, doc_ids):
        """删除与文档关联的任务。"""
        return cls.model.delete().where(cls.model.doc_id.in_(doc_ids)).execute()


def queue_tasks(doc: dict, bucket: str, name: str, priority: int):
    """创建并入队文档处理任务。

    该函数根据文档类型和配置，为文档创建处理任务。
    它会针对不同文档类型（PDF、Excel 等）采用不同处理方式，并管理任务
    分块与配置；同时还会通过检查
    已完成任务来实现任务复用优化。

    Args:
        doc (dict): 包含元数据和配置的文档字典。
        bucket (str): 文档所在的存储 bucket 名称。
        name (str): 文档文件名。
        priority (int, optional): 入队优先级，默认 0。

    说明：
        - 对 PDF 文档，会按配置的页范围拆分任务
        - 对 Excel 文档，会按行范围拆分任务
        - 会计算任务摘要用于优化与复用
        - 若可用，会复用历史任务的 chunk
    """

    def new_task():
        """处理new任务。"""
        return {
            "id": get_uuid(),
            "doc_id": doc["id"],
            "progress": 0.0,
            "from_page": 0,
            "to_page": MAXIMUM_TASK_PAGE_NUMBER,
            "begin_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    parse_task_array = []

    if doc["type"] == FileType.PDF.value:
        file_bin = settings.STORAGE_IMPL.get(bucket, name)
        pages = PdfParser.total_page_number(doc["name"], file_bin)
        if pages is None:
            pages = 0
        page_size = doc["parser_config"].get("task_page_size") or 12
        if doc["parser_id"] == "paper":
            page_size = doc["parser_config"].get("task_page_size") or 22
        if doc["parser_id"] in ["one", "knowledge_graph"] or doc["parser_config"].get("toc_extraction", False):
            page_size = MAXIMUM_TASK_PAGE_NUMBER
        page_ranges = doc["parser_config"].get("pages") or [(1, MAXIMUM_PAGE_NUMBER)]
        for s, e in page_ranges:
            s -= 1
            s = max(0, s)
            e = min(e - 1, pages)
            for p in range(s, e, page_size):
                task = new_task()
                task["from_page"] = p
                task["to_page"] = min(p + page_size, e)
                parse_task_array.append(task)

    elif doc["parser_id"] == "table":
        file_bin = settings.STORAGE_IMPL.get(bucket, name)
        rn = RAGFlowExcelParser.row_number(doc["name"], file_bin)
        for i in range(0, rn, 3000):
            task = new_task()
            task["from_page"] = i
            task["to_page"] = min(i + 3000, rn)
            parse_task_array.append(task)
    else:
        parse_task_array.append(new_task())

    # 根据 parser_id 确定队列后缀（与 SAAS 版本第 444 行保持一致）
    suffix = "common" if doc["parser_id"] != "resume" else "resume"

    chunking_config = DocumentService.get_chunking_config(doc["id"])
    for task in parse_task_array:
        hasher = xxhash.xxh64()
        for field in sorted(chunking_config.keys()):
            if field == "parser_config":
                for k in ["raptor", "graphrag"]:
                    if k in chunking_config[field]:
                        del chunking_config[field][k]
            hasher.update(str(chunking_config[field]).encode("utf-8"))
        for field in ["doc_id", "from_page", "to_page"]:
            hasher.update(str(task.get(field, "")).encode("utf-8"))
        task_digest = hasher.hexdigest()
        task["digest"] = task_digest
        task["progress"] = 0.0
        task["priority"] = priority

    prev_tasks = TaskService.get_tasks(doc["id"])
    ck_num = 0
    if prev_tasks:
        for task in parse_task_array:
            ck_num += reuse_prev_task_chunks(task, prev_tasks, chunking_config)
        TaskService.filter_delete([Task.doc_id == doc["id"]])
        pre_chunk_ids = []
        for pre_task in prev_tasks:
            if pre_task["chunk_ids"]:
                pre_chunk_ids.extend(pre_task["chunk_ids"].split())
        if pre_chunk_ids:
            settings.docStoreConn.delete({"id": pre_chunk_ids}, search.index_name(chunking_config["tenant_id"]), chunking_config["kb_id"])
    DocumentService.update_by_id(doc["id"], {"chunk_num": ck_num})

    bulk_insert_into_db(Task, parse_task_array, True)
    DocumentService.begin2parse(doc["id"])

    unfinished_task_array = [task for task in parse_task_array if task["progress"] < 1.0]
    chunking_n = sum(1 for task in unfinished_task_array if not task.get("task_type"))
    if chunking_n > 0:
        assert seed_doc_chunking_counter(doc["id"], chunking_n), "Can't access Redis. Please check the Redis' status."
    try:
        for unfinished_task in unfinished_task_array:
            assert REDIS_CONN.queue_product(settings.get_svr_queue_name(priority, suffix), message=unfinished_task), "Can't access Redis. Please check the Redis' status."
    except Exception:
        abort_doc_chunking_counter(doc["id"])
        raise


def reuse_prev_task_chunks(task: dict, prev_tasks: list[dict], chunking_config: dict):
    """尝试复用历史任务的 chunk，以提升效率。

    该函数会检查先前已完成任务的 chunk 是否可被当前任务复用，
    这样可以显著提高处理效率。它会根据
    页范围和配置摘要来匹配任务。

    Args:
        task (dict): 当前任务字典，可能会为其复用 chunk。
        prev_tasks (list[dict]): 用于检查复用的历史任务字典列表。
        chunking_config (dict): chunk 处理的配置字典。

    Returns:
        int: 成功复用的 chunk 数；若无法复用则返回 0。

    说明：
        只有满足以下条件时，chunk 才能被复用：
        - 存在页范围和配置摘要都匹配的历史任务
        - 历史任务已成功完成（progress = 1.0）
        - 历史任务包含有效的 chunk ID
    """
    idx = 0
    while idx < len(prev_tasks):
        prev_task = prev_tasks[idx]
        if prev_task.get("from_page", 0) == task.get("from_page", 0) and prev_task.get("digest", 0) == task.get("digest", ""):
            break
        idx += 1

    if idx >= len(prev_tasks):
        return 0
    prev_task = prev_tasks[idx]
    if prev_task["progress"] < 1.0 or not prev_task["chunk_ids"]:
        return 0
    task["chunk_ids"] = prev_task["chunk_ids"]
    task["progress"] = 1.0
    if (
        "from_page" in task
        and "to_page" in task
        and (int(task["to_page"]) - int(task["from_page"]) >= 10**6 or (int(task["from_page"]) == MAXIMUM_TASK_PAGE_NUMBER and int(task["to_page"]) == MAXIMUM_TASK_PAGE_NUMBER))
    ):
        task["progress_msg"] = f"Page({task['from_page']}~{task['to_page']}): "
    else:
        task["progress_msg"] = ""
    task["progress_msg"] = " ".join([datetime.now().strftime("%H:%M:%S"), task["progress_msg"], "Reused previous task's chunks."])
    prev_task["chunk_ids"] = ""

    return len(task["chunk_ids"].split())


def cancel_all_task_of(doc_id):
    """处理cancelall任务of。"""
    abort_doc_chunking_counter(doc_id)
    for t in TaskService.query(doc_id=doc_id):
        try:
            REDIS_CONN.set(f"{t.id}-cancel", "x")
        except Exception as e:
            logging.exception(e)


def has_canceled(task_id):
    """判断是否满足canceled。"""
    try:
        if REDIS_CONN.get(f"{task_id}-cancel"):
            logging.info(f"Task: {task_id} has been canceled")
            return True
    except Exception as e:
        logging.exception(e)
    return False


def queue_dataflow(tenant_id: str, flow_id: str, task_id: str, doc_id: str = CANVAS_DEBUG_DOC_ID, file: dict = None, priority: int = 0, rerun: bool = False) -> tuple[bool, str]:

    """为 DataFlow 画布投递执行任务到 Redis；返回 (成功?, 错误信息)。"""
    task = dict(
        id=task_id,
        doc_id=doc_id,
        from_page=0,
        to_page=MAXIMUM_TASK_PAGE_NUMBER,
        task_type="dataflow" if not rerun else "dataflow_rerun",
        priority=priority,
        begin_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    if doc_id not in [CANVAS_DEBUG_DOC_ID, GRAPH_RAPTOR_FAKE_DOC_ID]:
        TaskService.model.delete().where(TaskService.model.doc_id == doc_id).execute()
        DocumentService.begin2parse(doc_id)
    bulk_insert_into_db(model=Task, data_source=[task], replace_on_conflict=True)

    task["kb_id"] = DocumentService.get_knowledgebase_id(doc_id)
    task["tenant_id"] = tenant_id
    task["dataflow_id"] = flow_id
    task["file"] = file

    if not REDIS_CONN.queue_product(settings.get_svr_queue_name(priority, "common"), message=task):
        return False, "Can't access Redis. Please check the Redis' status."

    return True, ""
