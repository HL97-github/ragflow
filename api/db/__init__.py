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
api/db 包：共享枚举与常量（你可以把它理解成「数据库层用的字典表」）
================================================================================

【这个文件是干什么的？】
  定义整个后端常用的「字符串/数字常量」：用户角色、文件类型、画布类别、
  Pipeline 任务类型等。很多表字段、Service 判断都会 import 这里的枚举，
  避免魔法字符串散落各处。

【在 RAGFlow 中的位置】
  api/db/ 是数据访问层的根包。本文件是包入口，不创建数据库连接，
  只放与持久化无关、但被 db_models / services 共用的枚举值。

【主要被谁调用？】
  - api/db/db_models.py、api/db/services/*.py
  - api/apps 下各 Blueprint（上传、Pipeline、权限校验）
  - rag/svr/task_executor.py 等任务侧代码

【阅读建议】
  先扫一遍各个 StrEnum / IntEnum 的名字和成员值，再去看谁在 `from api.db import ...`。
  不需要按「程序启动顺序」读这个文件。
================================================================================
"""
from enum import IntEnum
from enum import StrEnum

from common.constants import PipelineTaskType


# ----- 租户成员角色 -----
class UserTenantRole(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    NORMAL = "normal"
    INVITE = "invite"


# ----- 知识库可见范围 -----
class TenantPermission(StrEnum):
    ME = "me"
    TEAM = "team"


# ----- 字段序列化方式 -----
class SerializedType(IntEnum):
    PICKLE = 1
    JSON = 2


# ----- 文件类型（业务分类，不是 MIME）-----
class FileType(StrEnum):
    PDF = "pdf"
    DOC = "doc"
    VISUAL = "visual"
    AURAL = "aural"
    VIRTUAL = "virtual"
    FOLDER = "folder"
    OTHER = "other"


# 合法文件类型集合，校验上传参数时用
VALID_FILE_TYPES = {FileType.PDF, FileType.DOC, FileType.VISUAL, FileType.AURAL, FileType.VIRTUAL, FileType.FOLDER, FileType.OTHER}


# ----- 连接器输入方式 -----
class InputType(StrEnum):
    LOAD_STATE = "load_state"  # e.g. loading a current full state or a save state, such as from a file
    POLL = "poll"  # e.g. calling an API to get all documents in the last hour
    EVENT = "event"  # e.g. registered an endpoint as a listener, and processing connector events
    SLIM_RETRIEVAL = "slim_retrieval"


# ----- Agent / 数据流画布类别 -----
class CanvasCategory(StrEnum):
    Agent = "agent_canvas"
    DataFlow = "dataflow_canvas"


VALID_PIPELINE_TASK_TYPES = {
    PipelineTaskType.PARSE,
    PipelineTaskType.DOWNLOAD,
    PipelineTaskType.RAPTOR,
    PipelineTaskType.GRAPH_RAG,
    PipelineTaskType.MINDMAP,
    PipelineTaskType.ARTIFACT,
    PipelineTaskType.SKILL,
}


# KB-level fan-out task types: their Task row uses GRAPH_RAPTOR_FAKE_DOC_ID as a
# sentinel doc_id, and ``task_executor.collect_task`` substitutes the first real
# doc_id from ``msg["doc_ids"]`` before re-running ``TaskService.get_task`` so
# the join through Document → Knowledgebase → Tenant resolves and tenant_id /
# kb_id / language are hydrated onto the task dict. Add new fan-out task types
# here or TaskContext will raise "Task must contain 'tenant_id'".
PIPELINE_SPECIAL_PROGRESS_FREEZE_TASK_TYPES = {
    PipelineTaskType.RAPTOR.lower(),
    PipelineTaskType.GRAPH_RAG.lower(),
    PipelineTaskType.MINDMAP.lower(),
    PipelineTaskType.ARTIFACT.lower(),
    PipelineTaskType.SKILL.lower(),
}


KNOWLEDGEBASE_FOLDER_NAME = ".knowledgebase"
SKILLS_FOLDER_NAME = "skills"
