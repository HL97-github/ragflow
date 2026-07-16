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


# ----- 租户成员角色 -----
class UserTenantRole(StrEnum):
    """用户在某个租户（团队）里的角色。"""

    OWNER = 'owner'    # 所有者：最高权限
    ADMIN = 'admin'    # 管理员
    NORMAL = 'normal'  # 普通成员
    INVITE = 'invite'  # 已邀请、尚未正式加入


# ----- 知识库可见范围 -----
class TenantPermission(StrEnum):
    """知识库等资源在租户内的共享策略。"""

    ME = 'me'      # 仅自己可见
    TEAM = 'team'  # 团队内共享


# ----- 字段序列化方式 -----
class SerializedType(IntEnum):
    """SerializedField 存进数据库时用的序列化格式。"""

    PICKLE = 1
    JSON = 2


# ----- 文件类型（业务分类，不是 MIME）-----
class FileType(StrEnum):
    """上传/文件树里用的文件大类。"""

    PDF = 'pdf'
    DOC = 'doc'
    VISUAL = 'visual'    # 图片类
    AURAL = 'aural'      # 音频类
    VIRTUAL = 'virtual'  # 虚拟文件（无真实磁盘对象）
    FOLDER = 'folder'
    OTHER = "other"

# 合法文件类型集合，校验上传参数时用
VALID_FILE_TYPES = {FileType.PDF, FileType.DOC, FileType.VISUAL, FileType.AURAL, FileType.VIRTUAL, FileType.FOLDER, FileType.OTHER}


# ----- 连接器输入方式 -----
class InputType(StrEnum):
    """外部数据源同步时「怎么拿数据」的模式。"""

    LOAD_STATE = "load_state"  # 一次性加载全量/保存点，如从文件读入
    POLL = "poll"  # 定时轮询 API，例如拉取过去一小时的文档
    EVENT = "event"  # 注册 Webhook 监听事件
    SLIM_RETRIEVAL = "slim_retrieval"


# ----- Agent / 数据流画布类别 -----
class CanvasCategory(StrEnum):
    """画布模板/实例的类别标签。"""

    Agent = "agent_canvas"        # Agent 工作流
    DataFlow = "dataflow_canvas"  # 数据处理流水线


# ----- Pipeline 后台任务类型 -----
class PipelineTaskType(StrEnum):
    """管道里可投递的任务类型名称（与前端展示文案对应）。"""

    PARSE = "Parse"
    DOWNLOAD = "Download"
    RAPTOR = "RAPTOR"
    GRAPH_RAG = "GraphRAG"
    MINDMAP = "Mindmap"


VALID_PIPELINE_TASK_TYPES = {PipelineTaskType.PARSE, PipelineTaskType.DOWNLOAD, PipelineTaskType.RAPTOR, PipelineTaskType.GRAPH_RAG, PipelineTaskType.MINDMAP}

# 这些任务进度更新时需要「冻结」特殊处理（名字小写后比较）
PIPELINE_SPECIAL_PROGRESS_FREEZE_TASK_TYPES = {PipelineTaskType.RAPTOR.lower(), PipelineTaskType.GRAPH_RAG.lower(), PipelineTaskType.MINDMAP.lower()}


# ----- 文件系统里的特殊文件夹名 -----
KNOWLEDGEBASE_FOLDER_NAME=".knowledgebase"  # 知识库在文件树中的根目录名
SKILLS_FOLDER_NAME="skills"                 # 技能相关文件夹名
