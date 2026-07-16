#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
定义知识分块资源对象及其更新异常类型，用于封装检索结果和分块维护操作
================================================================================

【这个文件是干什么的？】
    定义知识分块资源对象及其更新异常类型，用于封装检索结果和分块维护操作。

    提供 `ChunkUpdateError` 异常类与 `Chunk` 资源类，支持字段映射、更新请求与检索结果属性访问。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    `Chunk` 对象通常由文档分块接口或检索接口返回，调用方可直接读取属性或执行更新操作。

    分块更新失败时会抛出 `ChunkUpdateError`，其中保留服务端返回的错误码、消息和附加细节。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

from .base import Base


class ChunkUpdateError(Exception):
    """表示分块更新请求失败的异常。"""

    def __init__(self, code=None, message=None, details=None):
        """初始化分块更新异常并保存服务端错误信息。"""
        self.code = code
        self.message = message
        self.details = details
        super().__init__(message)


class Chunk(Base):
    """表示文档中的一个知识分块。"""

    def __init__(self, rag, res_dict):
        """初始化分块对象并填充默认属性。"""
        self.id = ""
        self.content = ""
        self.important_keywords = []
        self.tag_kwd = []
        self.questions = []
        self.create_time = ""
        self.create_timestamp = 0.0
        self.dataset_id = None
        self.document_name = ""
        self.document_keyword = ""
        self.document_id = ""
        self.available = True
        # 检索结果会额外携带以下相似度与位置信息。
        self.similarity = 0.0
        self.vector_similarity = 0.0
        self.term_similarity = 0.0
        self.positions = []
        self.doc_type = ""
        for k in list(res_dict.keys()):
            if k not in self.__dict__:
                res_dict.pop(k)
        super().__init__(rag, res_dict)

        # 为兼容旧字段名，在缺少 `document_name` 时回退到 `document_keyword`。
        if not self.document_name:
            self.document_name = self.document_keyword

    def update(self, update_message: dict):
        """更新当前分块内容或其他可编辑字段。"""
        res = self.patch(f"/datasets/{self.dataset_id}/documents/{self.document_id}/chunks/{self.id}", update_message)
        res = res.json()
        if res.get("code") != 0:
            raise ChunkUpdateError(code=res.get("code"), message=res.get("message"), details=res.get("details"))
