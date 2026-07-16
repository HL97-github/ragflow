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
定义文档资源对象，封装文档更新、下载、分块查询、分块新增和分块删除等操作
================================================================================

【这个文件是干什么的？】
    定义文档资源对象，封装文档更新、下载、分块查询、分块新增和分块删除等操作。

    提供 `Document` 类及其内部 `ParserConfig` 配置类型，并将接口响应转换为文档或分块对象。

【在项目中的角色】
  - 位于 SDK 资源层，负责把某一类后端 API 能力包装成 Python 对象。

【几个初学者需要知道的概念】
    通常由 `DataSet.upload_documents()` 或 `DataSet.list_documents()` 返回，再通过实例方法管理文档内容。

    文档下载接口可能返回二进制内容或错误 JSON，本模块会根据响应结构选择返回原始内容或抛出异常。

【谁调用它？】
  - 主要由 `RAGFlow` 或同层资源对象实例化，再返回给 SDK 调用方继续操作。
================================================================================
"""

import json

from .base import Base
from .chunk import Chunk


class Document(Base):
    """表示数据集中的一个文档资源。"""

    class ParserConfig(Base):
        """表示文档级别的解析器配置对象。"""

        def __init__(self, rag, res_dict):
            """初始化文档解析器配置对象。"""
            super().__init__(rag, res_dict)

    def __init__(self, rag, res_dict):
        """初始化文档对象并填充默认属性。"""
        self.id = ""
        self.name = ""
        self.thumbnail = None
        self.dataset_id = None
        self.chunk_method = "naive"
        self.parser_config = {"pages": [[1, 1000000]]}
        self.source_type = "local"
        self.type = ""
        self.created_by = ""
        self.size = 0
        self.token_count = 0
        self.chunk_count = 0
        self.progress = 0.0
        self.progress_msg = ""
        self.process_begin_at = None
        self.process_duration = 0.0
        self.run = "0"
        self.status = "1"
        self.meta_fields = {}
        for k in list(res_dict.keys()):
            if k not in self.__dict__:
                res_dict.pop(k)
        super().__init__(rag, res_dict)

    def update(self, update_message: dict):
        """更新当前文档的元信息或业务字段。"""
        if "meta_fields" in update_message:
            if not isinstance(update_message["meta_fields"], dict):
                raise Exception("meta_fields must be a dictionary")
        res = self.patch(f"/datasets/{self.dataset_id}/documents/{self.id}", update_message)
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res["message"])

        self._update_from_dict(self.rag, res.get("data", {}))
        return self

    def download(self):
        """下载当前文档的原始内容。"""
        res = self.get(f"/datasets/{self.dataset_id}/documents/{self.id}")
        error_keys = set(["code", "message"])
        try:
            response = res.json()
            actual_keys = set(response.keys())
            if actual_keys == error_keys:
                raise Exception(response.get("message"))
            else:
                return res.content
        except json.JSONDecodeError:
            return res.content

    def list_chunks(self, page=1, page_size=30, keywords="", id=""):
        """分页列出当前文档下的分块。"""
        data = {"keywords": keywords, "page": page, "page_size": page_size, "id": id}
        res = self.get(f"/datasets/{self.dataset_id}/documents/{self.id}/chunks", data)
        res = res.json()
        if res.get("code") == 0:
            chunks = []
            for data in res["data"].get("chunks"):
                chunk = Chunk(self.rag, data)
                chunks.append(chunk)
            return chunks
        raise Exception(res.get("message"))

    def add_chunk(self, content: str, important_keywords: list[str] = [], questions: list[str] = [], image_base64: str | None = None, *, tag_kwd: list[str] = []):
        """向当前文档手动新增一个分块。"""
        body = {"content": content, "important_keywords": important_keywords, "tag_kwd": tag_kwd, "questions": questions}
        if image_base64 is not None:
            body["image_base64"] = image_base64
        res = self.post(f"/datasets/{self.dataset_id}/documents/{self.id}/chunks", body)
        res = res.json()
        if res.get("code") == 0:
            return Chunk(self.rag, res["data"].get("chunk"))
        raise Exception(res.get("message"))

    def delete_chunks(self, ids: list[str] | None = None, delete_all: bool = False):
        """删除指定分块，或按标志删除当前文档下全部分块。"""
        res = self.rm(f"/datasets/{self.dataset_id}/documents/{self.id}/chunks", {"chunk_ids": ids, "delete_all": delete_all})
        res = res.json()
        if res.get("code") != 0:
            raise Exception(res.get("message"))
