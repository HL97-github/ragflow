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

"""
================================================================================
模块概述：
================================================================================

【这个文件是干什么的？】
  模块概述：
  按标题层级组织树形 chunk 的实现。
  核心对象：
  定义流水线节点、参数模型或上下游数据结构，并协调组件间的数据传递。
  处理流程：
  通常先读取上游输出，再完成解析、切块、抽取或编排处理，最后写回统一结果。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  该文件位于 rag/flow 流水线层，本次仅补中文学习注释，不调整任何业务逻辑。
================================================================================
"""

from rag.flow.chunker.title_chunker.common import (
    BaseTitleChunker,
    resolve_target_level,
)


class _ChunkNode:
    """
    封装内部使用的 ChunkNode 数据结构或辅助逻辑。
    """
    def __init__(self, level, title_indexes=None, body_indexes=None):
        """
        初始化_ChunkNode并准备运行所需状态。
        """
        self.level = level
        self.title_indexes = title_indexes or []
        self.body_indexes = body_indexes or []
        self.children = []

    def add_child(self, child):
        """
        处理addchild。
        """
        self.children.append(child)

    def add_body_index(self, index):
        """
        处理add正文index。
        """
        self.body_indexes.append(index)

    def build_tree(self, indexed_lines, depth):
        """
        构建树。
        """
        stack = [self]
        for level, index in indexed_lines:
            if level > depth:
                stack[-1].add_body_index(index)
                continue

            while len(stack) > 1 and level <= stack[-1].level:
                stack.pop()

            node = _ChunkNode(level, title_indexes=[index])
            stack[-1].add_child(node)
            stack.append(node)

        return self

    def get_paths(self, depth, include_heading_content):
        """
        获取路径集。
        """
        chunk_paths = []
        self._dfs(chunk_paths, [], depth, include_heading_content)
        return chunk_paths

    def _dfs(self, chunk_paths, titles, depth, include_heading_content):
        """
        处理dfs。
        """
        if self.level == 0 and self.body_indexes:
            chunk_paths.append(titles + self.body_indexes)

        if include_heading_content:
            path_titles = titles + self.title_indexes if 1 <= self.level <= depth else titles

            if self.body_indexes and 1 <= self.level <= depth:
                chunk_paths.append(path_titles + self.body_indexes)
            elif not self.children and 1 <= self.level <= depth:
                chunk_paths.append(path_titles)
        else:
            path_titles = titles + self.title_indexes + self.body_indexes if 1 <= self.level <= depth else titles

            if not self.children and 1 <= self.level <= depth:
                chunk_paths.append(path_titles)

        for child in self.children:
            child._dfs(chunk_paths, path_titles, depth, include_heading_content)


class HierarchyTitleChunker(BaseTitleChunker):
    """
    封装 HierarchyTitleChunker 相关的处理逻辑。
    """
    start_message = "Start to merge hierarchically."

    def resolve_levels(self, line_records):
        """
        解析并确定levels。
        """
        return self.resolve_title_levels(line_records)

    def build_chunks(self, line_records, resolved):
        """
        构建分块集。
        """
        record_groups = []
        text_records = []
        text_levels = []

        def flush_text_records():
            """
            处理flush文本records。
            """
            if not text_records:
                return

            target_level = resolve_target_level(text_levels, self.param.hierarchy)
            if target_level is None:
                record_groups.append(text_records.copy())
            else:
                root = _ChunkNode(0)
                root.build_tree(list(zip(text_levels, range(len(text_records)))), target_level)
                record_groups.extend(
                    [text_records[index] for index in path]
                    for path in root.get_paths(
                        target_level,
                        self.param.include_heading_content,
                    )
                    if path
                )
            text_records.clear()
            text_levels.clear()

        for record, level in zip(line_records, resolved["levels"]):
            if record["doc_type_kwd"] == "text":
                text_records.append(record)
                text_levels.append(level)
                continue

            flush_text_records()
            record_groups.append([record])

        flush_text_records()
        return self.build_chunks_from_record_groups(record_groups)
