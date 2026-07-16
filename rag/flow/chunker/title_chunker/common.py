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
  标题切块器的公共参数与算法基类。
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

import random
import re
import sys
from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy

from deepdoc.parser.pdf_parser import RAGFlowPdfParser
from deepdoc.parser.utils import extract_pdf_outlines
from rag.flow.base import ProcessBase, ProcessParamBase
from rag.flow.parser.pdf_chunk_metadata import (
    PDF_POSITIONS_KEY,
    extract_pdf_positions,
    finalize_pdf_chunk,
    merge_pdf_positions,
    restore_pdf_text_previews,
)
from rag.nlp import not_bullet, not_title

BODY_LEVEL = sys.maxsize - 1


class TitleChunkerParam(ProcessParamBase):
    """
    定义 TitleChunkerParam 的参数集合与校验约束。
    """
    def __init__(self):
        """
        初始化TitleChunkerParam并准备运行所需状态。
        """
        super().__init__()
        self.levels = []
        self.hierarchy = None
        self.include_heading_content = False
        self.root_chunk_as_heading = False

    def check(self):
        """
        校验当前参数配置是否合法。
        """
        if self.method in {"hierarchy", "group"}:
            self.check_empty(self.levels, "Hierarchical setups.")
        if self.method == "hierarchy":
            self.check_empty(self.hierarchy, "Hierarchy number.")

    def get_input_form(self) -> dict[str, dict]:
        """
        返回当前组件的输入表单定义。
        """
        return {}


class BaseTitleChunker(ABC):
    """
    封装 BaseTitleChunker 相关的处理逻辑。
    """
    start_message = "Start to chunk by title."

    def __init__(self, process: ProcessBase, from_upstream):
        """
        初始化BaseTitleChunker并准备运行所需状态。
        """
        self.process = process
        self.param = process._param
        self.from_upstream = from_upstream

    async def invoke(self):
        """
        触发当前组件运行并写入输出。
        """
        self.process.set_output("output_format", "chunks")
        self.process.callback(random.randint(1, 5) / 100.0, self.start_message)
        line_records = self.extract_line_records()
        resolved = self.resolve_levels(line_records)
        chunks = self.build_chunks(line_records, resolved)
        await self.set_chunks(chunks)
        self.process.callback(1, "Done.")

    def extract_line_records(self):
        """
        提取records。
        """
        import logging

        logger = logging.getLogger(__name__)

        payload = None
        # 根据上游输出格式提取原始内容载荷
        if self.from_upstream.output_format == "markdown":
            payload = self.from_upstream.markdown_result or ""
        elif self.from_upstream.output_format == "text":
            payload = self.from_upstream.text_result or ""
        elif self.from_upstream.output_format == "html":
            payload = self.from_upstream.html_result or ""

        # 边界健壮性修复：显式区分 None 与空字符串 ""
        # 避免空载荷意外落入结构化 chunk 分支
        if payload is not None:
            lines = payload.split("\n")
            input_line_count = len(lines)

            # 按格式分支处理文本，尽量保留原始文档语义
            # 纯文本：执行完整空白清理并过滤无效空行
            if self.from_upstream.output_format == "text":
                clean_lines = [line.strip() for line in lines if line.strip()]
            # Markdown 与 HTML：保留原始缩进/空格，仅过滤纯空白行
            else:
                clean_lines = [line for line in lines if line.strip()]

            output_line_count = len(clean_lines)
            # 按项目规范补充生产可观测日志，并加入格式维度
            logger.info(f"payload filter: format={self.from_upstream.output_format} before={input_line_count} after={output_line_count}")

            return [{"text": line, "doc_type_kwd": "text", "img_id": None, "layout": "", PDF_POSITIONS_KEY: []} for line in clean_lines]
        items = self.from_upstream.chunks if self.from_upstream.output_format == "chunks" else self.from_upstream.json_result
        return [
            {
                "text": item.get("text") or "",
                "doc_type_kwd": str(item.get("doc_type_kwd") or "text"),
                "img_id": item.get("img_id"),
                "layout": "{} {}".format(item.get("layout_type", ""), item.get("layoutno", "")).strip(),
                PDF_POSITIONS_KEY: extract_pdf_positions(item),
            }
            for item in items or []
        ]

    def extract_outlines(self):
        """
        提取目录集。
        """
        file = self.from_upstream.file or {}
        source = file.get("blob") or file.get("binary") or file.get("path") or file.get("name")
        if not source:
            return []
        return extract_pdf_outlines(source)

    @staticmethod
    def match_regex_level(text, level_group):
        """
        处理match正则level。
        """
        stripped = text.strip()
        for level, pattern in enumerate(level_group, start=1):
            if re.match(pattern, stripped) and not not_bullet(stripped):
                return level
        return None

    @staticmethod
    def select_level_group(lines, raw_levels):
        """
        处理selectlevel分组。
        """
        if not raw_levels:
            return []

        # 在分配数字层级前先选定一组正则族，
        # 混用不同族的模式会让层级编号产生歧义，
        # 并破坏下游比较逻辑。
        hits = [0] * len(raw_levels)
        for i, group in enumerate(raw_levels):
            for sec in lines:
                sec = sec.strip()
                if not sec:
                    continue
                for pattern in group:
                    if re.match(pattern, sec) and not not_bullet(sec):
                        hits[i] += 1
                        break

        maximum = 0
        selected = -1
        for i, hit in enumerate(hits):
            if hit <= maximum:
                continue
            selected = i
            maximum = hit

        if selected < 0:
            return []
        return [pattern for pattern in raw_levels[selected] if pattern]

    @staticmethod
    def match_layout_level(text, layout, fallback_level):
        """
        处理matchlayoutlevel。
        """
        if re.search(r"(section|title|head)", layout, re.I) and not not_title(text.split("@")[0].strip()):
            return fallback_level
        return BODY_LEVEL

    @staticmethod
    def _outline_similarity(left, right):
        """
        处理目录similarity。
        """
        left_pairs = {left[i] + left[i + 1] for i in range(len(left) - 1)}
        right_pairs = {right[i] + right[i + 1] for i in range(min(len(left), len(right) - 1))}
        return len(left_pairs & right_pairs) / max(len(left_pairs), len(right_pairs), 1)

    def resolve_outline_levels(self, line_records):
        """
        解析并确定levels。
        """
        outlines = self.extract_outlines()
        if not line_records or len(outlines) / len(line_records) <= 0.03:
            return None

        max_level = max(level for _, level, _ in outlines) + 1
        levels = []
        for record in line_records:
            if record["doc_type_kwd"] != "text":
                levels.append(BODY_LEVEL)
                continue
            text = record["text"]
            for outline_text, level, _ in outlines:
                if self._outline_similarity(outline_text, text) > 0.8:
                    levels.append(level + 1)
                    break
            else:
                levels.append(BODY_LEVEL)

        return {
            "levels": levels,
            "most_level": max(1, max_level - 1),
            "source": "outline",
        }

    def resolve_frequency_levels(self, line_records):
        """
        解析并确定levels。
        """
        level_group = self.select_level_group(
            [record["text"] for record in line_records],
            self.param.levels,
        )
        fallback_level = len(level_group) + 1
        levels = []
        for record in line_records:
            if record["doc_type_kwd"] != "text":
                levels.append(BODY_LEVEL)
                continue
            level = self.match_regex_level(record["text"], level_group)
            if level is not None:
                levels.append(level)
                continue
            levels.append(
                self.match_layout_level(
                    record["text"],
                    record["layout"],
                    fallback_level,
                )
            )

        most_level = None
        for level, _ in Counter(levels).most_common():
            if level < BODY_LEVEL:
                most_level = level
                break

        return {
            "levels": levels,
            "most_level": most_level,
            "source": "frequency",
        }

    def resolve_title_levels(self, line_records):
        """
        解析并确定levels。
        """
        return self.resolve_outline_levels(line_records) or self.resolve_frequency_levels(line_records)

    def build_chunks_from_record_groups(self, record_groups):
        # 具体策略负责决定记录如何分组，而这个方法负责把每个分组实体化为
        # 输出 chunk 表示。对于 PDF 类输入，
        # chunk 的 box 由源位置合并得到，而文本载荷
        # 会在这里移除解析器标签后再归一化。
        """
        构建fromrecord分组集。
        """
        if self.from_upstream.output_format in ["markdown", "text", "html"]:
            chunks = [{"text": "".join(record["text"] + "\n" for record in records)} for records in record_groups if records]
        else:
            chunks = [
                (
                    {
                        "text": RAGFlowPdfParser.remove_tag("".join(record["text"] + "\n" for record in records)),
                        "doc_type_kwd": "text",
                        PDF_POSITIONS_KEY: merge_pdf_positions(records),
                    }
                    if records[0]["doc_type_kwd"] == "text"
                    else {
                        "text": records[0]["text"],
                        "doc_type_kwd": records[0]["doc_type_kwd"],
                        "img_id": records[0]["img_id"],
                        PDF_POSITIONS_KEY: records[0][PDF_POSITIONS_KEY],
                    }
                )
                for records in record_groups
                if records
            ]

        if self.param.root_chunk_as_heading and len(chunks) > 1:
            root_chunk = chunks[0]
            root_text = root_chunk.get("text", "")

            for ck in chunks[1:]:
                ck["text"] = root_text + "\n" + ck.get("text", "")

            return chunks[1:]

        return chunks

    async def set_chunks(self, chunks):
        """
        处理set分块集。
        """
        if self.from_upstream.output_format in ["markdown", "text", "html"]:
            self.process.set_output("chunks", chunks)
            return

        # 文本分组先于视觉增强执行，预览文本与最终
        # box 元数据也在这里根据合并后的 PDF 坐标推导。
        await restore_pdf_text_previews(chunks, self.from_upstream, self.process._canvas)
        self.process.set_output("chunks", [finalize_pdf_chunk(deepcopy(chunk)) for chunk in chunks])

    @abstractmethod
    def resolve_levels(self, line_records):
        """
        解析并确定levels。
        """
        raise NotImplementedError()

    @abstractmethod
    def build_chunks(self, line_records, resolved):
        """
        构建分块集。
        """
        raise NotImplementedError()


def resolve_target_level(levels, hierarchy):
    """
    解析并确定level。
    """
    title_levels = sorted({level for level in levels if 0 < level < BODY_LEVEL})
    if not title_levels:
        return None

    hierarchy_num = max(int(hierarchy), 1)
    return title_levels[min(hierarchy_num, len(title_levels)) - 1]
