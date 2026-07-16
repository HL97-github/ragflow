# -*- coding: utf-8 -*-
#
#  Copyright 2025 The InfiniFlow Authors. 保留所有权利。
#
#  本文件遵循 Apache License 2.0（以下简称“许可证”）。
#  除非遵守该许可证，否则你不得使用本文件。
#  你可以在下列地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，否则本软件
#  按“原样”基础分发，不附带任何保证，
#  无论明示还是默示，均不提供任何形式的担保或条件。
#  关于权限与限制的具体条款，请参见许可证正文。
#  本文件受该许可证约束。
#

"""
【这个文件是干什么的？】
这个文件实现 JSON 与 JSONL 解析器，负责读取结构化数据、判断输入格式，
并在尽量保留层级结构的前提下把大对象拆成更小文本块。
=====
【在项目中的角色】
它是 DeepDOC 在结构化文本数据场景下的切分器。
相比纯文本解析器，它更强调在分块过程中保留键路径与对象结构。
=====
【几个初学者需要知道的概念】
1. JSONL：每行一个 JSON 对象的文本格式。
2. max_chunk_size：单个分块允许的最大序列化长度。
3. convert_lists：把列表预处理成索引字典，以便沿用统一的递归切分逻辑。
4. nested path：嵌套字典中的键路径，用于在分块后尽量还原原始结构。
=====
【谁调用它？】
结构化数据入库流程，以及需要把 JSON/JSONL 数据变成可检索片段的上层逻辑会调用这里。
"""

# The following documents are mainly referenced, and only adaptation modifications have been made
# from https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/json.py

import json
from typing import Any

from rag.nlp import find_codec


class RAGFlowJsonParser:
    """
    做什么：JSON/JSONL 主解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __init__(self, max_chunk_size: int = 2000, min_chunk_size: int | None = None):
        """
        做什么：初始化 JSON 分块参数。
        关键参数：重点关注 `max_chunk_size`、`min_chunk_size`。
        返回：无，主要初始化实例状态。
        """
        super().__init__()
        self.max_chunk_size = max_chunk_size * 2
        self.min_chunk_size = min_chunk_size if min_chunk_size is not None else max(max_chunk_size - 200, 50)

    def __call__(self, binary):
        """
        做什么：解析输入二进制，并根据格式选择 JSON 或 JSONL 处理流程。
        关键参数：重点关注 `binary`。
        返回：解析或处理后的结果对象。
        """
        encoding = find_codec(binary)
        txt = binary.decode(encoding, errors="ignore")

        if self.is_jsonl_format(txt):
            sections = self._parse_jsonl(txt)
        else:
            sections = self._parse_json(txt)
        return sections

    @staticmethod
    def _json_size(data: dict) -> int:
        """
        做什么：计算 JSON 对象序列化后的字符长度。
        关键参数：重点关注 `data`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        return len(json.dumps(data, ensure_ascii=False))

    @staticmethod
    def _set_nested_dict(d: dict, path: list[str], value: Any) -> None:
        """
        做什么：按路径在嵌套字典中写入值。
        关键参数：重点关注 `d`、`path`、`value`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        for key in path[:-1]:
            d = d.setdefault(key, {})
        d[path[-1]] = value

    def _list_to_dict_preprocessing(self, data: Any) -> Any:
        """
        做什么：把列表递归转换成以索引为键的字典结构。
        关键参数：重点关注 `data`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        if isinstance(data, dict):
            # Process each key-value pair in the dictionary
            return {k: self._list_to_dict_preprocessing(v) for k, v in data.items()}
        elif isinstance(data, list):
            # Convert the list to a dictionary with index-based keys
            return {str(i): self._list_to_dict_preprocessing(item) for i, item in enumerate(data)}
        else:
            # Base case: the item is neither a dict nor a list, so return it unchanged
            return data

    def _json_split(
        self,
        data,
        current_path: list[str] | None,
        chunks: list[dict] | None,
    ) -> list[dict]:
        """
        做什么：递归切分 JSON，使每块尽量不超过目标大小。
        关键参数：重点关注 `data`、`current_path`、`chunks`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        current_path = current_path or []
        chunks = chunks or [{}]
        if isinstance(data, dict):
            for key, value in data.items():
                new_path = current_path + [key]
                chunk_size = self._json_size(chunks[-1])
                size = self._json_size({key: value})
                remaining = self.max_chunk_size - chunk_size

                if size < remaining:
                    # Add item to current chunk
                    self._set_nested_dict(chunks[-1], new_path, value)
                else:
                    if chunk_size >= self.min_chunk_size:
                        # Chunk is big enough, start a new chunk
                        chunks.append({})

                    # Iterate
                    self._json_split(value, new_path, chunks)
        else:
            # handle single item
            self._set_nested_dict(chunks[-1], current_path, data)
        return chunks

    def split_json(
        self,
        json_data,
        convert_lists: bool = False,
    ) -> list[dict]:
        """
        做什么：把 JSON 对象切成多个结构化分块。
        关键参数：重点关注 `json_data`、`convert_lists`。
        返回：解析或处理后的结果对象。
        """

        if convert_lists:
            preprocessed_data = self._list_to_dict_preprocessing(json_data)
            chunks = self._json_split(preprocessed_data, None, None)
        else:
            chunks = self._json_split(json_data, None, None)

        # Remove the last chunk if it's empty
        if not chunks[-1]:
            chunks.pop()
        return chunks

    def split_text(
        self,
        json_data: dict[str, Any],
        convert_lists: bool = False,
        ensure_ascii: bool = True,
    ) -> list[str]:
        """
        做什么：把结构化分块进一步序列化成字符串列表。
        关键参数：重点关注 `json_data`、`convert_lists`、`ensure_ascii`。
        返回：解析或处理后的结果对象。
        """

        chunks = self.split_json(json_data=json_data, convert_lists=convert_lists)

        # Convert to string
        return [json.dumps(chunk, ensure_ascii=ensure_ascii) for chunk in chunks]

    def _parse_json(self, content: str) -> list[str]:
        """
        做什么：解析普通 JSON 文本并输出分块结果。
        关键参数：重点关注 `content`。
        返回：提取、转换或整理后的结果。
        """
        sections = []
        try:
            json_data = json.loads(content)
            chunks = self.split_json(json_data, True)
            sections = [json.dumps(line, ensure_ascii=False) for line in chunks if line]
        except json.JSONDecodeError:
            pass
        return sections

    def _parse_jsonl(self, content: str) -> list[str]:
        """
        做什么：逐行解析 JSONL 文本并输出分块结果。
        关键参数：重点关注 `content`。
        返回：提取、转换或整理后的结果。
        """
        lines = content.strip().splitlines()
        all_chunks = []
        for line in lines:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                chunks = self.split_json(data, convert_lists=True)
                all_chunks.extend(json.dumps(chunk, ensure_ascii=False) for chunk in chunks if chunk)
            except json.JSONDecodeError:
                continue
        return all_chunks

    def is_jsonl_format(self, txt: str, sample_limit: int = 10, threshold: float = 0.8) -> bool:
        """
        做什么：判断输入文本是否更像 JSONL 格式。
        关键参数：重点关注 `txt`、`sample_limit`、`threshold`。
        返回：布尔值。
        """
        lines = [line.strip() for line in txt.strip().splitlines() if line.strip()]
        if not lines:
            return False

        try:
            json.loads(txt)
            return False
        except json.JSONDecodeError:
            pass

        sample_limit = min(len(lines), sample_limit)
        sample_lines = lines[:sample_limit]
        valid_lines = sum(1 for line in sample_lines if self._is_valid_json(line))

        if not valid_lines:
            return False

        return (valid_lines / len(sample_lines)) >= threshold

    def _is_valid_json(self, line: str) -> bool:
        """
        做什么：判断单行文本是否是合法 JSON。
        关键参数：重点关注 `line`。
        返回：布尔值。
        """
        try:
            json.loads(line)
            return True
        except json.JSONDecodeError:
            return False
