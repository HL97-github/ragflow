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
#  limitations under the License.
#
"""
================================================================================
画布模板类别规范化（api/db/template_utils.py）
================================================================================

【这个文件是干什么的？】
  Agent / DataFlow 模板 JSON 里历史上既有 `canvas_type`（单个）又有
  `canvas_types`（列表）。本模块把它们统一成：去空白、去重后的列表 +
  兼容字段 canvas_type（取列表第一项）。

【在 RAGFlow 中的位置】
  api/db 层的小工具，主要服务 init_data 导入模板、以及模板读写校验。

【主要被谁调用？】
  - api/db/init_data.py 的 add_graph_templates()
  - 相关单元测试 test/unit_test/api/db/test_template_utils.py

【阅读建议】
  从 normalize_canvas_template_categories 入口读，内部会调用 _collect_canvas_types。
================================================================================
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _collect_canvas_types(canvas_type: Any, canvas_types: Any) -> list[str]:
    """
    从旧字段 canvas_type 与新字段 canvas_types 收集类别字符串列表。

    返回前会 strip 空白、跳过非字符串、并按出现顺序去重。
    """
    categories: list[str] = []

    # 单个字符串形式（历史字段）
    if isinstance(canvas_type, str):
        category = canvas_type.strip()
        if category:
            categories.append(category)

    # 列表 / 单个 / None → 统一变成可迭代
    iterable_types: list[Any]
    if isinstance(canvas_types, list):
        iterable_types = canvas_types
    elif canvas_types is None:
        iterable_types = []
    else:
        iterable_types = [canvas_types]

    for item in iterable_types:
        if not isinstance(item, str):
            continue
        category = item.strip()
        if not category:
            continue
        categories.append(category)

    # 保序去重
    deduplicated: list[str] = []
    seen: set[str] = set()
    for category in categories:
        if category in seen:
            continue
        seen.add(category)
        deduplicated.append(category)

    return deduplicated


def normalize_canvas_template_categories(template: dict[str, Any]) -> dict[str, Any]:
    """
    规范化模板 dict 中的画布类别字段，返回新 dict（不修改入参引用内容以外的原对象）。

    写出规则：
      - canvas_types: 去重后的列表
      - canvas_type: 列表第一项，若空则为 None
    """
    normalized = dict(template)
    raw_canvas_type = normalized.get("canvas_type")
    raw_canvas_types = normalized.get("canvas_types")
    canvas_types = _collect_canvas_types(
        raw_canvas_type,
        raw_canvas_types,
    )
    normalized["canvas_types"] = canvas_types
    normalized["canvas_type"] = canvas_types[0] if canvas_types else None
    if raw_canvas_type != normalized["canvas_type"] or raw_canvas_types != normalized["canvas_types"]:
        logger.debug(
            "Normalized canvas categories for template_id=%s: canvas_type=%r -> %r, canvas_types=%r -> %r",
            normalized.get("id"),
            raw_canvas_type,
            normalized["canvas_type"],
            raw_canvas_types,
            normalized["canvas_types"],
        )
    return normalized
