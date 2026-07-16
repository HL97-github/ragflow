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
功能概述：负责 GraphRAG 的 NER 抽取链路，围绕实体识别、依存关系…
================================================================================

【这个文件是干什么的？】
  功能概述：负责 GraphRAG 的 NER 抽取链路，围绕实体识别、依存关系解析与图谱节点构建提供实现。
  核心流程：主要流程通常包括语言模型或 spaCy 模型准备、实体抽取、关系抽取与结果整理。
  关键对象：关键对象通常包括 `types` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Entity:
    """封装 实体 相关能力，作为当前模块的核心对象之一。"""

    text: str
    label: str  # 说明：spaCy NER label: PERSON, ORG, GPE, ...
    start_char: int
    end_char: int
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    """封装 关系 相关能力，作为当前模块的核心对象之一。"""

    subject: Entity
    predicate: str  # 说明：relation type: "founded_by", "works_for", ...
    obj: Entity
    confidence: float = 1.0
    context: str = ""  # 说明：surrounding text
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractionResult:
    """封装 extraction、result 相关能力，作为当前模块的核心对象之一。"""

    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)
    language: str = "en"
    metadata: Dict[str, Any] = field(default_factory=dict)


SPACY_TO_APP_ENTITY_TYPE: Dict[str, str] = {
    "PERSON": "person",
    "ORG": "organization",
    "GPE": "geo",
    "LOC": "geo",
    "FAC": "geo",
    "EVENT": "event",
    "PRODUCT": "category",
    "WORK_OF_ART": "category",
    "LAW": "category",
    "LANGUAGE": "category",
    "NORP": "category",
    "MONEY": "category",
    "QUANTITY": "category",
    "TIME": "event",
    "DATE": "event",
    "PERCENT": "category",
    "CARDINAL": "category",
    "ORDINAL": "category",
}

SKIP_SPACY_LABELS = {"ORDINAL", "CARDINAL"}
