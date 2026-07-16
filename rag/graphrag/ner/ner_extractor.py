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
  关键对象：关键对象通常包括 `ner_extractor` 模块中的类、函数与常量，它们共同完成当前文件承载的子流程。
  阅读提示：阅读时可先看模块公开入口，再顺着辅助函数向下追踪数据如何被整理、判断与写回。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  任务执行器、检索流程或上层 API/Agent 相关代码。
================================================================================
"""

import logging
from typing import Any, Dict, List, Optional

import spacy
from spacy import Language

from .dep_relation_extractor import DepRelationExtractor
from .types import Entity, ExtractionResult

# 语言到 spaCy 模型的映射
_MODEL_MAP = {
    "en": "en_core_web_sm",
    "zh": "zh_core_web_sm",
    "de": "de_core_news_sm",
    "fr": "fr_core_news_sm",
    "es": "es_core_news_sm",
    "pt": "pt_core_news_sm",
    "ja": "ja_core_news_sm",
}

# 需要从 NER 输出中过滤掉的 spaCy 标签
_SKIP_LABELS = {"ORDINAL", "CARDINAL"}

# 按置信层级划分的标签，用于 NER 置信度评分
_HIGH_CONF = {"PERSON", "ORG", "GPE", "LOC", "DATE"}
_MED_CONF = {"PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE", "NORP", "MONEY", "TIME", "PERCENT", "FAC", "QUANTITY"}


class NERExtractor:
    """封装 nerextractor 相关能力，作为当前模块的核心对象之一。"""

    # 模型缓存：语言到 `nlp` 的映射，按进程共享单例。
    _nlp_cache: Dict[str, Language] = {}

    def __init__(
        self,
        language: str = "en",
        spacy_model: Optional[str] = None,
        confidence_threshold: float = 0.3,
    ):
        """初始化 `NERExtractor` 实例，保存后续执行所需的配置、依赖与运行状态。"""
        if language not in _MODEL_MAP and spacy_model is None:
            language = "en"
        self.language = language
        self.model_name = spacy_model or _MODEL_MAP.get(language, "en_core_web_sm")
        self.confidence_threshold = confidence_threshold
        self._nlp: Optional[Language] = None

    # ------------------------------------------------------------------
    # 模型生命周期
    # ------------------------------------------------------------------

    def _ensure_model(self):
        """处理 `_ensure_model` 的内部逻辑，围绕 ensure、model 完成当前步骤需要的转换或编排。"""
        if self.model_name in self._nlp_cache:
            self._nlp = self._nlp_cache[self.model_name]
            return
        try:
            nlp = spacy.load(self.model_name)
            self._nlp_cache[self.model_name] = nlp
            self._nlp = nlp
        except Exception as e:
            logging.error("Failed to load spaCy model '%s': %s", self.model_name, e)
            raise

    # ------------------------------------------------------------------
    # 主抽取流程
    # ------------------------------------------------------------------

    def extract(
        self,
        text: str,
        extract_relations: bool = True,
        include_tokens: bool = True,
    ) -> ExtractionResult:
        """处理 `extract` 的内部逻辑，围绕 extract 完成当前步骤需要的转换或编排。"""

        # 1. 先执行一次 spaCy 前向处理
        self._ensure_model()
        doc = self._nlp(text)

        # 2. 从 NER 结果中抽取实体
        entities = self._extract_entities(doc)

        # 3. 构建带词性与依存信息的 token 列表
        tokens = self._build_tokens(doc) if include_tokens else []

        # 4. 利用依存分析抽取带类型的关系
        relations = []
        if extract_relations and len(entities) >= 2:
            dep_ext = DepRelationExtractor(
                language=self.language,
                confidence_threshold=self.confidence_threshold,
            )
            relations = dep_ext.extract(text, entities, doc=doc)

        # 5. 组装最终结果
        result = ExtractionResult(
            entities=entities,
            relations=relations,
            language=self.language,
        )
        result.metadata = {
            "model": self.model_name,
            "n_tokens": len(doc),
            "n_entities": len(entities),
            "n_relations": len([r for r in relations if r.predicate != "related_to"]),
        }
        if include_tokens:
            result.metadata["tokens"] = tokens

        return result

    def extract_batch(
        self,
        texts: List[str],
        extract_relations: bool = True,
        include_tokens: bool = False,
        batch_size: int = 32,
    ) -> List[ExtractionResult]:
        """抽取批次相关内容，服务当前模块的内部流程。"""
        self._ensure_model()
        results = []
        for doc in self._nlp.pipe(texts, batch_size=batch_size):
            entities = self._extract_entities(doc)
            tokens = self._build_tokens(doc) if include_tokens else []
            relations = []
            if extract_relations and len(entities) >= 2:
                dep_ext = DepRelationExtractor(
                    language=self.language,
                    confidence_threshold=self.confidence_threshold,
                )
                relations = dep_ext.extract(doc.text, entities, doc=doc)
            result = ExtractionResult(
                entities=entities,
                relations=relations,
                language=self.language,
            )
            if include_tokens:
                result.metadata = {"tokens": tokens}
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # 辅助函数
    # ------------------------------------------------------------------

    @staticmethod
    def _label_confidence(label: str) -> float:
        """处理 `_label_confidence` 的内部逻辑，围绕 label、confidence 完成当前步骤需要的转换或编排。"""
        if label in _HIGH_CONF:
            return 0.85
        if label in _MED_CONF:
            return 0.65
        return 0.50

    def _extract_entities(self, doc) -> List[Entity]:
        """抽取实体相关内容，服务当前模块的内部流程。"""
        entities = []
        seen = set()
        for ent in doc.ents:
            if ent.label_ in _SKIP_LABELS:
                continue
            confidence = self._label_confidence(ent.label_)
            if confidence < self.confidence_threshold:
                continue
            key = (ent.text.lower(), ent.start_char)
            if key in seen:
                continue
            seen.add(key)
            entities.append(
                Entity(
                    text=ent.text,
                    label=ent.label_,
                    start_char=ent.start_char,
                    end_char=ent.end_char,
                    confidence=confidence,
                    metadata={"source": "spacy"},
                )
            )
        return entities

    @staticmethod
    def _build_tokens(doc) -> List[Dict[str, Any]]:
        """构建tokens相关内容，服务当前模块的内部流程。"""
        return [
            {
                "text": t.text,
                "tag": t.tag_,
                "dep": t.dep_,
                "head": t.head.i,
                "index": i,
                "lemma": t.lemma_,
                "pos": t.pos_,
            }
            for i, t in enumerate(doc)
        ]

    @staticmethod
    def clear_cache():
        """处理 `clear_cache` 的内部逻辑，围绕 clear、缓存 完成当前步骤需要的转换或编排。"""
        NERExtractor._nlp_cache.clear()


# 为 `ExtractionResult` 打补丁以支持元数据。
