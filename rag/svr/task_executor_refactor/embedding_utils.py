#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明重构版任务执行器中与 `embedding_utils` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`EmbeddingUtils`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.token_utils import truncate


class EmbeddingUtils:
    """
    概述：
        封装类 `EmbeddingUtils` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    DEFAULT_TITLE_WEIGHT = 0.1
    DEFAULT_TITLE_PLACEHOLDER = "Title"
    CONTENT_PLACEHOLDER_FOR_WHITESPACE = "None"

    @classmethod
    def prepare_texts_for_embedding(
        cls,
        docs: List[Dict[str, Any]],
        use_question_kwd: bool = True,
    ) -> Tuple[List[str], List[str]]:
        """
        概述：
            准备`EmbeddingUtils.prepare_texts_for_embedding`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `docs`：文档或文档分块集合。
        - `use_question_kwd`：参数 `use_question_kwd`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        titles = []
        contents = []
        for d in docs:
            title = d.get("docnm_kwd", cls.DEFAULT_TITLE_PLACEHOLDER)
            titles.append(title)

            content = cls._extract_content(d, use_question_kwd=use_question_kwd)
            content = cls._normalize_table_html(content)
            content = cls._handle_whitespace(content)

            contents.append(content)
        return titles, contents

    @classmethod
    def prepare_texts_for_dataflow_embedding(
        cls,
        chunks: List[Dict[str, Any]],
    ) -> List[str]:
        """
        概述：
            准备`EmbeddingUtils.prepare_texts_for_dataflow_embedding`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `chunks`：分块列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        texts = []
        for chunk in chunks:
            text = chunk.get("questions", chunk.get("summary", chunk.get("text", "")))
            texts.append(text)
        return texts

    @classmethod
    def truncate_texts(cls, texts: List[str], max_length: int) -> List[str]:
        """
        概述：
            执行`EmbeddingUtils.truncate_texts`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `texts`：参数 `texts`，含义以当前调用链约定为准。
        - `max_length`：参数 `max_length`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        safe_max_length = max_length - 10
        return [truncate(text, safe_max_length) for text in texts]

    @classmethod
    def stack_vectors(cls, vects_batches: List[np.ndarray]) -> np.ndarray:
        """
        概述：
            执行`EmbeddingUtils.stack_vectors`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `vects_batches`：参数 `vects_batches`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return np.vstack(vects_batches) if vects_batches else np.array([])

    @classmethod
    def attach_vectors(
        cls,
        docs: List[Dict[str, Any]],
        vectors: np.ndarray,
        vector_key_template: str = "q_%d_vec",
    ) -> int:
        """
        概述：
            执行`EmbeddingUtils.attach_vectors`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `docs`：文档或文档分块集合。
        - `vectors`：参数 `vectors`，含义以当前调用链约定为准。
        - `vector_key_template`：参数 `vector_key_template`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        vector_size = 0
        if len(vectors) != len(docs):
            raise ValueError(f"vectors/docs length mismatch: {len(vectors)} != {len(docs)}")
        for i, doc in enumerate(docs):
            vector = vectors[i].tolist()
            vector_size = len(vector)
            key = vector_key_template % vector_size
            doc[key] = vector
        return vector_size

    @classmethod
    def combine_title_content_vectors(
        cls,
        title_vecs: Optional[np.ndarray],
        content_vecs: np.ndarray,
        title_weight: Optional[float] = None,
    ) -> np.ndarray:
        """
        概述：
            执行`EmbeddingUtils.combine_title_content_vectors`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `title_vecs`：参数 `title_vecs`，含义以当前调用链约定为准。
        - `content_vecs`：参数 `content_vecs`，含义以当前调用链约定为准。
        - `title_weight`：参数 `title_weight`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if title_weight is None:
            title_weight = cls.DEFAULT_TITLE_WEIGHT
        if not title_weight:
            title_weight = cls.DEFAULT_TITLE_WEIGHT

        if title_vecs is not None and content_vecs.ndim == 2 and title_vecs.shape == content_vecs.shape:
            return title_weight * title_vecs + (1 - title_weight) * content_vecs
        return content_vecs

    @classmethod
    def _extract_content(
        cls,
        doc: Dict[str, Any],
        use_question_kwd: bool = True,
    ) -> str:
        """
        概述：
            执行`EmbeddingUtils._extract_content`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `doc`：单个文档或文档分块。
        - `use_question_kwd`：参数 `use_question_kwd`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if use_question_kwd:
            question_kwd = doc.get("question_kwd", [])
            if question_kwd:
                return "\n".join(question_kwd)
        return doc.get("content_with_weight", "")

    @classmethod
    def _normalize_table_html(cls, text: str) -> str:
        """
        概述：
            执行`EmbeddingUtils._normalize_table_html`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `text`：参数 `text`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        return re.sub(r"</?(table|td|caption|tr|th)( [^<>]{0,12})?>", " ", text)

    @classmethod
    def _handle_whitespace(cls, text: str) -> str:
        """
        概述：
            执行`EmbeddingUtils._handle_whitespace`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `text`：参数 `text`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if not text.strip():
            return cls.CONTENT_PLACEHOLDER_FOR_WHITESPACE
        return text
