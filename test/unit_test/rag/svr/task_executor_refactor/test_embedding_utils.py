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

"""
模块概述：
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_embedding_utils.py` 的单元测试，围绕 `Embedding utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import numpy as np
from unittest.mock import patch
from rag.svr.task_executor_refactor.embedding_utils import EmbeddingUtils


class TestEmbeddingUtilsPrepareTexts:
    """归类 `TestEmbeddingUtilsPrepareTexts` 相关的测试场景，便于集中阅读断言意图。"""

    def test_prepare_texts_basic(self):
        """验证 `测试 prepare texts basic` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "Content1"},
            {"docnm_kwd": "Title2", "content_with_weight": "Content2"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert titles == ["Title1", "Title2"]
        assert contents == ["Content1", "Content2"]

    def test_prepare_texts_with_question_kwd(self):
        """验证 `测试 prepare texts with question kwd` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "question_kwd": ["Q1", "Q2"], "content_with_weight": "Content1"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert titles == ["Title1"]
        assert contents == ["Q1\nQ2"]

    def test_prepare_texts_with_empty_question_kwd(self):
        """验证 `测试 prepare texts with empty question kwd` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "question_kwd": [], "content_with_weight": "Content1"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert contents == ["Content1"]

    def test_prepare_texts_with_missing_question_kwd(self):
        """验证 `测试 prepare texts with missing question kwd` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "Content1"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert contents == ["Content1"]

    def test_prepare_texts_normalizes_table_html(self):
        """验证 `测试 prepare texts normalizes table html` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "<table><tr><td>Cell</td></tr></table>"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        # 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
        assert "<table>" not in contents[0]

    def test_prepare_texts_whitespace_only_becomes_none(self):
        """验证 `测试 prepare texts whitespace 仅 becomes none` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "content_with_weight": "   \n\n  "},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert contents == ["None"]

    def test_prepare_texts_default_title(self):
        """验证 `测试 prepare texts 默认 title` 场景的行为与断言结果保持一致。"""
        docs = [
            {"content_with_weight": "Content1"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs)
        assert titles == ["Title"]

    def test_prepare_texts_without_question_kwd(self):
        """验证 `测试 prepare texts 不依赖 question kwd` 场景的行为与断言结果保持一致。"""
        docs = [
            {"docnm_kwd": "Title1", "question_kwd": ["Q1"], "content_with_weight": "Content1"},
        ]
        titles, contents = EmbeddingUtils.prepare_texts_for_embedding(docs, use_question_kwd=False)
        assert contents == ["Content1"]


class TestEmbeddingUtilsPrepareDataflowTexts:
    """归类 `TestEmbeddingUtilsPrepareDataflowTexts` 相关的测试场景，便于集中阅读断言意图。"""

    def test_prepare_dataflow_texts_with_questions(self):
        """验证 `测试 prepare dataflow texts with questions` 场景的行为与断言结果保持一致。"""
        chunks = [
            {"questions": "Q1\nQ2"},
            {"questions": "Q3"},
        ]
        texts = EmbeddingUtils.prepare_texts_for_dataflow_embedding(chunks)
        assert texts == ["Q1\nQ2", "Q3"]

    def test_prepare_dataflow_texts_with_summary(self):
        """验证 `测试 prepare dataflow texts with summary` 场景的行为与断言结果保持一致。"""
        chunks = [
            {"summary": "Summary1"},
        ]
        texts = EmbeddingUtils.prepare_texts_for_dataflow_embedding(chunks)
        assert texts == ["Summary1"]

    def test_prepare_dataflow_texts_with_text(self):
        """验证 `测试 prepare dataflow texts with 文本` 场景的行为与断言结果保持一致。"""
        chunks = [
            {"text": "Text content"},
        ]
        texts = EmbeddingUtils.prepare_texts_for_dataflow_embedding(chunks)
        assert texts == ["Text content"]

    def test_prepare_dataflow_texts_priority(self):
        """验证 `测试 prepare dataflow texts priority` 场景的行为与断言结果保持一致。"""
        chunks = [
            {"questions": "Q", "summary": "S", "text": "T"},
        ]
        texts = EmbeddingUtils.prepare_texts_for_dataflow_embedding(chunks)
        assert texts == ["Q"]

        chunks = [
            {"summary": "S", "text": "T"},
        ]
        texts = EmbeddingUtils.prepare_texts_for_dataflow_embedding(chunks)
        assert texts == ["S"]


class TestEmbeddingUtilsTruncateTexts:
    """归类 `TestEmbeddingUtilsTruncateTexts` 相关的测试场景，便于集中阅读断言意图。"""

    @patch("rag.svr.task_executor_refactor.embedding_utils.truncate")
    def test_truncate_texts_calls_truncate(self, mock_truncate):
        """验证 `测试 truncate texts 调用次数 truncate` 场景的行为与断言结果保持一致。"""
        mock_truncate.return_value = "truncated"
        texts = ["long text 1", "long text 2"]
        max_length = 100

        _ = EmbeddingUtils.truncate_texts(texts, max_length)

        assert mock_truncate.call_count == 2
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        mock_truncate.assert_called_with("long text 2", 90)

    @patch("rag.svr.task_executor_refactor.embedding_utils.truncate")
    def test_truncate_texts_returns_list(self, mock_truncate):
        """验证 `测试 truncate texts 返回 列表` 场景的行为与断言结果保持一致。"""
        mock_truncate.return_value = "truncated"
        texts = ["text1", "text2", "text3"]
        result = EmbeddingUtils.truncate_texts(texts, 50)
        assert len(result) == 3


class TestEmbeddingUtilsStackVectors:
    """归类 `TestEmbeddingUtilsStackVectors` 相关的测试场景，便于集中阅读断言意图。"""

    def test_stack_vectors_with_multiple_batches(self):
        """验证 `测试 stack 向量 with multiple 分批` 场景的行为与断言结果保持一致。"""
        batch1 = np.array([[1.0, 2.0], [3.0, 4.0]])
        batch2 = np.array([[5.0, 6.0]])
        result = EmbeddingUtils.stack_vectors([batch1, batch2])
        expected = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.testing.assert_array_equal(result, expected)

    def test_stack_vectors_with_empty_batches(self):
        """验证 `测试 stack 向量 with empty 分批` 场景的行为与断言结果保持一致。"""
        result = EmbeddingUtils.stack_vectors([])
        assert result.size == 0

    def test_stack_vectors_with_single_batch(self):
        """验证 `测试 stack 向量 with 单个 批量` 场景的行为与断言结果保持一致。"""
        batch = np.array([[1.0, 2.0]])
        result = EmbeddingUtils.stack_vectors([batch])
        np.testing.assert_array_equal(result, batch)


class TestEmbeddingUtilsAttachVectors:
    """归类 `TestEmbeddingUtilsAttachVectors` 相关的测试场景，便于集中阅读断言意图。"""

    def test_attach_vectors_basic(self):
        """验证 `测试 attach 向量 basic` 场景的行为与断言结果保持一致。"""
        docs = [{"id": 1}, {"id": 2}]
        vectors = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        vector_size = EmbeddingUtils.attach_vectors(docs, vectors)

        assert vector_size == 3
        assert "q_3_vec" in docs[0]
        assert "q_3_vec" in docs[1]
        assert docs[0]["q_3_vec"] == [1.0, 2.0, 3.0]
        assert docs[1]["q_3_vec"] == [4.0, 5.0, 6.0]

    def test_attach_vectors_custom_key_template(self):
        """验证 `测试 attach 向量 custom key template` 场景的行为与断言结果保持一致。"""
        docs = [{"id": 1}]
        vectors = np.array([[1.0, 2.0]])

        EmbeddingUtils.attach_vectors(docs, vectors, vector_key_template="vec_%d")

        assert "vec_2" in docs[0]

    def test_attach_vectors_modifies_in_place(self):
        """验证 `测试 attach 向量 modifies 在 place` 场景的行为与断言结果保持一致。"""
        docs = [{"id": 1}]
        vectors = np.array([[1.0, 2.0]])
        original_id = id(docs)

        EmbeddingUtils.attach_vectors(docs, vectors)

        assert id(docs) == original_id


class TestEmbeddingUtilsCombineVectors:
    """归类 `TestEmbeddingUtilsCombineVectors` 相关的测试场景，便于集中阅读断言意图。"""

    def test_combine_vectors_with_title_and_content(self):
        """验证 `测试 combine 向量 with title 并且 content` 场景的行为与断言结果保持一致。"""
        title_vecs = np.array([[1.0, 2.0], [3.0, 4.0]])
        content_vecs = np.array([[5.0, 6.0], [7.0, 8.0]])

        result = EmbeddingUtils.combine_title_content_vectors(title_vecs, content_vecs, title_weight=0.3)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        expected = 0.3 * title_vecs + 0.7 * content_vecs
        np.testing.assert_array_almost_equal(result, expected)

    def test_combine_vectors_with_default_weight(self):
        """验证 `测试 combine 向量 with 默认 weight` 场景的行为与断言结果保持一致。"""
        title_vecs = np.array([[1.0, 2.0]])
        content_vecs = np.array([[5.0, 6.0]])

        result = EmbeddingUtils.combine_title_content_vectors(title_vecs, content_vecs)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        expected = 0.1 * title_vecs + 0.9 * content_vecs
        np.testing.assert_array_almost_equal(result, expected)

    def test_combine_vectors_with_none_title(self):
        """验证 `测试 combine 向量 with none title` 场景的行为与断言结果保持一致。"""
        content_vecs = np.array([[5.0, 6.0]])

        result = EmbeddingUtils.combine_title_content_vectors(None, content_vecs, title_weight=0.3)

        np.testing.assert_array_equal(result, content_vecs)

    def test_combine_vectors_with_mismatched_shapes(self):
        """验证 `测试 combine 向量 with mismatched 形状` 场景的行为与断言结果保持一致。"""
        title_vecs = np.array([[1.0, 2.0]])
        content_vecs = np.array([[5.0, 6.0], [7.0, 8.0]])

        result = EmbeddingUtils.combine_title_content_vectors(title_vecs, content_vecs, title_weight=0.3)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        np.testing.assert_array_equal(result, content_vecs)

    def test_combine_vectors_with_zero_weight(self):
        """验证 `测试 combine 向量 with zero weight` 场景的行为与断言结果保持一致。"""
        title_vecs = np.array([[1.0, 2.0]])
        content_vecs = np.array([[5.0, 6.0]])

        result = EmbeddingUtils.combine_title_content_vectors(title_vecs, content_vecs, title_weight=0)

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        expected = 0.1 * title_vecs + 0.9 * content_vecs
        np.testing.assert_array_almost_equal(result, expected)


class TestEmbeddingUtilsInternals:
    """归类 `TestEmbeddingUtilsInternals` 相关的测试场景，便于集中阅读断言意图。"""

    def test_extract_content_with_question_kwd(self):
        """验证 `测试 extract content with question kwd` 场景的行为与断言结果保持一致。"""
        doc = {"question_kwd": ["Q1", "Q2"], "content_with_weight": "Content"}
        result = EmbeddingUtils._extract_content(doc, use_question_kwd=True)
        assert result == "Q1\nQ2"

    def test_extract_content_without_question_kwd(self):
        """验证 `测试 extract content 不依赖 question kwd` 场景的行为与断言结果保持一致。"""
        doc = {"content_with_weight": "Content"}
        result = EmbeddingUtils._extract_content(doc, use_question_kwd=True)
        assert result == "Content"

    def test_extract_content_with_use_question_false(self):
        """验证 `测试 extract content with 使用 question false` 场景的行为与断言结果保持一致。"""
        doc = {"question_kwd": ["Q1"], "content_with_weight": "Content"}
        result = EmbeddingUtils._extract_content(doc, use_question_kwd=False)
        assert result == "Content"

    def test_normalize_table_html(self):
        """验证 `测试 normalize table html` 场景的行为与断言结果保持一致。"""
        html = "<table><tr><td>Cell</td></tr></table>"
        result = EmbeddingUtils._normalize_table_html(html)
        assert "<table>" not in result
        assert "<tr>" not in result
        assert "<td>" not in result

    def test_handle_whitespace(self):
        """验证 `测试 handle whitespace` 场景的行为与断言结果保持一致。"""
        assert EmbeddingUtils._handle_whitespace("   \n  ") == "None"
        assert EmbeddingUtils._handle_whitespace("  text  ") == "  text  "

    def test_handle_whitespace_with_empty_string(self):
        """验证 `测试 handle whitespace with empty 字符串` 场景的行为与断言结果保持一致。"""
        assert EmbeddingUtils._handle_whitespace("") == "None"


class TestEmbeddingUtilsConstants:
    """归类 `TestEmbeddingUtilsConstants` 相关的测试场景，便于集中阅读断言意图。"""

    def test_default_title_weight(self):
        """验证 `测试 默认 title weight` 场景的行为与断言结果保持一致。"""
        assert EmbeddingUtils.DEFAULT_TITLE_WEIGHT == 0.1

    def test_default_title_placeholder(self):
        """验证 `测试 默认 title placeholder` 场景的行为与断言结果保持一致。"""
        assert EmbeddingUtils.DEFAULT_TITLE_PLACEHOLDER == "Title"

    def test_content_placeholder_for_whitespace(self):
        """验证 `测试 content placeholder 用于 whitespace` 场景的行为与断言结果保持一致。"""
        assert EmbeddingUtils.CONTENT_PLACEHOLDER_FOR_WHITESPACE == "None"
