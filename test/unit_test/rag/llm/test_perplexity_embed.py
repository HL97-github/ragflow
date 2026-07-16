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
模块概述：
本模块收集 `test/unit_test/rag/llm/test_perplexity_embed.py` 的单元测试，围绕 `perplexity embed` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import base64
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from rag.llm.embedding_model import PerplexityEmbed


def _make_b64_int8(values):
    """构造 `make b64 int8` 所需的测试数据或替身对象，便于复用场景搭建。"""
    arr = np.array(values, dtype=np.int8)
    return base64.b64encode(arr.tobytes()).decode()


def _mock_standard_response(embeddings_b64, total_tokens=10):
    """提供 `模拟 标准 响应` 的测试替身逻辑，减少外部依赖干扰。"""
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": i, "embedding": emb} for i, emb in enumerate(embeddings_b64)],
        "model": "pplx-embed-v1-0.6b",
        "usage": {"total_tokens": total_tokens},
    }


def _mock_contextualized_response(docs_embeddings_b64, total_tokens=20):
    """提供 `模拟 contextualized 响应` 的测试替身逻辑，减少外部依赖干扰。"""
    data = []
    for doc_idx, chunks in enumerate(docs_embeddings_b64):
        data.append(
            {
                "index": doc_idx,
                "data": [{"object": "embedding", "index": chunk_idx, "embedding": emb} for chunk_idx, emb in enumerate(chunks)],
            }
        )
    return {
        "object": "list",
        "data": data,
        "model": "pplx-embed-context-v1-0.6b",
        "usage": {"total_tokens": total_tokens},
    }


def _mock_http_response(json_response=None, status_code=200, text=""):
    """提供 `模拟 HTTP 响应` 的测试替身逻辑，减少外部依赖干扰。"""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.text = text
    if json_response is not None:
        mock_resp.json.return_value = json_response
    return mock_resp


class TestPerplexityEmbedInit:
    """归类 `TestPerplexityEmbedInit` 相关的测试场景，便于集中阅读断言意图。"""
    def test_default_base_url(self):
        """验证 `测试 默认 base url` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("test-key", "pplx-embed-v1-0.6b")
        assert embed.base_url == "https://api.perplexity.ai"
        assert embed.api_key == "test-key"
        assert embed.model_name == "pplx-embed-v1-0.6b"

    def test_custom_base_url(self):
        """验证 `测试 custom base url` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-v1-4b", base_url="https://custom.api.com/")
        assert embed.base_url == "https://custom.api.com"

    def test_empty_base_url_uses_default(self):
        """验证 `测试 empty base url 使用 默认` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b", base_url="")
        assert embed.base_url == "https://api.perplexity.ai"

    def test_auth_header(self):
        """验证 `测试 auth header` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("my-secret-key", "pplx-embed-v1-0.6b")
        assert embed.headers["Authorization"] == "Bearer my-secret-key"


class TestPerplexityEmbedModelDetection:
    """归类 `TestPerplexityEmbedModelDetection` 相关的测试场景，便于集中阅读断言意图。"""
    def test_standard_model_not_contextualized(self):
        """验证 `测试 标准 model 不 contextualized` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b")
        assert not embed._is_contextualized()

    def test_standard_4b_not_contextualized(self):
        """验证 `测试 标准 4b 不 contextualized` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-v1-4b")
        assert not embed._is_contextualized()

    def test_contextualized_0_6b(self):
        """验证 `测试 contextualized 0 6b` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-context-v1-0.6b")
        assert embed._is_contextualized()

    def test_contextualized_4b(self):
        """验证 `测试 contextualized 4b` 场景的行为与断言结果保持一致。"""
        embed = PerplexityEmbed("key", "pplx-embed-context-v1-4b")
        assert embed._is_contextualized()


class TestDecodeBase64Int8:
    """归类 `TestDecodeBase64Int8` 相关的测试场景，便于集中阅读断言意图。"""
    def test_basic_decode(self):
        """验证 `测试 basic decode` 场景的行为与断言结果保持一致。"""
        values = [-1, 0, 1, 127]
        b64 = _make_b64_int8(values)
        result = PerplexityEmbed._decode_base64_int8(b64)
        expected = np.array(values, dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_empty_decode(self):
        """验证 `测试 empty decode` 场景的行为与断言结果保持一致。"""
        b64 = base64.b64encode(b"").decode()
        result = PerplexityEmbed._decode_base64_int8(b64)
        assert len(result) == 0

    def test_full_range(self):
        """验证 `测试 full range` 场景的行为与断言结果保持一致。"""
        values = list(range(-128, 128))
        b64 = _make_b64_int8(values)
        result = PerplexityEmbed._decode_base64_int8(b64)
        expected = np.array(values, dtype=np.float32)
        np.testing.assert_array_equal(result, expected)

    def test_output_dtype_is_float32(self):
        """验证 `测试 output dtype 是 float32` 场景的行为与断言结果保持一致。"""
        b64 = _make_b64_int8([1, 2, 3])
        result = PerplexityEmbed._decode_base64_int8(b64)
        assert result.dtype == np.float32


class TestPerplexityEmbedStandardEncode:
    """归类 `TestPerplexityEmbedStandardEncode` 相关的测试场景，便于集中阅读断言意图。"""
    @patch("rag.llm.embedding_model.requests.post")
    def test_encode_single_text(self, mock_post):
        """验证 `测试 encode 单个 文本` 场景的行为与断言结果保持一致。"""
        emb_b64 = _make_b64_int8([10, 20, 30])
        mock_resp = _mock_http_response(_mock_standard_response([emb_b64], total_tokens=5))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b")
        result, tokens = embed.encode(["hello"])

        assert result.shape == (1, 3)
        np.testing.assert_array_equal(result[0], np.array([10, 20, 30], dtype=np.float32))
        assert tokens == 5
        mock_post.assert_called_once()
        call_url = mock_post.call_args[0][0]
        assert call_url == "https://api.perplexity.ai/v1/embeddings"

    @patch("rag.llm.embedding_model.requests.post")
    def test_encode_multiple_texts(self, mock_post):
        """验证 `测试 encode multiple texts` 场景的行为与断言结果保持一致。"""
        emb1 = _make_b64_int8([1, 2])
        emb2 = _make_b64_int8([3, 4])
        emb3 = _make_b64_int8([5, 6])
        mock_resp = _mock_http_response(_mock_standard_response([emb1, emb2, emb3], total_tokens=15))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b")
        result, tokens = embed.encode(["a", "b", "c"])

        assert result.shape == (3, 2)
        assert tokens == 15

    @patch("rag.llm.embedding_model.requests.post")
    def test_encode_sends_correct_payload(self, mock_post):
        """验证 `测试 encode sends correct 载荷` 场景的行为与断言结果保持一致。"""
        mock_resp = _mock_http_response(_mock_standard_response([_make_b64_int8([1])], total_tokens=1))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-v1-4b")
        embed.encode(["test text"])

        call_kwargs = mock_post.call_args
        payload = call_kwargs[1]["json"]
        assert payload["model"] == "pplx-embed-v1-4b"
        assert payload["input"] == ["test text"]
        assert payload["encoding_format"] == "base64_int8"

    @patch("rag.llm.embedding_model.requests.post")
    def test_encode_api_error_raises(self, mock_post):
        """验证 `测试 encode API 错误 raises` 场景的行为与断言结果保持一致。"""
        mock_resp = _mock_http_response(text="Internal Server Error")
        mock_resp.json.side_effect = Exception("Invalid JSON")
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b")
        with pytest.raises(Exception, match="Error"):
            embed.encode(["hello"])


class TestPerplexityEmbedContextualizedEncode:
    """归类 `TestPerplexityEmbedContextualizedEncode` 相关的测试场景，便于集中阅读断言意图。"""
    @patch("rag.llm.embedding_model.requests.post")
    def test_contextualized_encode(self, mock_post):
        """验证 `测试 contextualized encode` 场景的行为与断言结果保持一致。"""
        emb1 = _make_b64_int8([10, 20])
        emb2 = _make_b64_int8([30, 40])
        mock_resp = _mock_http_response(_mock_contextualized_response([[emb1], [emb2]], total_tokens=12))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-context-v1-0.6b")
        result, tokens = embed.encode(["chunk1", "chunk2"])

        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result[0], np.array([10, 20], dtype=np.float32))
        np.testing.assert_array_equal(result[1], np.array([30, 40], dtype=np.float32))
        assert tokens == 12

    @patch("rag.llm.embedding_model.requests.post")
    def test_contextualized_uses_correct_endpoint(self, mock_post):
        """验证 `测试 contextualized 使用 correct endpoint` 场景的行为与断言结果保持一致。"""
        mock_resp = _mock_http_response(_mock_contextualized_response([[_make_b64_int8([1])]], total_tokens=1))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-context-v1-4b")
        embed.encode(["chunk"])

        call_url = mock_post.call_args[0][0]
        assert call_url == "https://api.perplexity.ai/v1/contextualizedembeddings"

    @patch("rag.llm.embedding_model.requests.post")
    def test_contextualized_sends_nested_input(self, mock_post):
        """验证 `测试 contextualized sends nested 输入` 场景的行为与断言结果保持一致。"""
        mock_resp = _mock_http_response(_mock_contextualized_response([[_make_b64_int8([1])]], total_tokens=1))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-context-v1-0.6b")
        embed.encode(["text1"])

        payload = mock_post.call_args[1]["json"]
        assert payload["input"] == [["text1"]]
        assert payload["model"] == "pplx-embed-context-v1-0.6b"


class TestPerplexityEmbedEncodeQueries:
    """归类 `TestPerplexityEmbedEncodeQueries` 相关的测试场景，便于集中阅读断言意图。"""
    @patch("rag.llm.embedding_model.requests.post")
    def test_encode_queries_returns_single_vector(self, mock_post):
        """验证 `测试 encode 查询 返回 单个 vector` 场景的行为与断言结果保持一致。"""
        emb = _make_b64_int8([5, 10, 15, 20])
        mock_resp = _mock_http_response(_mock_standard_response([emb], total_tokens=3))
        mock_post.return_value = mock_resp

        embed = PerplexityEmbed("key", "pplx-embed-v1-0.6b")
        result, tokens = embed.encode_queries("search query")

        assert result.shape == (4,)
        np.testing.assert_array_equal(result, np.array([5, 10, 15, 20], dtype=np.float32))
        assert tokens == 3


class TestPerplexityEmbedFactoryRegistration:
    """归类 `TestPerplexityEmbedFactoryRegistration` 相关的测试场景，便于集中阅读断言意图。"""
    def test_factory_name(self):
        """验证 `测试 factory name` 场景的行为与断言结果保持一致。"""
        assert PerplexityEmbed._FACTORY_NAME == "Perplexity"

    def test_is_subclass_of_base(self):
        """验证 `测试 是 subclass 的 base` 场景的行为与断言结果保持一致。"""
        from rag.llm.embedding_model import Base

        assert issubclass(PerplexityEmbed, Base)
