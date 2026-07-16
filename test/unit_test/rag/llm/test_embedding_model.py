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
本模块收集 `test/unit_test/rag/llm/test_embedding_model.py` 的单元测试，围绕 `Embedding model` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag.llm.embedding_model import (
    DEFAULT_MAX_TOKENS,
    BedrockEmbed,
    EmbeddingError,
    LocalAIEmbed,
    MistralEmbed,
    NvidiaEmbed,
    OllamaEmbed,
    OpenAIEmbed,
    ZhipuEmbed,
)
from common.exceptions import ModelException
from common.token_utils import num_tokens_from_string


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
class _OpenAIResp:
    """定义 `OpenAIResp` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, vectors, total_tokens=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.data = [SimpleNamespace(embedding=list(v)) for v in vectors]
        if total_tokens is not None:
            self.usage = SimpleNamespace(total_tokens=total_tokens)


def _openai_create(total_tokens=None, dim=3):
    """执行 `OpenAI 创建` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""

    def _create(input, model, **kwargs):
        """构造 `创建` 所需的测试数据或替身对象，便于复用场景搭建。"""
        return _OpenAIResp([[float(i)] * dim for i in range(len(input))], total_tokens=total_tokens)

    return _create


def _make_openai(cls=OpenAIEmbed, total_tokens=None):
    """构造 `make OpenAI` 所需的测试数据或替身对象，便于复用场景搭建。"""
    embed = cls("key", "text-embedding-3-small", base_url="https://example.invalid/v1")
    embed.client = MagicMock()
    embed.client.embeddings.create = MagicMock(side_effect=_openai_create(total_tokens=total_tokens))
    return embed


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
class _BadRespWithText:
    """定义 `BadRespWithText` 相关的测试辅助类型，服务当前单元测试。"""

    text = "Internal Server Error"

    @property
    def data(self):
        """执行 `数据` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise ValueError("malformed response payload")


class _BadRespNoText:
    """定义 `BadRespNoText` 相关的测试辅助类型，服务当前单元测试。"""
    @property
    def data(self):
        """执行 `数据` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise ValueError("malformed response payload")


@pytest.mark.p1
class TestDeterministicErrors:
    """归类 `TestDeterministicErrors` 相关的测试场景，便于集中阅读断言意图。"""
    def test_api_error_raises_embedding_error(self):
        """验证 `测试 API 错误 raises Embedding 错误` 场景的行为与断言结果保持一致。"""
        embed = _make_openai()
        embed.client.embeddings.create = MagicMock(side_effect=RuntimeError("503 upstream down"))
        with pytest.raises(EmbeddingError) as exc:
            embed.encode(["hello"])
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert "503 upstream down" in str(exc.value)
        assert "Error" in str(exc.value)
        assert "OpenAIEmbed" in str(exc.value)

    def test_same_exception_type_with_and_without_text_attr(self):
        """验证 `测试 相同 exception 类型 with 并且 不依赖 文本 attr` 场景的行为与断言结果保持一致。"""
        with_text = _make_openai()
        with_text.client.embeddings.create = MagicMock(return_value=_BadRespWithText())
        without_text = _make_openai()
        without_text.client.embeddings.create = MagicMock(return_value=_BadRespNoText())

        with pytest.raises(EmbeddingError) as e1:
            with_text.encode(["x"])
        with pytest.raises(EmbeddingError) as e2:
            without_text.encode(["x"])

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert type(e1.value) is type(e2.value) is EmbeddingError
        assert "Internal Server Error" not in str(e1.value)
        assert "malformed response payload" in str(e1.value)

    def test_query_path_also_deterministic(self):
        """验证 `测试 查询 路径 同时 稳定可复现` 场景的行为与断言结果保持一致。"""
        embed = _make_openai()
        embed.client.embeddings.create = MagicMock(side_effect=RuntimeError("nope"))
        with pytest.raises(EmbeddingError):
            embed.encode_queries("hi")

    def test_http_bad_status_raises_model_exception_with_body(self):
        """验证 `测试 HTTP 异常 status raises model exception with 主体` 场景的行为与断言结果保持一致。"""
        embed = NvidiaEmbed("key", "nvidia/nv-embed-v1")
        bad = MagicMock()
        bad.status_code = 400
        bad.text = '{"error": "bad request: empty input"}'
        with patch("rag.llm.embedding_model.requests.post", return_value=bad):
            with pytest.raises(ModelException) as exc:
                embed.encode(["hello"])
        assert "bad request: empty input" in str(exc.value)

    def test_http_malformed_ok_response_raises_embedding_error(self):
        """验证 `测试 HTTP 格式异常的 ok 响应 raises Embedding 错误` 场景的行为与断言结果保持一致。"""
        embed = NvidiaEmbed("key", "nvidia/nv-embed-v1")
        bad = MagicMock()
        bad.status_code = 200
        bad.json.return_value = {"unexpected": "shape"}
        with patch("rag.llm.embedding_model.requests.post", return_value=bad):
            with pytest.raises(EmbeddingError) as exc:
                embed.encode(["hello"])
        assert "unexpected" in str(exc.value)


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
@pytest.mark.p1
class TestTokenAccounting:
    """归类 `TestTokenAccounting` 相关的测试场景，便于集中阅读断言意图。"""
    def test_openai_uses_reported_usage(self):
        """验证 `测试 OpenAI 使用 上报的 usage` 场景的行为与断言结果保持一致。"""
        embed = _make_openai(total_tokens=42)
        _, tokens = embed.encode(["a", "b"])
        assert tokens == 42

    def test_localai_falls_back_to_local_count_not_1024(self):
        """验证 `测试 localai falls back 到 本地 计数 不 1024` 场景的行为与断言结果保持一致。"""
        embed = _make_openai(cls=LocalAIEmbed)  # 没有 在 响应
        texts = ["hello world", "second chunk of text"]
        _, tokens = embed.encode(texts)
        expected = sum(num_tokens_from_string(t) for t in texts)
        assert tokens == expected
        assert tokens != 1024  # 旧的

    def test_ollama_uses_prompt_eval_count_not_128(self):
        """验证 `测试 ollama 使用 prompt eval 计数 不 128` 场景的行为与断言结果保持一致。"""
        embed = OllamaEmbed("x", "nomic-embed-text", base_url="http://localhost:11434")
        embed.client = MagicMock()
        embed.client.embed = MagicMock(return_value={"embeddings": [[0.1, 0.2], [0.3, 0.4]], "prompt_eval_count": 33})
        _, tokens = embed.encode(["aaa", "bbb"])
        assert tokens == 33
        assert tokens != 128 * 2  # 旧的 按 文本

    def test_ollama_token_fallback_when_server_omits_count(self):
        """验证 `测试 ollama token 回退 when 服务端 omits 计数` 场景的行为与断言结果保持一致。"""
        embed = OllamaEmbed("x", "nomic-embed-text", base_url="http://localhost:11434")
        embed.client = MagicMock()
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        embed.client.embed = MagicMock(return_value={"embeddings": [[0.1, 0.2]]})
        texts = ["some text to embed"]
        _, tokens = embed.encode(texts)
        assert tokens == sum(num_tokens_from_string(t) for t in texts)


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
@pytest.mark.p2
class TestTruncationBoundary:
    """归类 `TestTruncationBoundary` 相关的测试场景，便于集中阅读断言意图。"""
    def test_default_limit_is_8192(self):
        """验证 `测试 默认 限制 是 8192` 场景的行为与断言结果保持一致。"""
        assert DEFAULT_MAX_TOKENS == 8192

    def test_openai_input_truncated_below_model_limit(self):
        """验证 `测试 OpenAI 输入 truncated below model 限制` 场景的行为与断言结果保持一致。"""
        embed = _make_openai(total_tokens=1)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        huge = "word " * 12000
        embed.encode([huge])
        sent = embed.client.embeddings.create.call_args.kwargs["input"][0]
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert num_tokens_from_string(sent) <= 8191
        assert num_tokens_from_string(sent) <= DEFAULT_MAX_TOKENS

    def test_mistral_truncates_to_8192_not_8196(self):
        """验证 `测试 mistral truncates 到 8192 不 8196` 场景的行为与断言结果保持一致。"""
        embed = MistralEmbed.__new__(MistralEmbed)
        embed.model_name = "mistral-embed"
        captured = {}

        def _embeddings(input, model):
            """执行 `Embedding 结果` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            captured["input"] = input
            return _OpenAIResp([[0.0, 0.0]], total_tokens=1)

        embed.client = MagicMock()
        embed.client.embeddings = MagicMock(side_effect=_embeddings)
        huge = "word " * 12000
        embed.encode([huge])
        assert num_tokens_from_string(captured["input"][0]) <= DEFAULT_MAX_TOKENS


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
@pytest.mark.p1
class TestBatching:
    """归类 `TestBatching` 相关的测试场景，便于集中阅读断言意图。"""
    def test_zhipu_batches_instead_of_per_text(self):
        """验证 `测试 zhipu 分批 instead 的 按 文本` 场景的行为与断言结果保持一致。"""
        embed = ZhipuEmbed("key", "embedding-3")
        embed.client = MagicMock()
        embed.client.embeddings.create = MagicMock(side_effect=_openai_create(total_tokens=5))
        texts = [f"t{i}" for i in range(3)]
        vectors, _ = embed.encode(texts)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert embed.client.embeddings.create.call_count == 1
        assert vectors.shape[0] == 3

    def test_zhipu_issues_ceil_n_over_batch_calls(self):
        """验证 `测试 zhipu 问题 ceil n over 批量 调用次数` 场景的行为与断言结果保持一致。"""
        embed = ZhipuEmbed("key", "embedding-3")
        embed.client = MagicMock()
        embed.client.embeddings.create = MagicMock(side_effect=_openai_create(total_tokens=5))
        texts = [f"t{i}" for i in range(20)]  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        vectors, _ = embed.encode(texts)
        assert embed.client.embeddings.create.call_count == 2
        assert vectors.shape[0] == 20

    def test_ollama_batches_and_preserves_order(self):
        """验证 `测试 ollama 分批 并且 preserves 顺序` 场景的行为与断言结果保持一致。"""
        embed = OllamaEmbed("x", "nomic-embed-text", base_url="http://localhost:11434")
        embed.client = MagicMock()

        def _embed(model, input, **kwargs):
            # 回显 一个 按 输入 从而 顺序
            """执行 `embed` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return {"embeddings": [[float(len(t))] for t in input], "prompt_eval_count": 1}

        embed.client.embed = MagicMock(side_effect=_embed)
        texts = ["a", "bb", "ccc"]
        vectors, _ = embed.encode(texts)

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert embed.client.embed.call_count == 1
        assert vectors.shape == (3, 1)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        np.testing.assert_array_equal(vectors[:, 0], np.array([1.0, 2.0, 3.0]))

    def test_zhipu_realigns_out_of_order_response(self):
        """验证 `测试 zhipu realigns 超出 的 顺序 响应` 场景的行为与断言结果保持一致。"""
        embed = ZhipuEmbed("key", "embedding-3")
        embed.client = MagicMock()

        def _create(input, model, **kwargs):
            """构造 `创建` 所需的测试数据或替身对象，便于复用场景搭建。"""
            data = [SimpleNamespace(embedding=[float(i)], index=i) for i in range(len(input))]
            return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(total_tokens=1))

        embed.client.embeddings.create = MagicMock(side_effect=_create)
        vectors, _ = embed.encode(["t0", "t1", "t2"])
        np.testing.assert_array_equal(vectors[:, 0], np.array([0.0, 1.0, 2.0]))

    def test_nvidia_http_realigns_out_of_order_response(self):
        """验证 `测试 nvidia HTTP realigns 超出 的 顺序 响应` 场景的行为与断言结果保持一致。"""
        embed = NvidiaEmbed("key", "nvidia/nv-embed-v1")
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "data": [
                {"index": 2, "embedding": [2.0]},
                {"index": 0, "embedding": [0.0]},
                {"index": 1, "embedding": [1.0]},
            ],
            "usage": {"total_tokens": 3},
        }
        with patch("rag.llm.embedding_model.requests.post", return_value=resp):
            vectors, _ = embed.encode(["a", "b", "c"])
        np.testing.assert_array_equal(vectors[:, 0], np.array([0.0, 1.0, 2.0]))

    def test_ollama_issues_ceil_n_over_batch_calls(self):
        """验证 `测试 ollama 问题 ceil n over 批量 调用次数` 场景的行为与断言结果保持一致。"""
        embed = OllamaEmbed("x", "nomic-embed-text", base_url="http://localhost:11434")
        embed.client = MagicMock()
        embed.client.embed = MagicMock(side_effect=lambda model, input, **kw: {"embeddings": [[0.0] for _ in input], "prompt_eval_count": 1})
        texts = [f"t{i}" for i in range(20)]  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        vectors, _ = embed.encode(texts)
        assert embed.client.embed.call_count == 2
        assert vectors.shape[0] == 20


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
@pytest.mark.p2
class TestNvidiaInputType:
    """归类 `TestNvidiaInputType` 相关的测试场景，便于集中阅读断言意图。"""

    def _mock_resp(self):
        """提供 `模拟 resp` 的测试替身逻辑，减少外部依赖干扰。"""
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": [{"index": 0, "embedding": [1.0]}], "usage": {"total_tokens": 1}}
        return resp

    def test_documents_use_passage(self):
        """验证 `测试 文档 使用 passage` 场景的行为与断言结果保持一致。"""
        embed = NvidiaEmbed("key", "nvidia/nv-embed-v1")
        with patch("rag.llm.embedding_model.requests.post", return_value=self._mock_resp()) as post:
            embed.encode(["a document"])
        assert post.call_args.kwargs["json"]["input_type"] == "passage"

    def test_queries_use_query(self):
        """验证 `测试 查询 使用 查询` 场景的行为与断言结果保持一致。"""
        embed = NvidiaEmbed("key", "nvidia/nv-embed-v1")
        with patch("rag.llm.embedding_model.requests.post", return_value=self._mock_resp()) as post:
            embed.encode_queries("a query")
        assert post.call_args.kwargs["json"]["input_type"] == "query"


@pytest.mark.p2
class TestBedrockResponseParsing:
    """归类 `TestBedrockResponseParsing` 相关的测试场景，便于集中阅读断言意图。"""

    @staticmethod
    def _make(model_prefix):
        """构造 `make` 所需的测试数据或替身对象，便于复用场景搭建。"""
        embed = BedrockEmbed.__new__(BedrockEmbed)
        embed.model_name = f"{model_prefix}.embed-model"
        embed.is_amazon = model_prefix == "amazon"
        embed.is_cohere = model_prefix == "cohere"
        embed.client = MagicMock()
        return embed

    @staticmethod
    def _body(payload):
        """执行 `主体` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        body = MagicMock()
        body.read.return_value = json.dumps(payload).encode()
        return {"body": body}

    def test_cohere_reads_embeddings_plural(self):
        """验证 `测试 cohere reads Embedding 结果 plural` 场景的行为与断言结果保持一致。"""
        embed = self._make("cohere")
        embed.client.invoke_model.return_value = self._body({"embeddings": [[1.0, 2.0]]})
        vectors, _ = embed.encode(["hello"])
        assert vectors.shape == (1, 2)
        np.testing.assert_array_equal(vectors[0], np.array([1.0, 2.0]))

    def test_amazon_reads_embedding_singular(self):
        """验证 `测试 amazon reads Embedding singular` 场景的行为与断言结果保持一致。"""
        embed = self._make("amazon")
        embed.client.invoke_model.return_value = self._body({"embedding": [3.0, 4.0]})
        vectors, _ = embed.encode(["hello"])
        np.testing.assert_array_equal(vectors[0], np.array([3.0, 4.0]))

    def test_cohere_query_reads_embeddings_plural(self):
        """验证 `测试 cohere 查询 reads Embedding 结果 plural` 场景的行为与断言结果保持一致。"""
        embed = self._make("cohere")
        embed.client.invoke_model.return_value = self._body({"embeddings": [[5.0, 6.0]]})
        vector, _ = embed.encode_queries("q")
        np.testing.assert_array_equal(vector, np.array([5.0, 6.0]))
