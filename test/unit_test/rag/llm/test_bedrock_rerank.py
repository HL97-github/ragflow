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
本模块收集 `test/unit_test/rag/llm/test_bedrock_rerank.py` 的单元测试，围绕 `bedrock rerank` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from common.token_utils import num_tokens_from_string
from rag.llm.rerank_model import BedrockRerank

pytestmark = pytest.mark.p1

KEY = json.dumps(
    {
        "auth_mode": "access_key_secret",
        "bedrock_region": "eu-central-1",
        "bedrock_ak": "AKIA_TEST",
        "bedrock_sk": "secret_test",
    }
)


def _rerank_response(scores):
    """执行 `rerank 响应` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {"results": [{"index": i, "relevanceScore": s} for i, s in scores]}


def _make(model_name="amazon.rerank-v1:0", key=KEY):
    """构造 `make` 所需的测试数据或替身对象，便于复用场景搭建。"""
    with patch("boto3.client") as client_factory:
        client = MagicMock()
        client_factory.return_value = client
        mdl = BedrockRerank(key, model_name)
    return mdl, client


def test_scores_are_mapped_back_by_index():
    """验证 `测试 scores 会 mapped back by index` 场景的行为与断言结果保持一致。"""
    mdl, client = _make()
    # 响应 超出 的 顺序
    client.rerank.return_value = _rerank_response([(2, 0.9), (0, 0.1), (1, 0.5)])
    rank, _ = mdl.similarity("q", ["a", "b", "c"])
    assert np.allclose(rank, [0.1, 0.5, 0.9])


def test_model_arn_is_built_from_region_and_name():
    """验证 `测试 model arn 是 构造得到的 从 region 并且 name` 场景的行为与断言结果保持一致。"""
    mdl, _ = _make(model_name="cohere.rerank-v3-5:0")
    assert mdl.model_arn == "arn:aws:bedrock:eu-central-1::foundation-model/cohere.rerank-v3-5:0"


def test_doc_window_depends_on_model():
    """验证 `测试 doc window depends on model` 场景的行为与断言结果保持一致。"""
    cohere, _ = _make(model_name="cohere.rerank-v3-5:0")
    amazon, _ = _make(model_name="amazon.rerank-v1:0")
    assert cohere.doc_max_tokens == 2048
    assert amazon.doc_max_tokens == 8192


def test_documents_are_truncated_before_send():
    """验证 `测试 文档 会 truncated 之前 send` 场景的行为与断言结果保持一致。"""
    mdl, client = _make(model_name="cohere.rerank-v3-5:0")  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    client.rerank.return_value = _rerank_response([(0, 0.5)])
    mdl.similarity("q", ["mot " * 5000])  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    sent = client.rerank.call_args.kwargs["sources"][0]["inlineDocumentSource"]["textDocument"]["text"]
    assert num_tokens_from_string(sent) <= 2048


def test_number_of_results_covers_all_documents():
    """验证 `测试 数量 的 results covers 全部 文档` 场景的行为与断言结果保持一致。"""
    mdl, client = _make()
    client.rerank.return_value = _rerank_response([(0, 0.3), (1, 0.6)])
    mdl.similarity("q", ["a", "b"])
    cfg = client.rerank.call_args.kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert cfg["numberOfResults"] == 2
    assert cfg["modelConfiguration"]["modelArn"].endswith("amazon.rerank-v1:0")


def test_missing_auth_mode_raises():
    """验证 `测试 missing auth mode raises` 场景的行为与断言结果保持一致。"""
    with patch("boto3.client"):
        with pytest.raises(ValueError):
            BedrockRerank(json.dumps({"bedrock_region": "eu-central-1"}), "amazon.rerank-v1:0")


def test_access_key_secret_mode_wires_the_client():
    """验证 `测试 access key secret mode wires client` 场景的行为与断言结果保持一致。"""
    with patch("boto3.client") as client_factory:
        client_factory.return_value = MagicMock()
        BedrockRerank(KEY, "amazon.rerank-v1:0")
    kwargs = client_factory.call_args.kwargs
    assert kwargs["service_name"] == "bedrock-agent-runtime"
    assert kwargs["region_name"] == "eu-central-1"
    assert kwargs["aws_access_key_id"] == "AKIA_TEST"
    assert kwargs["aws_secret_access_key"] == "secret_test"


@pytest.mark.parametrize("query, texts", [("", ["a"]), ("q", [])])
def test_empty_input_short_circuits_without_calling_bedrock(query, texts):
    """验证 `测试 empty 输入 短 circuits 不依赖 calling bedrock` 场景的行为与断言结果保持一致。"""
    mdl, client = _make()
    rank, tokens = mdl.similarity(query, texts)
    assert tokens == 0
    assert rank.size == len(texts)
    client.rerank.assert_not_called()


def test_document_is_capped_at_32000_chars():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 document 是 capped at 32000 chars` 场景的行为与断言结果保持一致。"""
    mdl, client = _make(model_name="amazon.rerank-v1:0")
    client.rerank.return_value = _rerank_response([(0, 0.5)])
    mdl.similarity("q", ["word " * 30000])  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    sent = client.rerank.call_args.kwargs["sources"][0]["inlineDocumentSource"]["textDocument"]["text"]
    assert len(sent) == 32000


def test_query_is_capped_at_32000_chars():
    """验证 `测试 查询 是 capped at 32000 chars` 场景的行为与断言结果保持一致。"""
    mdl, client = _make(model_name="amazon.rerank-v1:0")
    client.rerank.return_value = _rerank_response([(0, 0.5)])
    mdl.similarity("q " * 30000, ["doc"])  # 查询
    sent = client.rerank.call_args.kwargs["queries"][0]["textQuery"]["text"]
    assert len(sent) == 32000


def test_short_document_is_not_char_capped():
    """验证 `测试 短 document 是 不 char capped` 场景的行为与断言结果保持一致。"""
    mdl, client = _make(model_name="amazon.rerank-v1:0")
    client.rerank.return_value = _rerank_response([(0, 0.5)])
    mdl.similarity("q", ["short document"])
    sent = client.rerank.call_args.kwargs["sources"][0]["inlineDocumentSource"]["textDocument"]["text"]
    assert sent == "short document"


def test_batches_requests_over_the_1000_source_limit():
    """验证 `测试 分批 请求 over 1000 source 限制` 场景的行为与断言结果保持一致。"""
    mdl, client = _make()

    def _fake_rerank(**kwargs):
        """提供 `伪造 rerank` 的测试替身逻辑，减少外部依赖干扰。"""
        n = len(kwargs["sources"])
        return {"results": [{"index": i, "relevanceScore": 0.5} for i in range(n)]}

    client.rerank.side_effect = _fake_rerank
    n = 2001
    rank, _ = mdl.similarity("q", ["doc"] * n)
    assert rank.shape == (n,)
    assert client.rerank.call_count == 3  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    for call in client.rerank.call_args_list:
        cfg = call.kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"]
        sources = call.kwargs["sources"]
        assert len(sources) <= 1000
        assert cfg["numberOfResults"] == len(sources)


def test_paginated_results_are_all_consumed():
    """验证 `测试 paginated results 会 全部 consumed` 场景的行为与断言结果保持一致。"""
    mdl, client = _make()
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    pages = [
        {"results": [{"index": 0, "relevanceScore": 0.9}], "nextToken": "tok"},
        {"results": [{"index": 1, "relevanceScore": 0.4}, {"index": 2, "relevanceScore": 0.1}]},
    ]
    client.rerank.side_effect = pages
    rank, _ = mdl.similarity("q", ["a", "b", "c"])
    assert client.rerank.call_count == 2
    assert client.rerank.call_args_list[1].kwargs["nextToken"] == "tok"
    assert np.allclose(rank, [0.9, 0.4, 0.1])
