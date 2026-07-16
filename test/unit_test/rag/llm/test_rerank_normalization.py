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
本模块收集 `test/unit_test/rag/llm/test_rerank_normalization.py` 的单元测试，围绕 `rerank normalization` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag.llm.rerank_model import (
    Base,
    JinaRerank,
    NvidiaRerank,
)

pytestmark = pytest.mark.p1


def _mock_post(payload):
    """提供 `模拟 post` 的测试替身逻辑，减少外部依赖干扰。"""
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return patch("rag.llm.rerank_model.requests.post", return_value=response)


class _RawRerank(Base):
    """定义 `RawRerank` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, raw):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._raw = np.asarray(raw, dtype=float)

    def _compute_rank(self, query, texts):
        """执行 `compute rank` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._raw, 0


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.parametrize(
    "raw, expected",
    [
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ([10.0, -3.0, 0.0], [1.0, 0.0, 3.0 / 13.0]),
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ([100.0, 50.0, 75.0], [1.0, 0.0, 0.5]),
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ([-1.0, -5.0, -3.0], [1.0, 0.0, 0.5]),
    ],
)
def test_out_of_range_scores_are_rescaled(raw, expected):
    """验证 `测试 超出 的 range scores 会 rescaled` 场景的行为与断言结果保持一致。"""
    rank, _ = _RawRerank(raw).similarity("q", ["a", "b", "c"])
    assert np.allclose(rank, expected)
    assert rank.min() >= 0.0 and rank.max() <= 1.0


@pytest.mark.parametrize(
    "raw",
    [
        [0.9, 0.1, 0.5],  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        [0.8, 0.8, 0.8],  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        [1.0],  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        [0.0, 1.0, 0.42],  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    ],
)
def test_in_range_scores_are_preserved(raw):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 并且 分批 会 不 到
    """验证 `测试 在 range scores 会 保留` 场景的行为与断言结果保持一致。"""
    rank, _ = _RawRerank(raw).similarity("q", ["x"] * len(raw))
    assert np.allclose(rank, raw)


def test_normalization_preserves_ordering():
    """验证 `测试 normalization preserves ordering` 场景的行为与断言结果保持一致。"""
    raw = [-5.0, 12.0, 3.0, -1.0]
    rank, _ = _RawRerank(raw).similarity("q", ["a", "b", "c", "d"])
    assert list(np.argsort(rank)) == list(np.argsort(raw))


@pytest.mark.parametrize(
    "raw, expected",
    [
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ([5.0], [1.0]),
        ([-3.0], [0.0]),
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ([5.0, 5.0, 5.0], [1.0, 1.0, 1.0]),
        ([-2.0, -2.0, -2.0], [0.0, 0.0, 0.0]),
    ],
)
def test_spreadless_out_of_range_batch_is_clamped(raw, expected):
    """验证 `测试 spreadless 超出 的 range 批量 是 clamped` 场景的行为与断言结果保持一致。"""
    rank, _ = _RawRerank(raw).similarity("q", ["x"] * len(raw))
    assert np.allclose(rank, expected)
    assert not np.isnan(rank).any()


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.parametrize("query, texts", [("", ["a"]), ("q", []), ("", [])])
def test_empty_input_returns_zeros_without_backend(query, texts):
    """验证 `测试 empty 输入 返回 zeros 不依赖 backend` 场景的行为与断言结果保持一致。"""
    provider = _RawRerank([1.0])
    provider._compute_rank = MagicMock(side_effect=AssertionError("backend called"))
    rank, tokens = provider.similarity(query, texts)
    assert tokens == 0
    assert rank.size == len(texts)
    assert rank.dtype == float


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def test_nvidia_logits_are_normalized():
    """验证 `测试 nvidia logits 会 normalized` 场景的行为与断言结果保持一致。"""
    nv = NvidiaRerank("key", "nvidia/rerank-qa-mistral-4b")
    payload = {"rankings": [{"index": 0, "logit": 8.0}, {"index": 1, "logit": -4.0}, {"index": 2, "logit": 1.0}]}
    with _mock_post(payload):
        rank, _ = nv.similarity("q", ["a", "b", "c"])
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    with _mock_post(payload):
        raw, _ = nv._compute_rank("q", ["a", "b", "c"])
    assert raw.min() < 0  # /
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert np.allclose(rank, [1.0, 0.0, 5.0 / 12.0])
    assert rank.min() >= 0.0 and rank.max() <= 1.0


def test_calibrated_relevance_scores_are_preserved():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 calibrated relevance scores 会 保留` 场景的行为与断言结果保持一致。"""
    jina = JinaRerank("key", base_url="http://x/rerank")
    payload = {"results": [{"index": 0, "relevance_score": 0.8}, {"index": 1, "relevance_score": 0.2}, {"index": 2, "relevance_score": 0.5}]}
    with _mock_post(payload):
        rank, _ = jina.similarity("q", ["a", "b", "c"])
    assert np.allclose(rank, [0.8, 0.2, 0.5])


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


def test_providers_share_single_similarity_entrypoint():
    """验证 `测试 providers share 单个 similarity entrypoint` 场景的行为与断言结果保持一致。"""
    import inspect

    import rag.llm.rerank_model as rm

    overrides = []
    for _, cls in inspect.getmembers(rm, inspect.isclass):
        if issubclass(cls, Base) and cls is not Base and "similarity" in cls.__dict__:
            overrides.append(cls.__name__)
    assert overrides == [], f"providers must not override similarity(): {overrides}"
