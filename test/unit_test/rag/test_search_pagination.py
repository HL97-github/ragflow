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
#
"""
模块概述：
本模块收集 `test/unit_test/rag/test_search_pagination.py` 的单元测试，围绕 `search pagination` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import math
import sys
import types

import pytest

# 桩对象 重量级 / - 之前，
# 中文学习注释：这里先做导入隔离或依赖打桩，避免测试拉起真实重依赖。
_fake_query = types.ModuleType("rag.nlp.query")


class _DummyFulltextQueryer:
    """定义 `DummyFulltextQueryer` 相关的测试辅助类型，服务当前单元测试。"""
    pass


_fake_query.FulltextQueryer = _DummyFulltextQueryer
sys.modules.setdefault("rag.nlp.query", _fake_query)
sys.modules.setdefault("common.settings", types.ModuleType("common.settings"))

from rag.nlp.search import Dealer  # noqa: E402

_rerank_window = Dealer._rerank_window

# (page_size,)， 通用 页 (10, 30) 该
# 不 64 -- 旧的 `min(..., 64)` --
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
GRID = [(page_size, top) for page_size in (1, 5, 7, 10, 30, 50, 64) for top in (0, 5, 30, 50, 55, 64, 100, 1024)]


def _paginate(total, page_size, top, rerank):
    """执行 `paginate` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    window = _rerank_window(page_size, top if rerank else 0)
    # `top` 外部 是
    # ; 是。
    cap = min(total, top) if (rerank and top > 0) else total
    surfaced = []
    page = 1
    while (page - 1) * page_size < cap:
        global_offset = (page - 1) * page_size
        block_index = global_offset // window
        block_start = block_index * window
        block = list(range(block_start, min(block_start + window, cap)))
        begin = global_offset % window
        surfaced.extend(block[begin : begin + page_size])
        page += 1
    return window, cap, surfaced


@pytest.mark.parametrize("page_size,top", GRID)
def test_window_is_page_aligned(page_size, top):
    """验证 `测试 window 是 页 aligned` 场景的行为与断言结果保持一致。"""
    for rerank in (False, True):
        window = _rerank_window(page_size, top if rerank else 0)
        assert window >= 1
        if page_size > 1:
            assert window % page_size == 0, (page_size, top, rerank, window)


@pytest.mark.parametrize("page_size,top", GRID)
def test_pagination_loses_nothing(page_size, top):
    """验证 `测试 pagination loses nothing` 场景的行为与断言结果保持一致。"""
    total = 250
    for rerank in (False, True):
        window, cap, surfaced = _paginate(total, page_size, top, rerank)
        assert surfaced == list(range(cap)), (
            f"page_size={page_size} top={top} rerank={rerank} window={window} cap={cap}: missing={sorted(set(range(cap)) - set(surfaced))[:10]} dups={len(surfaced) != len(set(surfaced))}"
        )


@pytest.mark.p1
def test_reported_regression_page7_not_short():
    """验证 `测试 上报的 regression page7 不 短` 场景的行为与断言结果保持一致。"""
    page_size, top = 10, 1024
    window = _rerank_window(page_size, top)
    assert window % page_size == 0
    assert window >= 64  # 仍然 一个 提供方- ~64

    total = 250
    _, cap, surfaced = _paginate(total, page_size, top, rerank=True)
    # 中文学习注释：这里验证分页边界、全局位置或连续性约束是否正确。
    assert surfaced[60:70] == list(range(60, 70))
    assert len(surfaced) == cap


@pytest.mark.p1
def test_matches_legacy_window_on_non_buggy_paths():
    """验证 `测试 matches legacy window on non buggy 路径` 场景的行为与断言结果保持一致。"""

    def legacy(page_size, top, rerank):
        """执行 `legacy` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        limit = math.ceil(64 / page_size) * page_size if page_size > 1 else 1
        limit = max(30, limit)
        if rerank and top > 0:
            limit = min(limit, top, 64)
        return limit

    for page_size in (1, 5, 7, 10, 30, 50, 64):
        # - 路径 页- -> 必须。
        assert _rerank_window(page_size, 0) == legacy(page_size, 0, False)
