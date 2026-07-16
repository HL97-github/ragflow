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
模块概述：
本模块收集 `test/unit_test/agent/component/test_googlescholar.py` 的单元测试，围绕 `googlescholar` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
pytest.importorskip("scholarly")

import agent.tools.googlescholar as gs_module  # noqa: E402
from agent.tools.googlescholar import GoogleScholar, GoogleScholarParam  # noqa: E402


def _fake_pubs(n, consumed=None):
    """提供 `伪造 pubs` 的测试替身逻辑，减少外部依赖干扰。"""
    for i in range(n):
        if consumed is not None:
            consumed[0] += 1
        yield {"bib": {"title": f"t{i}", "author": ["A"], "abstract": "x"}, "pub_url": f"u{i}"}


def _make_tool(top_n):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """构造 `make tool` 所需的测试数据或替身对象，便于复用场景搭建。"""
    gs = GoogleScholar.__new__(GoogleScholar)
    param = GoogleScholarParam()
    param.top_n = top_n
    gs._param = param
    gs.check_if_canceled = lambda *a, **k: False

    captured = {}
    out = {}

    def fake_retrieve(res_list, **_kw):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """提供 `伪造 retrieve` 的测试替身逻辑，减少外部依赖干扰。"""
        items = list(res_list)
        captured["chunks_count"] = len(items)
        out["formalized_content"] = "FC"

    gs._retrieve_chunks = fake_retrieve
    gs.set_output = lambda k, v: out.__setitem__(k, v)
    gs.output = lambda k=None: out.get(k) if k else out
    return gs, captured, out


def test_respects_top_n(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 respects top n` 场景的行为与断言结果保持一致。"""
    consumed = [0]
    monkeypatch.setattr(gs_module.scholarly, "search_pubs", lambda *a, **k: _fake_pubs(30, consumed))
    gs, captured, _ = _make_tool(top_n=5)
    gs._invoke(query="q")
    assert captured["chunks_count"] == 5
    assert consumed[0] == 5


def test_json_output_not_exhausted(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 json output 不 exhausted` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(gs_module.scholarly, "search_pubs", lambda *a, **k: _fake_pubs(30))
    gs, _, out = _make_tool(top_n=5)
    gs._invoke(query="q")
    assert len(out["json"]) == 5
    assert out["json"], "json output must not be empty when there are results"


def test_empty_query_short_circuits(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 empty 查询 短 circuits` 场景的行为与断言结果保持一致。"""
    calls = [0]

    def spy(*a, **k):
        """执行 `spy` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        calls[0] += 1
        return _fake_pubs(30)

    monkeypatch.setattr(gs_module.scholarly, "search_pubs", spy)
    gs, _, out = _make_tool(top_n=5)
    out["json"] = ["stale"]  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert gs._invoke(query="") == ""
    assert calls[0] == 0, "search_pubs must not be called for an empty query"
    assert out.get("formalized_content") == ""
    assert out.get("json") == []
