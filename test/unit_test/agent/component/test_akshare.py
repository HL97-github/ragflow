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
本模块收集 `test/unit_test/agent/component/test_akshare.py` 的单元测试，围绕 `akshare` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from agent.tools.akshare import AkShare, AkShareParam


def _make_tool(top_n=10):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """构造 `make tool` 所需的测试数据或替身对象，便于复用场景搭建。"""
    tool = AkShare.__new__(AkShare)
    param = AkShareParam()
    param.top_n = top_n
    tool._param = param
    tool.check_if_canceled = lambda *a, **k: False
    out = {}
    tool.set_output = lambda k, v: out.__setitem__(k, v)
    tool.output = lambda k=None: out.get(k) if k else out
    return tool, out


def _fake_news_df(n):
    """提供 `伪造 news df` 的测试替身逻辑，减少外部依赖干扰。"""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "新闻链接": f"https://u{i}",
                "新闻标题": f"title{i}",
                "新闻内容": f"content{i}",
                "发布时间": "2026-01-01",
                "文章来源": "src",
            }
            for i in range(n)
        ]
    )


def test_param_instantiates():
    """验证 `测试 param instantiates` 场景的行为与断言结果保持一致。"""
    AkShareParam()


def test_check_passes_with_defaults():
    """验证 `测试 检查 passes with defaults` 场景的行为与断言结果保持一致。"""
    AkShareParam().check()


def test_meta_exposes_query_parameter():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 meta 暴露 查询 parameter` 场景的行为与断言结果保持一致。"""
    meta = AkShareParam().get_meta()
    params = meta["function"]["parameters"]
    assert "query" in params["properties"]
    assert "query" in params["required"]


def test_check_rejects_non_positive_top_n():
    """验证 `测试 检查 rejects non positive top n` 场景的行为与断言结果保持一致。"""
    param = AkShareParam()
    param.top_n = 0
    with pytest.raises(ValueError):
        param.check()


def test_invoke_returns_content_and_sets_formalized_content(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke 返回 content 并且 sets formalized content` 场景的行为与断言结果保持一致。"""
    pytest.importorskip("akshare")
    import akshare

    monkeypatch.setattr(akshare, "stock_news_em", lambda symbol: _fake_news_df(5))

    tool, out = _make_tool(top_n=2)
    res = tool._invoke(query="600519")

    assert "title0" in res and "https://u0" in res
    assert out["formalized_content"] == res
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert res.count("新闻内容:") == 2


def test_invoke_empty_query_returns_empty():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke empty 查询 返回 empty` 场景的行为与断言结果保持一致。"""
    tool, out = _make_tool()
    assert tool._invoke(query="") == ""
    assert out.get("formalized_content") == ""
