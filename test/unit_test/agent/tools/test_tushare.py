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
本模块收集 `test/unit_test/agent/tools/test_tushare.py` 的单元测试，围绕 `tushare` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import MagicMock, patch

import pytest

from agent.tools.tushare import TuShare, TuShareParam


class _Canvas:
    """定义 `Canvas` 相关的测试辅助类型，服务当前单元测试。"""
    def is_canceled(self):
        """执行 `是 已取消` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return False


def _tushare(param=None):
    """执行 `tushare` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cpn = TuShare.__new__(TuShare)
    cpn._canvas = _Canvas()
    cpn._param = param or TuShareParam()
    return cpn


def _response():
    """执行 `响应` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    response = MagicMock()
    response.json.return_value = {
        "code": 0,
        "data": {
            "items": [
                [1, "Apple earnings beat expectations"],
                [2, "Google cloud revenue grows"],
                [3, "C++ regex special chars should not break filtering"],
            ],
            "fields": ["id", "content"],
        },
    }
    return response


@pytest.mark.p1
def test_tushare_filters_with_upstream_keyword_when_param_empty():
    """验证 `测试 tushare 过滤条件 with 上游 keyword when param empty` 场景的行为与断言结果保持一致。"""
    cpn = _tushare()

    with patch.object(TuShare, "get_input", return_value={"content": ["Apple"]}):
        with patch("agent.tools.tushare.requests.post", return_value=_response()):
            result = cpn._run([])

    text = result.iloc[0]["content"]
    assert "Apple" in text
    assert "Google" not in text


@pytest.mark.p1
def test_tushare_prefers_explicit_param_keyword_over_upstream_input():
    """验证 `测试 tushare prefers explicit param keyword over 上游 输入` 场景的行为与断言结果保持一致。"""
    param = TuShareParam()
    param.keyword = "Google"
    cpn = _tushare(param)

    with patch.object(TuShare, "get_input", return_value={"content": ["Apple"]}):
        with patch("agent.tools.tushare.requests.post", return_value=_response()):
            result = cpn._run([])

    text = result.iloc[0]["content"]
    assert "Google" in text
    assert "Apple" not in text


@pytest.mark.p1
def test_tushare_treats_keyword_as_literal_text():
    """验证 `测试 tushare treats keyword 作为 literal 文本` 场景的行为与断言结果保持一致。"""
    param = TuShareParam()
    param.keyword = "C++"
    cpn = _tushare(param)

    with patch.object(TuShare, "get_input", return_value={"content": ["ignored"]}):
        with patch("agent.tools.tushare.requests.post", return_value=_response()):
            result = cpn._run([])

    text = result.iloc[0]["content"]
    assert "C++ regex special chars should not break filtering" in text
