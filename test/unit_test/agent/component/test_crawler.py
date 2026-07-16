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
本模块收集 `test/unit_test/agent/component/test_crawler.py` 的单元测试，围绕 `crawler` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
import contextlib
import gc

import pytest

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
pytest.importorskip("crawl4ai")

from agent.tools.crawler import Crawler, CrawlerParam  # noqa: E402


@pytest.fixture(autouse=True)
def _close_event_loops():
    """执行 `关闭 事件 循环` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    yield
    asyncio.set_event_loop(None)
    for obj in gc.get_objects():
        if isinstance(obj, asyncio.AbstractEventLoop) and not obj.is_closed() and not obj.is_running():
            obj.close()


def _make_tool():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """构造 `make tool` 所需的测试数据或替身对象，便于复用场景搭建。"""
    crawler = Crawler.__new__(Crawler)
    crawler._param = CrawlerParam()
    crawler.check_if_canceled = lambda *a, **k: False
    out = {}
    crawler.set_output = lambda k, v: out.__setitem__(k, v)
    crawler.output = lambda k=None: out.get(k) if k else out
    return crawler, out


def test_param_instantiates():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 param instantiates` 场景的行为与断言结果保持一致。"""
    CrawlerParam()


def test_check_passes_with_defaults():
    """验证 `测试 检查 passes with defaults` 场景的行为与断言结果保持一致。"""
    CrawlerParam().check()


def test_meta_exposes_query_parameter():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 meta 暴露 查询 parameter` 场景的行为与断言结果保持一致。"""
    meta = CrawlerParam().get_meta()
    params = meta["function"]["parameters"]
    assert "query" in params["properties"]
    assert "query" in params["required"]


def test_check_rejects_invalid_extract_type():
    """验证 `测试 检查 rejects invalid extract 类型` 场景的行为与断言结果保持一致。"""
    param = CrawlerParam()
    param.extract_type = "pdf"
    with pytest.raises(ValueError):
        param.check()


def test_invoke_returns_content_and_sets_formalized_content(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke 返回 content 并且 sets formalized content` 场景的行为与断言结果保持一致。"""
    import common.ssrf_guard as ssrf

    monkeypatch.setattr(ssrf, "assert_url_is_safe", lambda url: ("example.com", "93.184.216.34"))
    monkeypatch.setattr(ssrf, "pin_dns_global", lambda *a, **k: contextlib.nullcontext())

    crawler, out = _make_tool()

    async def fake_get_web(url):
        """提供 `伪造 get web` 的测试替身逻辑，减少外部依赖干扰。"""
        return "PAGE CONTENT for " + url

    crawler.get_web = fake_get_web

    result = crawler._invoke(query="http://example.com")

    assert result == "PAGE CONTENT for http://example.com"
    assert out["formalized_content"] == "PAGE CONTENT for http://example.com"


def test_invoke_empty_query_returns_empty():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke empty 查询 返回 empty` 场景的行为与断言结果保持一致。"""
    crawler, out = _make_tool()
    called = []

    async def fake_get_web(url):
        """提供 `伪造 get web` 的测试替身逻辑，减少外部依赖干扰。"""
        called.append(url)
        return "should not be used"

    crawler.get_web = fake_get_web

    assert crawler._invoke(query="") == ""
    assert out.get("formalized_content") == ""
    assert called == []


def test_invoke_rejects_unsafe_url(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 invoke rejects unsafe url` 场景的行为与断言结果保持一致。"""
    import common.ssrf_guard as ssrf

    def _reject(url):
        """执行 `reject` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise ValueError("blocked")

    monkeypatch.setattr(ssrf, "assert_url_is_safe", _reject)

    crawler, out = _make_tool()
    called = []

    async def fake_get_web(url):
        """提供 `伪造 get web` 的测试替身逻辑，减少外部依赖干扰。"""
        called.append(url)
        return "should not be used"

    crawler.get_web = fake_get_web

    assert crawler._invoke(query="http://169.254.169.254/") == "URL not valid"
    assert out.get("_ERROR") == "URL not valid"
    assert called == []
