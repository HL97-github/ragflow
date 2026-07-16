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
本模块收集 `test/unit_test/mcp/test_document_metadata_pagination.py` 的单元测试，围绕 `document metadata pagination` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import re
from collections import OrderedDict
from pathlib import Path

import pytest


def _load_mcp_server():
    """执行 `加载 mcp 服务端` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    server_path = Path(__file__).resolve().parents[3] / "mcp" / "server" / "server.py"
    spec = importlib.util.spec_from_file_location("ragflow_mcp_server_unit", server_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    """提供 `FakeResponse` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    status_code = 200

    def __init__(self, payload):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._payload = payload

    def json(self):
        """执行 `json` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._payload


class _LoopGuard(BaseException):
    """定义 `LoopGuard` 相关的测试辅助类型，服务当前单元测试。"""


@pytest.fixture()
def mcp_server():
    """执行 `mcp 服务端` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return _load_mcp_server()


def _fresh_connector(mcp_server):
    """执行 `新的 connector` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    connector = mcp_server.RAGFlowConnector(base_url=mcp_server.BASE_URL)
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    connector._dataset_metadata_cache = OrderedDict()
    connector._document_metadata_cache = OrderedDict()
    return connector


def _stub_get(monkeypatch, connector, total, *, code=0, page_size=30, guard=100):
    """执行 `桩对象 get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    all_docs = [{"id": f"doc-{i}", "name": f"name-{i}"} for i in range(total)]
    doc_requests = []

    async def _get(path, params=None, api_key=""):
        """异步执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if "/documents?" in path:
            doc_requests.append(path)
            if len(doc_requests) > guard:
                raise _LoopGuard(f"pagination did not terminate after {guard} requests")
            page = int(re.search(r"[?&]page=(\d+)", path).group(1))
            requested_size = int(re.search(r"[?&]page_size=(\d+)", path).group(1))
            start = (page - 1) * requested_size
            return _FakeResponse({"code": code, "data": {"docs": all_docs[start : start + requested_size], "total": total}})
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        return _FakeResponse({"code": 0, "data": [{"name": "DS", "description": "d"}]})

    monkeypatch.setattr(connector, "_get", _get)
    return doc_requests


@pytest.mark.asyncio
async def test_empty_dataset_terminates_without_infinite_loop(monkeypatch, mcp_server):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 empty dataset terminates 不依赖 infinite loop` 场景的行为与断言结果保持一致。"""
    connector = _fresh_connector(mcp_server)
    doc_requests = _stub_get(monkeypatch, connector, total=0)

    document_cache, _ = await connector._get_document_metadata_cache(["ds-empty"], api_key="k")

    assert document_cache == {}
    assert len(doc_requests) == 1  # 中文学习注释：说明当前测试场景或辅助步骤的目的。


@pytest.mark.asyncio
async def test_api_error_terminates(monkeypatch, mcp_server):
    """验证 `测试 API 错误 terminates` 场景的行为与断言结果保持一致。"""
    connector = _fresh_connector(mcp_server)
    doc_requests = _stub_get(monkeypatch, connector, total=50, code=100)

    document_cache, _ = await connector._get_document_metadata_cache(["ds-err"], api_key="k")

    assert document_cache == {}
    assert len(doc_requests) == 1  # 错误 响应


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "total, expected_pages",
    [(15, 1), (30, 2), (31, 2), (45, 2), (60, 3), (90, 4)],
)
async def test_fetches_every_document_across_pages(monkeypatch, mcp_server, total, expected_pages):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 拉取 every document across 分页` 场景的行为与断言结果保持一致。"""
    connector = _fresh_connector(mcp_server)
    doc_requests = _stub_get(monkeypatch, connector, total=total)

    document_cache, _ = await connector._get_document_metadata_cache(["ds"], api_key="k")

    assert len(document_cache) == total
    assert {f"doc-{i}" for i in range(total)} == set(document_cache)
    assert len(doc_requests) == expected_pages


@pytest.mark.asyncio
async def test_documents_request_sends_explicit_page_size(monkeypatch, mcp_server):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 文档 请求 sends explicit 页 size` 场景的行为与断言结果保持一致。"""
    connector = _fresh_connector(mcp_server)
    doc_requests = _stub_get(monkeypatch, connector, total=5)

    await connector._get_document_metadata_cache(["ds"], api_key="k")

    assert doc_requests
    assert "page_size=30" in doc_requests[0]
