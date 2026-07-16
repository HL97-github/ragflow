#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#

"""
模块概述：
本模块收集 `test/unit_test/api/utils/test_file_response_headers.py` 的单元测试，围绕 `文件 响应 headers` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from urllib.parse import urlencode

import pytest

from api.utils import file_response as module


class _DummyHeaders(dict):
    """定义 `DummyHeaders` 相关的测试辅助类型，服务当前单元测试。"""
    def set(self, key, value):
        """执行 `set` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self[key] = value


class _DummyResponse:
    """定义 `DummyResponse` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.headers = _DummyHeaders()


@pytest.mark.p2
def test_apply_preview_sets_inline_for_pdf():
    """验证 `测试 apply preview sets inline 用于 pdf` 场景的行为与断言结果保持一致。"""
    response = _DummyResponse()
    module.apply_preview_file_response_headers(response, "application/pdf", "pdf", "report.pdf")
    assert response.headers["Content-Type"] == "application/pdf"
    assert response.headers["Content-Disposition"] == 'inline; filename="report.pdf"'


@pytest.mark.p2
def test_apply_preview_forces_attachment_for_html():
    """验证 `测试 apply preview forces attachment 用于 html` 场景的行为与断言结果保持一致。"""
    response = _DummyResponse()
    module.apply_preview_file_response_headers(response, "text/html", "html", "page.html")
    assert response.headers["Content-Disposition"] == "attachment"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.p2
def test_apply_download_sets_attachment_for_pdf():
    """验证 `测试 apply download sets attachment 用于 pdf` 场景的行为与断言结果保持一致。"""
    response = _DummyResponse()
    module.apply_download_file_response_headers(response, "application/pdf", "pdf", "report.pdf")
    assert response.headers["Content-Disposition"] == 'attachment; filename="report.pdf"'


@pytest.mark.p2
def test_resolve_attachment_content_type_prefers_mime_type():
    """验证 `测试 resolve attachment content 类型 prefers mime 类型` 场景的行为与断言结果保持一致。"""
    content_type, ext = module.resolve_attachment_content_type(ext="md", mime_type="application/pdf")
    assert content_type == "application/pdf"
    assert ext == "pdf"


@pytest.mark.p2
def test_agent_attachment_preview_path_includes_query():
    """验证 `测试 agent attachment preview 路径 includes 查询` 场景的行为与断言结果保持一致。"""
    path = module.agent_attachment_preview_path("doc-1", ext="pdf", mime_type="application/pdf")
    query = urlencode({"ext": "pdf", "mime_type": "application/pdf"})
    assert path == f"/api/v1/agents/attachments/doc-1/preview?{query}"


@pytest.mark.p2
def test_agent_attachment_preview_path_encodes_svg_mime_type():
    """验证 `测试 agent attachment preview 路径 encodes svg mime 类型` 场景的行为与断言结果保持一致。"""
    path = module.agent_attachment_preview_path("doc-1", ext="svg", mime_type="image/svg+xml")
    query = urlencode({"ext": "svg", "mime_type": "image/svg+xml"})
    assert path == f"/api/v1/agents/attachments/doc-1/preview?{query}"
    assert "%2B" in path or "svg%2Bxml" in path
