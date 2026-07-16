"""
模块概述：
本模块收集 `test/unit_test/deepdoc/parser/test_docling_parser_remote.py` 的单元测试，围绕 `docling parser remote` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]


class _Response:
    """定义 `Response` 相关的测试辅助类型，服务当前单元测试。"""
    status_code = 200
    text = ""

    def __init__(self, payload, status_code: int = 200):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._payload = payload
        self.status_code = status_code

    def json(self):
        """执行 `json` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._payload


def _load_docling_parser(monkeypatch):
    """执行 `加载 docling parser` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    common_pkg = types.ModuleType("common")
    constants_mod = types.ModuleType("common.constants")
    constants_mod.MAXIMUM_PAGE_NUMBER = 1000

    deepdoc_pkg = types.ModuleType("deepdoc")
    parser_pkg = types.ModuleType("deepdoc.parser")
    parser_pkg.__path__ = []
    utils_mod = types.ModuleType("deepdoc.parser.utils")
    utils_mod.extract_pdf_outlines = lambda _source: []

    pil_pkg = types.ModuleType("PIL")
    image_mod = types.ModuleType("PIL.Image")
    image_mod.Image = object
    pil_pkg.Image = image_mod

    monkeypatch.setitem(sys.modules, "common", common_pkg)
    monkeypatch.setitem(sys.modules, "common.constants", constants_mod)
    monkeypatch.setitem(sys.modules, "deepdoc", deepdoc_pkg)
    monkeypatch.setitem(sys.modules, "deepdoc.parser", parser_pkg)
    monkeypatch.setitem(sys.modules, "deepdoc.parser.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "pdfplumber", types.ModuleType("pdfplumber"))
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", image_mod)

    spec = importlib.util.spec_from_file_location(
        "_docling_parser_under_test",
        ROOT / "deepdoc" / "parser" / "docling_parser.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.p2
def test_remote_chunked_200_standard_payload_falls_back(monkeypatch):
    """验证 `测试 remote chunked 200 标准 载荷 falls back` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)
    calls = []

    def fake_post(_url, json, timeout):
        """提供 `伪造 post` 的测试替身逻辑，减少外部依赖干扰。"""
        calls.append((json, timeout))
        return _Response({"document": {"md_content": "# Parsed\n\nbody"}})

    monkeypatch.setattr(module.requests, "post", fake_post)

    parser = module.DoclingParser(docling_server_url="http://docling.local")
    sections, tables = parser._parse_pdf_remote("sample.pdf", binary=b"%PDF", parse_method="raw")

    assert sections == [("# Parsed\n\nbody", "")]
    assert tables == []
    assert calls[0][0]["options"]["do_chunking"] is True


@pytest.mark.p2
def test_chunk_shape_helper_recognises_chunk_payloads(monkeypatch):
    """验证 `测试 分块 形状 辅助函数 recognises 分块 payloads` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)
    assert module.DoclingParser._looks_like_chunk_response(
        [{"text": "chunk-1"}]
    ) is True
    assert module.DoclingParser._looks_like_chunk_response(
        {"results": [{"text": "chunk-1"}, {"text": "chunk-2"}]}
    ) is True
    assert module.DoclingParser._looks_like_chunk_response(
        {"chunks": [{"text": "chunk-1"}]}
    ) is True


@pytest.mark.p2
def test_chunk_shape_helper_rejects_standard_payloads(monkeypatch):
    """验证 `测试 分块 形状 辅助函数 rejects 标准 payloads` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)
    standard = {"document": {"md_content": "body"}, "status": "success"}
    assert module.DoclingParser._looks_like_chunk_response(standard) is False
    assert module.DoclingParser._looks_like_chunk_response({}) is False
    assert module.DoclingParser._looks_like_chunk_response({"results": []}) is False
    assert module.DoclingParser._looks_like_chunk_response({"chunks": []}) is False
    assert module.DoclingParser._looks_like_chunk_response([]) is False
    assert module.DoclingParser._looks_like_chunk_response("not-a-payload") is False
    assert module.DoclingParser._looks_like_chunk_response(None) is False
    assert module.DoclingParser._looks_like_chunk_response(42) is False


@pytest.mark.p2
def test_remote_chunked_request_with_results_list_is_treated_as_chunked(monkeypatch):
    """验证 `测试 remote chunked 请求 with results 列表 是 treated 作为 chunked` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)

    def fake_post(_url, json, timeout):
        """提供 `伪造 post` 的测试替身逻辑，减少外部依赖干扰。"""
        return _Response({"results": [{"text": "alpha"}, {"text": "beta"}]})

    monkeypatch.setattr(module.requests, "post", fake_post)

    parser = module.DoclingParser(docling_server_url="http://docling.local")
    sections, tables = parser._parse_pdf_remote("sample.pdf", binary=b"%PDF", parse_method="raw")

    assert sections == [("alpha", ""), ("beta", "")]
    assert tables == []


@pytest.mark.p2
def test_remote_top_level_list_response_is_treated_as_chunked(monkeypatch):
    """验证 `测试 remote top level 列表 响应 是 treated 作为 chunked` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)

    def fake_post(_url, json, timeout):
        """提供 `伪造 post` 的测试替身逻辑，减少外部依赖干扰。"""
        return _Response([{"text": "first"}, {"text": "second"}])

    monkeypatch.setattr(module.requests, "post", fake_post)

    parser = module.DoclingParser(docling_server_url="http://docling.local")
    sections, _ = parser._parse_pdf_remote("sample.pdf", binary=b"%PDF", parse_method="raw")

    assert sections == [("first", ""), ("second", "")]


@pytest.mark.p2
def test_remote_chunked_request_with_ignored_flag_does_not_log_success(monkeypatch, caplog):
    """验证 `测试 remote chunked 请求 with ignored flag 会 不 log success` 场景的行为与断言结果保持一致。"""
    module = _load_docling_parser(monkeypatch)

    def fake_post(_url, json, timeout):
        """提供 `伪造 post` 的测试替身逻辑，减少外部依赖干扰。"""
        return _Response({"document": {"md_content": "real content"}, "status": "success"})

    monkeypatch.setattr(module.requests, "post", fake_post)

    parser = module.DoclingParser(docling_server_url="http://docling.local")
    with caplog.at_level(logging.DEBUG, logger="DoclingParser"):
        sections, _ = parser._parse_pdf_remote("sample.pdf", binary=b"%PDF", parse_method="raw")

    assert sections == [("real content", "")]
    flat = " ".join(record.getMessage() for record in caplog.records)
    assert "Successfully used native chunking" not in flat
    assert "Server ignored chunking request" in flat