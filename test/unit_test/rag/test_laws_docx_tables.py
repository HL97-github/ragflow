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
本模块收集 `test/unit_test/rag/test_laws_docx_tables.py` 的单元测试，围绕 `laws docx tables` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
import types
from importlib import import_module, reload
from io import BytesIO

import pytest
from docx import Document


def _stub(name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules.setdefault(name, mod)
    return mod


# 桩对象。py's - 该 Docx 绝不能 调用次数, 从而 模块
# 中文学习注释：这里先做导入隔离或依赖打桩，避免测试拉起真实重依赖。
class _DummyBase:
    """定义 `DummyBase` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, *a, **k):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        pass


@pytest.fixture(scope="module")
def docx_chunker():
    """执行 `docx chunker` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    original_modules = {
        name: sys.modules.get(name)
        for name in (
            "deepdoc.parser",
            "deepdoc.parser.utils",
            "rag.app.naive",
            "common.parser_config_utils",
        )
    }

    try:
        _stub("deepdoc.parser", PdfParser=_DummyBase, DocxParser=_DummyBase, HtmlParser=_DummyBase)
        _stub("deepdoc.parser.utils", get_text=lambda *a, **k: "")
        _stub("rag.app.naive", by_plaintext=lambda *a, **k: ([], [], None), PARSERS={})
        _stub("common.parser_config_utils", normalize_layout_recognizer=lambda x: (x, None))
        module = import_module("rag.app.laws")
        module = reload(module)
        yield module.Docx
    finally:
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def _build_docx(builder):
    """执行 `构造 docx` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    doc = Document()
    builder(doc)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.mark.p2
def test_laws_docx_preserves_table(docx_chunker):
    """验证 `测试 laws docx preserves table` 场景的行为与断言结果保持一致。"""

    def builder(d):
        """执行 `builder` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        d.add_heading("Chapter 1 General Provisions", level=1)
        d.add_heading("Article 2 Fee Schedule", level=2)
        d.add_paragraph("The applicable fees are as follows:")
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text = "Item"
        t.cell(0, 1).text = "Fee"
        t.cell(1, 0).text = "Registration"
        t.cell(1, 1).text = "100"

    chunks = docx_chunker()("law.docx", _build_docx(builder))

    assert any("<table>" in c for c in chunks)
    table_chunk = next(c for c in chunks if "<table>" in c)
    # 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
    assert "Registration" in table_chunk and "100" in table_chunk
    # ...并且 它 section's 路径 用于 上下文.
    assert "Article 2 Fee Schedule" in table_chunk


@pytest.mark.p2
def test_laws_docx_merged_cells_use_colspan(docx_chunker):
    """验证 `测试 laws docx 合并 cells 使用 colspan` 场景的行为与断言结果保持一致。"""
    def builder(d):
        """执行 `builder` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        d.add_heading("Heading", level=1)
        t = d.add_table(rows=1, cols=3)
        # 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
        t.cell(0, 0).text = "Merged"
        t.cell(0, 1).text = "Merged"
        t.cell(0, 2).text = "Other"

    chunks = docx_chunker()("law.docx", _build_docx(builder))
    table_chunk = next(c for c in chunks if "<table>" in c)
    assert "colspan='2'" in table_chunk
    assert "<td>Other</td>" in table_chunk


@pytest.mark.p2
def test_laws_docx_escapes_cell_html(docx_chunker):
    """验证 `测试 laws docx escapes cell html` 场景的行为与断言结果保持一致。"""
    def builder(d):
        """执行 `builder` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        d.add_heading("Heading", level=1)
        t = d.add_table(rows=1, cols=1)
        t.cell(0, 0).text = "a < b & c > d"

    chunks = docx_chunker()("law.docx", _build_docx(builder))
    table_chunk = next(c for c in chunks if "<table>" in c)
    # 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
    assert "a &lt; b &amp; c &gt; d" in table_chunk
    assert "<td>a < b" not in table_chunk


@pytest.mark.p2
def test_laws_docx_tables_only_does_not_crash(docx_chunker):
    """验证 `测试 laws docx tables 仅 会 不 crash` 场景的行为与断言结果保持一致。"""
    def builder(d):
        """执行 `builder` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        t = d.add_table(rows=1, cols=2)
        t.cell(0, 0).text = "a"
        t.cell(0, 1).text = "b"

    chunks = docx_chunker()("law.docx", _build_docx(builder))
    assert any("<table>" in c for c in chunks)


@pytest.mark.p2
def test_laws_docx_empty_doc_returns_empty(docx_chunker):
    """验证 `测试 laws docx empty doc 返回 empty` 场景的行为与断言结果保持一致。"""
    chunks = docx_chunker()("law.docx", _build_docx(lambda d: None))
    assert chunks == []
