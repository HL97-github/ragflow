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
本模块收集 `test/unit_test/deepdoc/parser/test_excel_parser.py` 的单元测试，围绕 `excel parser` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import os
import sys
from io import BytesIO
from unittest import mock

import pytest

# 导入 RAGFlowExcelParser 文件 路径 到
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
for _m in ["pandas", "rag.nlp", "rag.utils", "rag.utils.lazy_image"]:
    if _m not in sys.modules:
        sys.modules[_m] = mock.MagicMock()


def _find_project_root(marker="pyproject.toml"):
    """执行 `find project root` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, marker)):
            return d
        d = os.path.dirname(d)
    return None


_PROJECT_ROOT = _find_project_root()
_spec = importlib.util.spec_from_file_location(
    "deepdoc.parser.excel_parser",
    os.path.join(_PROJECT_ROOT, "deepdoc", "parser", "excel_parser.py"),
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["deepdoc.parser.excel_parser"] = _mod
_spec.loader.exec_module(_mod)

RAGFlowExcelParser = _mod.RAGFlowExcelParser


def _make_xlsx(n_data_rows):
    """构造 `make xlsx` 所需的测试数据或替身对象，便于复用场景搭建。"""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["H1", "H2"])
    for i in range(n_data_rows):
        ws.append([f"a{i}", f"b{i}"])
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.read()


def _chunk_has_no_data_cells(chunk):
    """执行 `分块 has 没有 数据 cells` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return "<td>" not in chunk and "<td></td>" not in chunk


@pytest.mark.p2
def test_exact_multiple_does_not_emit_header_only_chunk():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 exact multiple 会 不 emit header 仅 分块` 场景的行为与断言结果保持一致。"""
    chunks = RAGFlowExcelParser().html(_make_xlsx(12), chunk_rows=12)
    assert len(chunks) == 1
    assert all(not _chunk_has_no_data_cells(c) for c in chunks)


@pytest.mark.p2
def test_multiple_of_chunk_rows_splits_without_spurious_chunk():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 multiple 的 分块 rows splits 不依赖 spurious 分块` 场景的行为与断言结果保持一致。"""
    chunks = RAGFlowExcelParser().html(_make_xlsx(24), chunk_rows=12)
    assert len(chunks) == 2
    assert all(not _chunk_has_no_data_cells(c) for c in chunks)


@pytest.mark.p2
def test_non_multiple_unchanged():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 non multiple unchanged` 场景的行为与断言结果保持一致。"""
    chunks = RAGFlowExcelParser().html(_make_xlsx(13), chunk_rows=12)
    assert len(chunks) == 2
    assert all(not _chunk_has_no_data_cells(c) for c in chunks)


def _make_xlsx_with_values(header, row):
    """构造 `make xlsx with values` 所需的测试数据或替身对象，便于复用场景搭建。"""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(header)
    ws.append(row)
    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.read()


@pytest.mark.p2
def test_call_keeps_zero_valued_cells():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 调用 keeps zero valued cells` 场景的行为与断言结果保持一致。"""
    lines = RAGFlowExcelParser()(_make_xlsx_with_values(["name", "stock"], ["widget", 0]))
    joined = " ".join(lines)
    assert "stock" in joined and "0" in joined, lines


@pytest.mark.p2
def test_call_skips_truly_empty_cells():
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    """验证 `测试 调用 skips truly empty cells` 场景的行为与断言结果保持一致。"""
    lines = RAGFlowExcelParser()(_make_xlsx_with_values(["name", "note"], ["widget", None]))
    joined = " ".join(lines)
    assert "note" not in joined, lines
