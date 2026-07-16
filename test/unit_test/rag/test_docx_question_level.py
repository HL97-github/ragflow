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
本模块收集 `test/unit_test/rag/test_docx_question_level.py` 的单元测试，围绕 `docx question level` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib
import sys
import types

import pytest


def _stub(monkeypatch, name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


@pytest.fixture()
def docx_question_level(monkeypatch):
    """执行 `docx question level` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    _stub(monkeypatch, "common.token_utils", num_tokens_from_string=lambda *a, **k: 0)
    _stub(monkeypatch, "roman_numbers")
    _stub(monkeypatch, "word2number", w2n=types.SimpleNamespace())
    _stub(monkeypatch, "cn2an", cn2an=lambda *a, **k: 0)
    pil = _stub(monkeypatch, "PIL")
    pil.Image = _stub(monkeypatch, "PIL.Image")
    _stub(monkeypatch, "chardet")
    monkeypatch.delitem(sys.modules, "rag.nlp", raising=False)
    return importlib.import_module("rag.nlp").docx_question_level


class _Style:
    """定义 `Style` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, name):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.name = name


class _Paragraph:
    """定义 `Paragraph` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, style_name, text="Some title"):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.style = _Style(style_name)
        self.text = text


@pytest.mark.p2
@pytest.mark.parametrize(
    "style_name, expected_level",
    [
        ("Heading 1", 1),
        ("Heading 2", 2),
        ("Heading 9", 9),
        ("Heading 10", 10),
        ("Heading1", 1),  # 没有 space
        ("Heading", 1),  # , 没有 数量 ->
        ("HeadingTitle", 1),  # , 没有 数量 ->
        ("Heading Title", 1),  # , 没有 数量 ->
    ],
)
def test_docx_question_level_heading_styles(docx_question_level, style_name, expected_level):
    """验证 `测试 docx question level heading styles` 场景的行为与断言结果保持一致。"""
    level, text = docx_question_level(_Paragraph(style_name))
    assert level == expected_level
    assert text == "Some title"


@pytest.mark.p2
def test_docx_question_level_no_number_does_not_raise(docx_question_level):
    # 回归说明：这里覆盖历史问题对应的路径，避免旧缺陷再次出现。
    # 数量 使用 到 ValueError: 用于 ().
    """验证 `测试 docx question level 没有 数量 会 不 raise` 场景的行为与断言结果保持一致。"""
    for name in ("Heading", "HeadingTitle", "Heading Title"):
        level, _ = docx_question_level(_Paragraph(name))
        assert level == 1


@pytest.mark.p2
def test_docx_question_level_non_heading_default_bull(docx_question_level):
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    """验证 `测试 docx question level non heading 默认 bull` 场景的行为与断言结果保持一致。"""
    level, text = docx_question_level(_Paragraph("Normal", text="just a body line"))
    assert level == 0
    assert text == "just a body line"
