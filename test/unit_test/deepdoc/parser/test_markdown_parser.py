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
本模块收集 `test/unit_test/deepdoc/parser/test_markdown_parser.py` 的单元测试，围绕 `markdown parser` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

_REPO = Path(__file__).parents[4]


@pytest.fixture
def markdown_element_extractor(monkeypatch):
    """执行 `markdown element extractor` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    try:
        import markdown  # noqa: F401
    except ModuleNotFoundError:
        markdown_stub = types.ModuleType("markdown")
        markdown_stub.markdown = lambda text, extensions=None: text
        monkeypatch.setitem(sys.modules, "markdown", markdown_stub)

    spec = importlib.util.spec_from_file_location(
        "test_markdown_parser_dynamic",
        _REPO / "deepdoc" / "parser" / "markdown_parser.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MarkdownElementExtractor


@pytest.fixture
def markdown_parser_module(monkeypatch):
    """执行 `markdown parser 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    try:
        import markdown  # noqa: F401
    except ModuleNotFoundError:
        markdown_stub = types.ModuleType("markdown")
        markdown_stub.markdown = lambda text, extensions=None: text
        monkeypatch.setitem(sys.modules, "markdown", markdown_stub)

    spec = importlib.util.spec_from_file_location(
        "test_markdown_parser_dynamic_module",
        _REPO / "deepdoc" / "parser" / "markdown_parser.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.p2
class TestMarkdownElementExtractorFences:
    """归类 `TestMarkdownElementExtractorFences` 相关的测试场景，便于集中阅读断言意图。"""
    def test_custom_delimiter_preserves_backtick_fence(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves backtick fence` 场景的行为与断言结果保持一致。"""
        text = "# Title\n```python\nprint('a')\nprint('b')\n```\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`", include_meta=True)

        assert [section["content"] for section in sections] == [
            "# Title",
            "```python\nprint('a')\nprint('b')\n```",
            "After",
        ]
        assert sections[1]["start_line"] == 1
        assert sections[1]["end_line"] == 4

    def test_custom_delimiter_still_splits_outside_fences(self, markdown_element_extractor):
        """验证 `测试 custom delimiter 仍然 splits 外部 fences` 场景的行为与断言结果保持一致。"""
        text = "Before\n~~~python\nprint('inside')\n~~~\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == [
            "Before",
            "~~~python\nprint('inside')\n~~~",
            "After",
        ]

    def test_tilde_fence_is_code_block_without_custom_delimiter(self, markdown_element_extractor):
        """验证 `测试 tilde fence 是 代码 block 不依赖 custom delimiter` 场景的行为与断言结果保持一致。"""
        text = "# Title\n~~~python\nprint('a')\n~~~\nAfter"

        sections = markdown_element_extractor(text).extract_elements(include_meta=True)

        assert [section["content"] for section in sections] == [
            "# Title",
            "~~~python\nprint('a')\n~~~",
            "After",
        ]
        assert sections[1]["type"] == "code_block"
        assert sections[1]["start_line"] == 1
        assert sections[1]["end_line"] == 3

    def test_longer_outer_fence_preserves_nested_shorter_fence(self, markdown_element_extractor):
        """验证 `测试 longer outer fence preserves nested shorter fence` 场景的行为与断言结果保持一致。"""
        text = "````markdown\n```python\nprint('inner')\n```\n````\nAfter"

        sections = markdown_element_extractor(text).extract_elements(include_meta=True)

        assert [section["content"] for section in sections] == [
            "````markdown\n```python\nprint('inner')\n```\n````",
            "After",
        ]
        assert sections[0]["type"] == "code_block"
        assert sections[0]["start_line"] == 0
        assert sections[0]["end_line"] == 4

    def test_custom_delimiter_preserves_longer_outer_fence(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves longer outer fence` 场景的行为与断言结果保持一致。"""
        text = "Before\n````markdown\n```python\nprint('inner')\n```\n````\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == [
            "Before",
            "````markdown\n```python\nprint('inner')\n```\n````",
            "After",
        ]


@pytest.mark.p2
class TestMarkdownElementExtractorTables:
    """归类 `TestMarkdownElementExtractorTables` 相关的测试场景，便于集中阅读断言意图。"""
    def test_custom_delimiter_preserves_pipe_table(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves pipe table` 场景的行为与断言结果保持一致。"""
        text = "# Title\n\n| Name | Value |\n| --- | --- |\n| A | 1 |\n| B | 2 |\n\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`", include_meta=True)

        assert [section["content"] for section in sections] == [
            "# Title",
            "| Name | Value |\n| --- | --- |\n| A | 1 |\n| B | 2 |",
            "After",
        ]
        assert sections[1]["start_line"] == 2
        assert sections[1]["end_line"] == 5

    def test_custom_delimiter_preserves_borderless_pipe_table(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves borderless pipe table` 场景的行为与断言结果保持一致。"""
        text = "Before\nName | Value\n--- | ---\nA | 1\nB | 2\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == [
            "Before",
            "Name | Value\n--- | ---\nA | 1\nB | 2",
            "After",
        ]

    @pytest.mark.p2
    def test_custom_delimiter_preserves_gfm_short_separator_table(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves gfm 短 separator table` 场景的行为与断言结果保持一致。"""
        text = "Before\n| Name | Value |\n| :-- | --: |\n| A | 1 |\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == [
            "Before",
            "| Name | Value |\n| :-- | --: |\n| A | 1 |",
            "After",
        ]

    def test_custom_delimiter_preserves_html_table(self, markdown_element_extractor):
        """验证 `测试 custom delimiter preserves html table` 场景的行为与断言结果保持一致。"""
        text = "Before\n<table>\n<tr><td>A</td></tr>\n<tr><td>B</td></tr>\n</table>\nAfter"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == [
            "Before",
            "<table>\n<tr><td>A</td></tr>\n<tr><td>B</td></tr>\n</table>",
            "After",
        ]


@pytest.mark.p2
class TestMarkdownTableDedup:
    """归类 `TestMarkdownTableDedup` 相关的测试场景，便于集中阅读断言意图。"""
    def test_separate_tables_removes_pipe_table_from_text_sections(self, markdown_parser_module):
        """验证 `测试 separate tables removes pipe table 从 文本 sections` 场景的行为与断言结果保持一致。"""
        text = "Before\n\n| Name | Value |\n| --- | --- |\n| A | 1 |\n| B | 2 |\n\nAfter"

        parser = markdown_parser_module.RAGFlowMarkdownParser()
        remainder, tables = parser.extract_tables_and_remainder(f"{text}\n", separate_tables=True)
        sections = markdown_parser_module.MarkdownElementExtractor(remainder).extract_elements(include_meta=False)

        assert len(tables) == 1
        assert "| Name | Value |" not in remainder
        assert len(sections) == 1
        assert "Before" in sections[0]
        assert "After" in sections[0]
        assert "| Name | Value |" not in sections[0]


class TestMarkdownElementExtractorDelimiterHeaders:
    """归类 `TestMarkdownElementExtractorDelimiterHeaders` 相关的测试场景，便于集中阅读断言意图。"""
    def test_custom_delimiter_merges_consecutive_lone_headers_with_body(self, markdown_element_extractor):
        """验证 `测试 custom delimiter merges consecutive lone headers with 主体` 场景的行为与断言结果保持一致。"""
        text = "# Title\n## Intro\nBody paragraph"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == ["# Title\n## Intro\nBody paragraph"]

    def test_custom_delimiter_merges_single_lone_header_with_body(self, markdown_element_extractor):
        """验证 `测试 custom delimiter merges 单个 lone header with 主体` 场景的行为与断言结果保持一致。"""
        text = "## Section\nBody paragraph"

        sections = markdown_element_extractor(text).extract_elements(delimiter="`\n`")

        assert sections == ["## Section\nBody paragraph"]
