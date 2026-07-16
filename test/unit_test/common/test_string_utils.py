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
本模块收集 `test/unit_test/common/test_string_utils.py` 的单元测试，围绕 `字符串 utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from common.string_utils import remove_redundant_spaces, clean_markdown_block


class TestRemoveRedundantSpaces:
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    """归类 `TestRemoveRedundantSpaces` 相关的测试场景，便于集中阅读断言意图。"""
    @pytest.mark.skip(reason="Failed")
    def test_remove_spaces_before_commas(self):
        """验证 `测试 remove spaces 之前 commas` 场景的行为与断言结果保持一致。"""
        input_text = "Hello , world"
        expected = "Hello, world"
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_remove_spaces_before_periods(self):
        """验证 `测试 remove spaces 之前 periods` 场景的行为与断言结果保持一致。"""
        input_text = "This is a test ."
        expected = "This is a test."
        assert remove_redundant_spaces(input_text) == expected

    def test_remove_spaces_before_exclamation(self):
        """验证 `测试 remove spaces 之前 exclamation` 场景的行为与断言结果保持一致。"""
        input_text = "Amazing !"
        expected = "Amazing!"
        assert remove_redundant_spaces(input_text) == expected

    def test_remove_spaces_after_opening_parenthesis(self):
        """验证 `测试 remove spaces 之后 opening parenthesis` 场景的行为与断言结果保持一致。"""
        input_text = "This is ( test)"
        expected = "This is (test)"
        assert remove_redundant_spaces(input_text) == expected

    def test_remove_spaces_before_closing_parenthesis(self):
        """验证 `测试 remove spaces 之前 closing parenthesis` 场景的行为与断言结果保持一致。"""
        input_text = "This is (test )"
        expected = "This is (test)"
        assert remove_redundant_spaces(input_text) == expected

    def test_keep_spaces_between_words(self):
        """验证 `测试 保持 spaces between words` 场景的行为与断言结果保持一致。"""
        input_text = "This should remain unchanged"
        expected = "This should remain unchanged"
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_mixed_punctuation(self):
        """验证 `测试 mixed punctuation` 场景的行为与断言结果保持一致。"""
        input_text = "Hello , world ! This is ( test ) ."
        expected = "Hello, world! This is (test)."
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    @pytest.mark.skip(reason="Failed")
    def test_with_numbers(self):
        """验证 `测试 with numbers` 场景的行为与断言结果保持一致。"""
        input_text = "I have 100 , 000 dollars ."
        expected = "I have 100, 000 dollars."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_decimal_numbers(self):
        """验证 `测试 decimal numbers` 场景的行为与断言结果保持一致。"""
        input_text = "The value is 3 . 14 ."
        expected = "The value is 3.14."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_time_format(self):
        """验证 `测试 time format` 场景的行为与断言结果保持一致。"""
        input_text = "Time is 12 : 30 PM ."
        expected = "Time is 12:30 PM."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_currency_symbols(self):
        """验证 `测试 currency symbols` 场景的行为与断言结果保持一致。"""
        input_text = "Price : € 100 , £ 50 , ¥ 1000 ."
        expected = "Price: €100, £50, ¥1000."
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert remove_redundant_spaces("") == ""

    def test_only_spaces(self):
        """验证 `测试 仅 spaces` 场景的行为与断言结果保持一致。"""
        input_text = "   "
        expected = "   "
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_no_redundant_spaces(self):
        """验证 `测试 没有 redundant spaces` 场景的行为与断言结果保持一致。"""
        input_text = "Hello, world! This is (test)."
        expected = "Hello, world! This is (test)."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_multiple_spaces(self):
        """验证 `测试 multiple spaces` 场景的行为与断言结果保持一致。"""
        input_text = "Hello  ,   world  !"
        expected = "Hello, world!"
        assert remove_redundant_spaces(input_text) == expected

    def test_angle_brackets(self):
        """验证 `测试 angle brackets` 场景的行为与断言结果保持一致。"""
        input_text = "This is < test >"
        expected = "This is <test>"
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_case_insensitive(self):
        """验证 `测试 case insensitive` 场景的行为与断言结果保持一致。"""
        input_text = "HELLO , World !"
        expected = "HELLO, World!"
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    @pytest.mark.skip(reason="Failed")
    def test_semicolon_and_colon(self):
        """验证 `测试 semicolon 并且 colon` 场景的行为与断言结果保持一致。"""
        input_text = "Items : apple ; banana ; orange ."
        expected = "Items: apple; banana; orange."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_quotation_marks(self):
        """验证 `测试 quotation marks` 场景的行为与断言结果保持一致。"""
        input_text = 'He said , " Hello " .'
        expected = 'He said, "Hello".'
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_abbreviations(self):
        """验证 `测试 abbreviations` 场景的行为与断言结果保持一致。"""
        input_text = "Dr . Smith and Mr . Jones ."
        expected = "Dr. Smith and Mr. Jones."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_multiple_punctuation(self):
        """验证 `测试 multiple punctuation` 场景的行为与断言结果保持一致。"""
        input_text = "Wow !! ... Really ??"
        expected = "Wow!! ... Really??"
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    @pytest.mark.skip(reason="Failed")
    def test_email_addresses(self):
        """验证 `测试 email addresses` 场景的行为与断言结果保持一致。"""
        input_text = "Contact me at test @ example . com ."
        expected = "Contact me at test@example.com."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_urls(self):
        """验证 `测试 urls` 场景的行为与断言结果保持一致。"""
        input_text = "Visit https : //example.com / path ."
        expected = "Visit https://example.com/path."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_hashtags_and_mentions(self):
        """验证 `测试 hashtags 并且 mentions` 场景的行为与断言结果保持一致。"""
        input_text = "Check out # topic and @ user ."
        expected = "Check out #topic and @user."
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    @pytest.mark.skip(reason="Failed")
    def test_nested_parentheses(self):
        """验证 `测试 nested parentheses` 场景的行为与断言结果保持一致。"""
        input_text = "Outer ( inner ( deep ) ) ."
        expected = "Outer (inner (deep))."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_math_expressions(self):
        """验证 `测试 math expressions` 场景的行为与断言结果保持一致。"""
        input_text = "Calculate 2 + 2 = 4 ."
        expected = "Calculate 2 + 2 = 4."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_html_tags(self):
        """验证 `测试 html tags` 场景的行为与断言结果保持一致。"""
        input_text = "< p > This is a paragraph . < / p >"
        expected = "<p> This is a paragraph. </p>"
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_programming_code(self):
        """验证 `测试 programming 代码` 场景的行为与断言结果保持一致。"""
        input_text = "Code : if ( x > 0 ) { print ( 'hello' ) ; }"
        expected = "Code: if (x > 0) {print ('hello');}"
        assert remove_redundant_spaces(input_text) == expected

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    @pytest.mark.skip(reason="Failed")
    def test_unicode_and_special_symbols(self):
        """验证 `测试 unicode 并且 special symbols` 场景的行为与断言结果保持一致。"""
        input_text = "Copyright © 2023 , All rights reserved ."
        expected = "Copyright © 2023, All rights reserved."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_mixed_chinese_english(self):
        """验证 `测试 mixed chinese 英文` 场景的行为与断言结果保持一致。"""
        input_text = "你好 , world ! 这是 ( 测试 ) ."
        expected = "你好, world! 这是 (测试)."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_special_characters_in_pattern(self):
        """验证 `测试 special 字符 在 pattern` 场景的行为与断言结果保持一致。"""
        input_text = "Price is $ 100 . 00 , tax included ."
        expected = "Price is $100.00, tax included."
        assert remove_redundant_spaces(input_text) == expected

    @pytest.mark.skip(reason="Failed")
    def test_tabs_and_newlines(self):
        """验证 `测试 tabs 并且 newlines` 场景的行为与断言结果保持一致。"""
        input_text = "Hello ,\tworld !\nThis is ( test ) ."
        expected = "Hello,\tworld!\nThis is (test)."
        assert remove_redundant_spaces(input_text) == expected


class TestCleanMarkdownBlock:
    """归类 `TestCleanMarkdownBlock` 相关的测试场景，便于集中阅读断言意图。"""
    def test_standard_markdown_block(self):
        """验证 `测试 标准 markdown block` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nHello world\n```"
        expected = "Hello world"
        assert clean_markdown_block(input_text) == expected

    def test_with_whitespace_variations(self):
        """验证 `测试 with whitespace variations` 场景的行为与断言结果保持一致。"""
        input_text = "  ```markdown  \n  Content here  \n  ```  "
        expected = "Content here"
        assert clean_markdown_block(input_text) == expected

    def test_multiline_content(self):
        """验证 `测试 multiline content` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nLine 1\nLine 2\nLine 3\n```"
        expected = "Line 1\nLine 2\nLine 3"
        assert clean_markdown_block(input_text) == expected

    def test_no_opening_newline(self):
        """验证 `测试 没有 opening newline` 场景的行为与断言结果保持一致。"""
        input_text = "```markdownHello world\n```"
        expected = "Hello world"
        assert clean_markdown_block(input_text) == expected

    def test_no_closing_newline(self):
        """验证 `测试 没有 closing newline` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nHello world```"
        expected = "Hello world"
        assert clean_markdown_block(input_text) == expected

    def test_empty_markdown_block(self):
        """验证 `测试 empty markdown block` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\n```"
        expected = ""
        assert clean_markdown_block(input_text) == expected

    def test_only_whitespace_content(self):
        """验证 `测试 仅 whitespace content` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\n   \n\t\n\n```"
        expected = ""
        assert clean_markdown_block(input_text) == expected

    def test_plain_text_without_markdown(self):
        """验证 `测试 plain 文本 不依赖 markdown` 场景的行为与断言结果保持一致。"""
        input_text = "This is plain text without any code blocks"
        expected = "This is plain text without any code blocks"
        assert clean_markdown_block(input_text) == expected

    def test_partial_markdown_syntax(self):
        """验证 `测试 partial markdown syntax` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nUnclosed block"
        expected = "Unclosed block"
        assert clean_markdown_block(input_text) == expected

        input_text = "Unopened block\n```"
        expected = "Unopened block"
        assert clean_markdown_block(input_text) == expected

    def test_mixed_whitespace_characters(self):
        """验证 `测试 mixed whitespace 字符` 场景的行为与断言结果保持一致。"""
        input_text = "\t```markdown\t\n\tContent with tabs\n\t```\t"
        expected = "Content with tabs"
        assert clean_markdown_block(input_text) == expected

    def test_preserves_internal_whitespace(self):
        """验证 `测试 preserves internal whitespace` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\n  Preserve internal  \n  whitespace  \n```"
        expected = "Preserve internal  \n  whitespace"
        assert clean_markdown_block(input_text) == expected

    def test_special_characters_content(self):
        """验证 `测试 special 字符 content` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\n# Header\n**Bold** and *italic*\n```"
        expected = "# Header\n**Bold** and *italic*"
        assert clean_markdown_block(input_text) == expected

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        input_text = ""
        expected = ""
        assert clean_markdown_block(input_text) == expected

    def test_only_markdown_tags(self):
        """验证 `测试 仅 markdown tags` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown```"
        expected = ""
        assert clean_markdown_block(input_text) == expected

    def test_windows_line_endings(self):
        """验证 `测试 windows line endings` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\r\nHello world\r\n```"
        expected = "Hello world"
        assert clean_markdown_block(input_text) == expected

    def test_unix_line_endings(self):
        """验证 `测试 unix line endings` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nHello world\n```"
        expected = "Hello world"
        assert clean_markdown_block(input_text) == expected

    def test_nested_code_blocks_preserved(self):
        """验证 `测试 nested 代码 blocks 保留` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nText with ```nested``` blocks\n```"
        expected = "Text with ```nested``` blocks"
        assert clean_markdown_block(input_text) == expected

    def test_multiple_markdown_blocks(self):
        """验证 `测试 multiple markdown blocks` 场景的行为与断言结果保持一致。"""
        input_text = "```markdown\nFirst line\n```\n```markdown\nSecond line\n```"
        expected = "First line\n```\n```markdown\nSecond line"
        assert clean_markdown_block(input_text) == expected
