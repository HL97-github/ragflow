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
本模块收集 `test/unit_test/common/test_token_utils.py` 的单元测试，围绕 `token utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import hashlib
import os

from common.file_utils import get_project_base_directory
from common.token_utils import num_tokens_from_string, total_token_count_from_response, truncate, encoder
import pytest


class TestNumTokensFromString:
    """归类 `TestNumTokensFromString` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("")
        assert result == 0

    def test_single_word(self):
        """验证 `测试 单个 word` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        result = num_tokens_from_string("hello")
        assert result == 1

    def test_multiple_words(self):
        """验证 `测试 multiple words` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        result = num_tokens_from_string("hello world")
        assert result == 2

    def test_special_characters(self):
        """验证 `测试 special 字符` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("hello, world!")
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        assert result == 4

    def test_hanzi_characters(self):
        """验证 `测试 hanzi 字符` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("世界")
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        assert result > 0

    def test_unicode_characters(self):
        """验证 `测试 unicode 字符` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("Hello 世界 🌍")
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        assert result > 0

    def test_long_text(self):
        """验证 `测试 long 文本` 场景的行为与断言结果保持一致。"""
        long_text = "This is a longer piece of text that should contain multiple sentences. It will help verify that the token counting works correctly for substantial input."
        result = num_tokens_from_string(long_text)
        assert result > 10

    def test_whitespace_only(self):
        """验证 `测试 whitespace 仅` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("   \n\t   ")
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        assert result >= 0

    def test_numbers(self):
        """验证 `测试 numbers` 场景的行为与断言结果保持一致。"""
        result = num_tokens_from_string("12345 678.90")
        assert result > 0

    def test_mixed_content(self):
        """验证 `测试 mixed content` 场景的行为与断言结果保持一致。"""
        mixed_text = "Hello! 123 Main St. Price: $19.99 🎉"
        result = num_tokens_from_string(mixed_text)
        assert result > 0

    def test_encoding_error_handling(self):
        """验证 `测试 encoding 错误 handling` 场景的行为与断言结果保持一致。"""
        # 这里 测试 在
        # 返回 0
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        pass


# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
@pytest.mark.parametrize(
    "input_string,expected_min_tokens",
    [
        ("a", 1),  # 单个 字符
        ("test", 1),  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ("hello world", 2),  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        ("This is a sentence.", 4),  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    ],
)
def test_token_count_ranges(input_string, expected_min_tokens):
    """验证 `测试 token 计数 ranges` 场景的行为与断言结果保持一致。"""
    result = num_tokens_from_string(input_string)
    assert result >= expected_min_tokens


def test_consistency():
    """验证 `测试 consistency` 场景的行为与断言结果保持一致。"""
    test_string = "Consistent token counting"
    first_result = num_tokens_from_string(test_string)
    second_result = num_tokens_from_string(test_string)

    assert first_result == second_result
    assert first_result > 0


def test_bundled_cl100k_cache_file_exists():
    """验证 `测试 bundled cl100k cache 文件 存在` 场景的行为与断言结果保持一致。"""
    encoding_url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    cache_path = get_project_base_directory(hashlib.sha1(encoding_url.encode()).hexdigest())
    assert os.path.exists(cache_path)


class TestTotalTokenCountFromResponse:
    """归类 `TestTotalTokenCountFromResponse` 相关的测试场景，便于集中阅读断言意图。"""

    def test_dict_with_usage_total_tokens(self):
        """验证 `测试 dict with usage total token` 场景的行为与断言结果保持一致。"""
        resp_dict = {"usage": {"total_tokens": 175}}

        result = total_token_count_from_response(resp_dict)
        assert result == 175

    def test_dict_with_usage_input_output_tokens(self):
        """验证 `测试 dict with usage 输入 output token` 场景的行为与断言结果保持一致。"""
        resp_dict = {"usage": {"input_tokens": 100, "output_tokens": 50}}

        result = total_token_count_from_response(resp_dict)
        assert result == 150

    def test_dict_with_meta_tokens_input_output(self):
        """验证 `测试 dict with meta token 输入 output` 场景的行为与断言结果保持一致。"""
        resp_dict = {"meta": {"tokens": {"input_tokens": 80, "output_tokens": 40}}}

        result = total_token_count_from_response(resp_dict)
        assert result == 120

    def test_priority_order_dict_usage_total_tokens_third(self):
        """验证 `测试 priority 顺序 dict usage total token third` 场景的行为与断言结果保持一致。"""
        resp_dict = {"usage": {"total_tokens": 180, "input_tokens": 100, "output_tokens": 80}, "meta": {"tokens": {"input_tokens": 200, "output_tokens": 100}}}

        result = total_token_count_from_response(resp_dict)
        assert result == 180  # Should 使用 token 从

    def test_priority_order_dict_usage_input_output_fourth(self):
        """验证 `测试 priority 顺序 dict usage 输入 output fourth` 场景的行为与断言结果保持一致。"""
        resp_dict = {"usage": {"input_tokens": 120, "output_tokens": 60}, "meta": {"tokens": {"input_tokens": 200, "output_tokens": 100}}}

        result = total_token_count_from_response(resp_dict)
        assert result == 180  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_priority_order_meta_tokens_last(self):
        """验证 `测试 priority 顺序 meta token last` 场景的行为与断言结果保持一致。"""
        resp_dict = {"meta": {"tokens": {"input_tokens": 90, "output_tokens": 30}}}

        result = total_token_count_from_response(resp_dict)
        assert result == 120

    def test_no_token_info_returns_zero(self):
        """验证 `测试 没有 token info 返回 zero` 场景的行为与断言结果保持一致。"""
        empty_resp = {}
        result = total_token_count_from_response(empty_resp)
        assert result == 0

    def test_partial_dict_usage_missing_output_tokens(self):
        """验证 `测试 partial dict usage missing output token` 场景的行为与断言结果保持一致。"""
        resp_dict = {
            "usage": {
                "input_tokens": 100
                # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
            }
        }

        result = total_token_count_from_response(resp_dict)
        assert result == 0  # Should 不 并且 返回 0

    def test_partial_meta_tokens_missing_input_tokens(self):
        """验证 `测试 partial meta token missing 输入 token` 场景的行为与断言结果保持一致。"""
        resp_dict = {
            "meta": {
                "tokens": {
                    "output_tokens": 50
                    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
                }
            }
        }

        result = total_token_count_from_response(resp_dict)
        assert result == 0  # Should 不 并且 返回 0

    def test_none_response(self):
        """验证 `测试 none 响应` 场景的行为与断言结果保持一致。"""
        result = total_token_count_from_response(None)
        assert result == 0

    def test_invalid_response_type(self):
        """验证 `测试 invalid 响应 类型` 场景的行为与断言结果保持一致。"""
        result = total_token_count_from_response("invalid response")
        assert result == 0

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。


class TestTruncate:
    """归类 `TestTruncate` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = truncate("", 5)
        assert result == ""
        assert isinstance(result, str)

    def test_string_shorter_than_max_len(self):
        """验证 `测试 字符串 shorter than max len` 场景的行为与断言结果保持一致。"""
        original_string = "hello"
        result = truncate(original_string, 10)
        assert result == original_string
        assert len(encoder.encode(result)) <= 10

    def test_string_equal_to_max_len(self):
        """验证 `测试 字符串 equal 到 max len` 场景的行为与断言结果保持一致。"""
        # 创建 一个 字符串 该 到 完整地 5 token
        test_string = "hello world test"
        encoded = encoder.encode(test_string)
        exact_length = len(encoded)

        result = truncate(test_string, exact_length)
        assert result == test_string
        assert len(encoder.encode(result)) == exact_length

    def test_string_longer_than_max_len(self):
        """验证 `测试 字符串 longer than max len` 场景的行为与断言结果保持一致。"""
        long_string = "This is a longer string that will be truncated"
        max_len = 5

        result = truncate(long_string, max_len)
        assert len(encoder.encode(result)) == max_len
        assert result != long_string

    def test_truncation_preserves_beginning(self):
        """验证 `测试 truncation preserves beginning` 场景的行为与断言结果保持一致。"""
        test_string = "The quick brown fox jumps over the lazy dog"
        max_len = 3

        result = truncate(test_string, max_len)
        encoded_result = encoder.encode(result)

        # 的 原始
        original_encoded = encoder.encode(test_string)
        assert encoded_result == original_encoded[:max_len]

    def test_unicode_characters(self):
        """验证 `测试 unicode 字符` 场景的行为与断言结果保持一致。"""
        unicode_string = "Hello 世界 🌍 测试"
        max_len = 4

        result = truncate(unicode_string, max_len)
        assert len(encoder.encode(result)) == max_len
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert isinstance(result, str)

    def test_special_characters(self):
        """验证 `测试 special 字符` 场景的行为与断言结果保持一致。"""
        special_string = "Hello, world! @#$%^&*()"
        max_len = 3

        result = truncate(special_string, max_len)
        assert len(encoder.encode(result)) == max_len

    def test_whitespace_string(self):
        """验证 `测试 whitespace 字符串` 场景的行为与断言结果保持一致。"""
        whitespace_string = "   \n\t   "
        max_len = 2

        result = truncate(whitespace_string, max_len)
        assert len(encoder.encode(result)) <= max_len
        assert isinstance(result, str)

    def test_max_len_zero(self):
        """验证 `测试 max len zero` 场景的行为与断言结果保持一致。"""
        test_string = "hello world"
        result = truncate(test_string, 0)
        assert result == ""
        assert len(encoder.encode(result)) == 0

    def test_max_len_one(self):
        """验证 `测试 max len 一次` 场景的行为与断言结果保持一致。"""
        test_string = "hello world"
        result = truncate(test_string, 1)
        assert len(encoder.encode(result)) == 1

    def test_preserves_decoding_encoding_consistency(self):
        """验证 `测试 preserves decoding encoding consistency` 场景的行为与断言结果保持一致。"""
        test_string = "This is a test string for encoding consistency"
        max_len = 6

        result = truncate(test_string, max_len)
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        re_encoded = encoder.encode(result)
        assert len(re_encoded) == max_len

    def test_multibyte_characters_truncation(self):
        """验证 `测试 multibyte 字符 truncation` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：这里检查分块结果、token 预算与切分边界是否符合预期。
        multibyte_string = "🚀🌟🎉✨🔥💫"
        max_len = 3

        result = truncate(multibyte_string, max_len)
        assert len(encoder.encode(result)) == max_len

    def test_mixed_english_chinese_text(self):
        """验证 `测试 mixed 英文 chinese 文本` 场景的行为与断言结果保持一致。"""
        mixed_string = "Hello 世界, this is a test 测试"
        max_len = 5

        result = truncate(mixed_string, max_len)
        assert len(encoder.encode(result)) == max_len

    def test_numbers_and_symbols(self):
        """验证 `测试 numbers 并且 symbols` 场景的行为与断言结果保持一致。"""
        number_string = "12345 678.90 $100.00 @username #tag"
        max_len = 4

        result = truncate(number_string, max_len)
        assert len(encoder.encode(result)) == max_len
