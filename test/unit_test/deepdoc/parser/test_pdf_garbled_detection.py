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
本模块收集 `test/unit_test/deepdoc/parser/test_pdf_garbled_detection.py` 的单元测试，围绕 `pdf garbled detection` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import re
import sys
import os
import importlib.util
from unittest import mock

# 导入 RAGFlowPdfParser 文件 路径 到
# 在 重量级
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
#
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# 用于
_MOCK_MODULES = [
    "numpy",
    "np",
    "pdfplumber",
    "xgboost",
    "xgb",
    "huggingface_hub",
    "PIL",
    "PIL.Image",
    "pypdf",
    "sklearn",
    "sklearn.cluster",
    "sklearn.metrics",
    "common",
    "common.file_utils",
    "common.misc_utils",
    "common.settings",
    "common.token_utils",
    "deepdoc",
    "deepdoc.vision",
    "deepdoc.parser",
    "rag",
    "rag.nlp",
    "rag.prompts",
    "rag.prompts.generator",
]
for _m in _MOCK_MODULES:
    if _m not in sys.modules:
        sys.modules[_m] = mock.MagicMock()


def _find_project_root(marker="pyproject.toml"):
    """执行 `find project root` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cur = os.path.dirname(os.path.abspath(__file__))
    while True:
        if os.path.exists(os.path.join(cur, marker)):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            raise FileNotFoundError(f"Could not locate project root (missing {marker})")
        cur = parent


_MODULE_PATH = os.path.join(_find_project_root(), "deepdoc", "parser", "pdf_parser.py")
_spec = importlib.util.spec_from_file_location("pdf_parser", _MODULE_PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

_Parser = _mod.RAGFlowPdfParser
is_garbled_char = _Parser._is_garbled_char
is_garbled_text = _Parser._is_garbled_text
has_subset_font_prefix = _Parser._has_subset_font_prefix
is_garbled_by_font_encoding = _Parser._is_garbled_by_font_encoding


# ---------------------------------------------------------------------------
# 测试 用于 是
# ---------------------------------------------------------------------------


class TestIsGarbledChar:
    """归类 `TestIsGarbledChar` 相关的测试场景，便于集中阅读断言意图。"""

    def test_normal_ascii_chars(self):
        """验证 `测试 normal ascii chars` 场景的行为与断言结果保持一致。"""
        for ch in "Hello World 123 !@#":
            assert is_garbled_char(ch) is False

    def test_normal_chinese_chars(self):
        """验证 `测试 normal chinese chars` 场景的行为与断言结果保持一致。"""
        for ch in "中文测试你好世界":
            assert is_garbled_char(ch) is False

    def test_normal_japanese_chars(self):
        """验证 `测试 normal japanese chars` 场景的行为与断言结果保持一致。"""
        for ch in "日本語テスト":
            assert is_garbled_char(ch) is False

    def test_normal_korean_chars(self):
        """验证 `测试 normal korean chars` 场景的行为与断言结果保持一致。"""
        for ch in "한국어테스트":
            assert is_garbled_char(ch) is False

    def test_common_whitespace_not_garbled(self):
        """验证 `测试 通用 whitespace 不 garbled` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("\t") is False
        assert is_garbled_char("\n") is False
        assert is_garbled_char("\r") is False
        assert is_garbled_char(" ") is False

    def test_pua_chars_are_garbled(self):
        """验证 `测试 pua chars 会 garbled` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("\ue000") is True
        assert is_garbled_char("\uf000") is True
        assert is_garbled_char("\uf8ff") is True

    def test_supplementary_pua_a(self):
        """验证 `测试 supplementary pua 一个` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char(chr(0xF0000)) is True
        assert is_garbled_char(chr(0xFFFFF)) is True

    def test_supplementary_pua_b(self):
        """验证 `测试 supplementary pua b` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char(chr(0x100000)) is True
        assert is_garbled_char(chr(0x10FFFF)) is True

    def test_replacement_char(self):
        """验证 `测试 replacement char` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("\ufffd") is True

    def test_c0_control_chars(self):
        """验证 `测试 c0 control chars` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("\x00") is True
        assert is_garbled_char("\x01") is True
        assert is_garbled_char("\x1f") is True

    def test_c1_control_chars(self):
        """验证 `测试 c1 control chars` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("\x80") is True
        assert is_garbled_char("\x8f") is True
        assert is_garbled_char("\x9f") is True

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert is_garbled_char("") is False

    def test_common_punctuation(self):
        """验证 `测试 通用 punctuation` 场景的行为与断言结果保持一致。"""
        for ch in ".,;:!?()[]{}\"'-/\\@#$%^&*+=<>~`|":
            assert is_garbled_char(ch) is False

    def test_unicode_symbols(self):
        """验证 `测试 unicode symbols` 场景的行为与断言结果保持一致。"""
        for ch in "©®™°±²³µ¶·¹º»¼½¾":
            assert is_garbled_char(ch) is False


# ---------------------------------------------------------------------------
# 测试 用于 是 文本
# ---------------------------------------------------------------------------


class TestIsGarbledText:
    """归类 `TestIsGarbledText` 相关的测试场景，便于集中阅读断言意图。"""

    def test_normal_chinese_text(self):
        """验证 `测试 normal chinese 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("这是一段正常的中文文本") is False

    def test_normal_english_text(self):
        """验证 `测试 normal 英文 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("This is normal English text.") is False

    def test_mixed_normal_text(self):
        """验证 `测试 mixed normal 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("Hello 你好 World 世界 123") is False

    def test_empty_text(self):
        """验证 `测试 empty 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("") is False
        assert is_garbled_text("   ") is False

    def test_none_text(self):
        """验证 `测试 none 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text(None) is False

    def test_all_pua_chars(self):
        """验证 `测试 全部 pua chars` 场景的行为与断言结果保持一致。"""
        text = "\ue000\ue001\ue002\ue003\ue004"
        assert is_garbled_text(text) is True

    def test_mostly_garbled(self):
        """验证 `测试 mostly garbled` 场景的行为与断言结果保持一致。"""
        text = "\ue000\ue001\ue002好"
        assert is_garbled_text(text, threshold=0.5) is True

    def test_few_garbled_below_threshold(self):
        """验证 `测试 few garbled below threshold` 场景的行为与断言结果保持一致。"""
        text = "这是正常文本\ue000"
        assert is_garbled_text(text, threshold=0.5) is False

    def test_cid_pattern_detected(self):
        """验证 `测试 cid pattern detected` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("Hello (cid:123) World") is True
        assert is_garbled_text("(cid : 45)") is True
        assert is_garbled_text("(cid:0)") is True

    def test_cid_like_but_not_matching(self):
        """验证 `测试 cid like but 不 matching` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("This is a valid cid reference") is False

    def test_whitespace_only_text(self):
        """验证 `测试 whitespace 仅 文本` 场景的行为与断言结果保持一致。"""
        assert is_garbled_text("   \t\n  ") is False

    def test_custom_threshold(self):
        """验证 `测试 custom threshold` 场景的行为与断言结果保持一致。"""
        text = "\ue000正常"
        assert is_garbled_text(text, threshold=0.3) is True
        assert is_garbled_text(text, threshold=0.5) is False

    def test_replacement_chars_in_text(self):
        """验证 `测试 replacement chars 在 文本` 场景的行为与断言结果保持一致。"""
        text = "文档\ufffd\ufffd解析"
        assert is_garbled_text(text, threshold=0.5) is False
        assert is_garbled_text(text, threshold=0.3) is True

    def test_real_world_garbled_pattern(self):
        """验证 `测试 真实 world garbled pattern` 场景的行为与断言结果保持一致。"""
        text = "\ue000\ue001\ue002\ue003\ue004\ue005\ue006\ue007"
        assert is_garbled_text(text) is True

    def test_mixed_garbled_and_normal_at_boundary(self):
        """验证 `测试 mixed garbled 并且 normal at 边界` 场景的行为与断言结果保持一致。"""
        text = "AB\ue000\ue001"
        assert is_garbled_text(text, threshold=0.5) is True
        text2 = "ABC\ue000"
        assert is_garbled_text(text2, threshold=0.5) is False


# ---------------------------------------------------------------------------
# 测试 用于
# ---------------------------------------------------------------------------


class TestHasSubsetFontPrefix:
    """归类 `TestHasSubsetFontPrefix` 相关的测试场景，便于集中阅读断言意图。"""

    def test_standard_subset_prefix(self):
        """验证 `测试 标准 subset prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("ABCDEF+Arial") is True
        assert has_subset_font_prefix("XYZABC+TimesNewRoman") is True

    def test_short_subset_prefix(self):
        """验证 `测试 短 subset prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("DY1+ZLQDm1-1") is True
        assert has_subset_font_prefix("AB+Font") is True

    def test_alphanumeric_prefix(self):
        """验证 `测试 alphanumeric prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("DY2+ZLQDnC-2") is True
        assert has_subset_font_prefix("A1B2C3+MyFont") is True

    def test_no_prefix(self):
        """验证 `测试 没有 prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("Arial") is False
        assert has_subset_font_prefix("TimesNewRoman") is False

    def test_empty_or_none(self):
        """验证 `测试 empty 或 none` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("") is False
        assert has_subset_font_prefix(None) is False

    def test_plus_in_middle_not_prefix(self):
        """验证 `测试 plus 在 middle 不 prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("Font+Name") is False

    def test_lowercase_not_prefix(self):
        """验证 `测试 lowercase 不 prefix` 场景的行为与断言结果保持一致。"""
        assert has_subset_font_prefix("abc+Font") is False


# ---------------------------------------------------------------------------
# 测试 用于 是
# ---------------------------------------------------------------------------


def _make_chars(texts, fontname="DY1+ZLQDm1-1"):
    """构造 `make chars` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return [{"text": t, "fontname": fontname} for t in texts]


class TestIsGarbledByFontEncoding:
    """归类 `TestIsGarbledByFontEncoding` 相关的测试场景，便于集中阅读断言意图。"""

    def test_ascii_punct_from_subset_font_is_garbled(self):
        """验证 `测试 ascii punct 从 subset font 是 garbled` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("!\"#$%&'('&)'\"*$!\"#$%&''()*+,$-"),
            fontname="DY1+ZLQDm1-1",
        )
        assert is_garbled_by_font_encoding(chars) is True

    def test_normal_cjk_text_not_garbled(self):
        """验证 `测试 normal cjk 文本 不 garbled` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("这是一段正常的中文文本用于测试的示例内容没有问题"),
            fontname="ABCDEF+SimSun",
        )
        assert is_garbled_by_font_encoding(chars) is False

    def test_mixed_cjk_and_ascii_not_garbled(self):
        """验证 `测试 mixed cjk 并且 ascii 不 garbled` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("GB18067-2000居住区大气中酚卫生标准"),
            fontname="DY1+ZLQDm1-1",
        )
        assert is_garbled_by_font_encoding(chars) is False

    def test_non_subset_font_not_flagged(self):
        """验证 `测试 non subset font 不 flagged` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("!\"#$%&'()*+,-./!\"#$%&'()*+,-./"),
            fontname="Arial",
        )
        assert is_garbled_by_font_encoding(chars) is False

    def test_too_few_chars_not_flagged(self):
        """验证 `测试 too few chars 不 flagged` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(list('!"#$'), fontname="DY1+ZLQDm1-1")
        assert is_garbled_by_font_encoding(chars) is False

    def test_mostly_digits_not_garbled(self):
        """验证 `测试 mostly digits 不 garbled` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("1234567890" * 3),
            fontname="DY1+ZLQDm1-1",
        )
        assert is_garbled_by_font_encoding(chars) is False

    def test_english_letters_not_garbled(self):
        """验证 `测试 英文 letters 不 garbled` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(
            list("The quick brown fox jumps over the lazy dog"),
            fontname="ABCDEF+Arial",
        )
        assert is_garbled_by_font_encoding(chars) is False

    def test_real_world_gb18067_page1(self):
        """验证 `测试 真实 world gb18067 page1` 场景的行为与断言结果保持一致。"""
        page_text = "!\"#$%&'('&)'\"*$!\"#$%&''()*+,$-"
        chars = _make_chars(list(page_text), fontname="DY1+ZLQDm1-1")
        assert is_garbled_by_font_encoding(chars) is True

    def test_real_world_gb18067_page3(self):
        """验证 `测试 真实 world gb18067 page3` 场景的行为与断言结果保持一致。"""
        page_text = "!\"#$%&'()*+,-.*+/0+123456789:;<"
        chars = _make_chars(list(page_text), fontname="DY1+ZLQDnC-1")
        assert is_garbled_by_font_encoding(chars) is True

    def test_empty_chars(self):
        """验证 `测试 empty chars` 场景的行为与断言结果保持一致。"""
        assert is_garbled_by_font_encoding([]) is False
        assert is_garbled_by_font_encoding(None) is False

    def test_only_spaces(self):
        """验证 `测试 仅 spaces` 场景的行为与断言结果保持一致。"""
        chars = _make_chars([" "] * 30, fontname="DY1+ZLQDm1-1")
        assert is_garbled_by_font_encoding(chars) is False

    def test_small_min_chars_threshold(self):
        """验证 `测试 small min chars threshold` 场景的行为与断言结果保持一致。"""
        chars = _make_chars(list('!"#$%&'), fontname="DY1+ZLQDm1-1")
        assert is_garbled_by_font_encoding(chars, min_chars=5) is True
        assert is_garbled_by_font_encoding(chars, min_chars=20) is False

    def test_boundary_cjk_ratio(self):
        """验证 `测试 边界 cjk ratio` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        chars = _make_chars(list("!\"#$%&'()*+,-./!@#$%^&*"), fontname="DY1+Font")
        chars.append({"text": "中", "fontname": "DY1+Font"})
        assert is_garbled_by_font_encoding(chars, min_chars=5) is True

    def test_boundary_above_cjk_threshold(self):
        """验证 `测试 边界 above cjk threshold` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        chars = _make_chars(list("!\"#$%&'()*+,-./!@#$"), fontname="DY1+Font")
        for ch in "中文字":
            chars.append({"text": ch, "fontname": "DY1+Font"})
        assert is_garbled_by_font_encoding(chars, min_chars=5) is False

    def test_low_subset_ratio_not_flagged(self):
        """验证 `测试 low subset ratio 不 flagged` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        chars = _make_chars(list('!"#$%'), fontname="DY1+Font")
        chars.extend(_make_chars(list("!\"#$%&'()*+,-./!@#$%"), fontname="Arial"))
        assert is_garbled_by_font_encoding(chars, min_chars=5) is False

    def test_high_subset_ratio_flagged(self):
        """验证 `测试 high subset ratio flagged` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        chars = _make_chars(
            list("!\"#$%&'()*+,-./!@#$%^&*()[]{}"),
            fontname="BCDGEE+R0015",
        )
        assert is_garbled_by_font_encoding(chars) is True


# ---------------------------------------------------------------------------
# 测试 用于 是
# ---------------------------------------------------------------------------


def _is_garbage(b):
    """执行 `是 garbage` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    patt = [r"\(cid\s*:\s*\d+\s*\)"]
    return any([re.search(p, b.get("text", "")) for p in patt])


class TestLayoutRecognizerIsGarbage:
    """归类 `TestLayoutRecognizerIsGarbage` 相关的测试场景，便于集中阅读断言意图。"""

    def test_cid_pattern_simple(self):
        """验证 `测试 cid pattern simple` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid:123)"}) is True

    def test_cid_pattern_with_spaces(self):
        """验证 `测试 cid pattern with spaces` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid : 45)"}) is True
        assert _is_garbage({"text": "(cid :  0)"}) is True

    def test_cid_pattern_embedded_in_text(self):
        """验证 `测试 cid pattern embedded 在 文本` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "Hello (cid:99) World"}) is True

    def test_cid_pattern_multiple(self):
        """验证 `测试 cid pattern multiple` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid:1)(cid:2)(cid:3)"}) is True

    def test_normal_text_not_garbage(self):
        """验证 `测试 normal 文本 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "This is normal text."}) is False

    def test_chinese_text_not_garbage(self):
        """验证 `测试 chinese 文本 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "这是正常的中文内容"}) is False

    def test_empty_text_not_garbage(self):
        """验证 `测试 empty 文本 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": ""}) is False

    def test_missing_text_key_not_garbage(self):
        """验证 `测试 missing 文本 key 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({}) is False

    def test_parentheses_without_cid_not_garbage(self):
        """验证 `测试 parentheses 不依赖 cid 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(hello:123)"}) is False
        assert _is_garbage({"text": "cid:123"}) is False

    def test_partial_cid_not_garbage(self):
        """验证 `测试 partial cid 不 garbage` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid:)"}) is False
        assert _is_garbage({"text": "(cid)"}) is False

    def test_cid_with_zero(self):
        """验证 `测试 cid with zero` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid:0)"}) is True

    def test_cid_with_large_number(self):
        """验证 `测试 cid with large 数量` 场景的行为与断言结果保持一致。"""
        assert _is_garbage({"text": "(cid:99999)"}) is True
