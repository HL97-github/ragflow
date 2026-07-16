#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use it except in compliance with the License.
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
本模块收集 `test/unit_test/memory/utils/test_ob_conn_highlight.py` 的单元测试，围绕 `ob conn highlight` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from memory.utils.highlight_utils import get_highlight_from_messages, highlight_text


class TestHighlightText:
    """归类 `TestHighlightText` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_text_returns_empty(self):
        """验证 `测试 empty 文本 返回 empty` 场景的行为与断言结果保持一致。"""
        assert highlight_text("", ["foo"]) == ""
        assert highlight_text("hello", []) == ""

    def test_wraps_keyword_with_em(self):
        """验证 `测试 wraps keyword with em` 场景的行为与断言结果保持一致。"""
        out = highlight_text("The quick brown fox.", ["quick"], None)
        assert "<em>quick</em>" in out
        assert "The" in out and "brown fox" in out

    def test_only_sentences_with_match_included(self):
        """验证 `测试 仅 sentences with match included` 场景的行为与断言结果保持一致。"""
        out = highlight_text(
            "First sentence. Second has keyword. Third none.",
            ["keyword"],
            None,
        )
        assert "Second has <em>keyword</em>" in out
        assert "First sentence" not in out and "Third none" not in out

    def test_multiple_keywords(self):
        """验证 `测试 multiple keywords` 场景的行为与断言结果保持一致。"""
        out = highlight_text("Alpha and beta here.", ["Alpha", "beta"], None)
        assert "<em>Alpha</em>" in out and "<em>beta</em>" in out


class TestGetHighlightFromMessages:
    """归类 `TestGetHighlightFromMessages` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_messages_returns_empty_dict(self):
        """验证 `测试 empty messages 返回 empty dict` 场景的行为与断言结果保持一致。"""
        assert get_highlight_from_messages([], ["k"], "content_ltks") == {}
        assert get_highlight_from_messages(None, ["k"], "content_ltks") == {}

    def test_empty_keywords_returns_empty_dict(self):
        """验证 `测试 empty keywords 返回 empty dict` 场景的行为与断言结果保持一致。"""
        assert get_highlight_from_messages([{"id": "m1", "content_ltks": "hello"}], [], "content_ltks") == {}

    def test_returns_id_to_highlighted_text(self):
        """验证 `测试 返回 id 到 highlighted 文本` 场景的行为与断言结果保持一致。"""
        messages = [
            {"id": "msg1", "content_ltks": "The cat sat."},
            {"id": "msg2", "content_ltks": "The dog ran."},
        ]
        out = get_highlight_from_messages(messages, ["cat"], "content_ltks")
        assert list(out.keys()) == ["msg1"]
        assert "<em>cat</em>" in out["msg1"]
        out2 = get_highlight_from_messages(messages, ["dog"], "content_ltks")
        assert list(out2.keys()) == ["msg2"]
        assert "<em>dog</em>" in out2["msg2"]

    def test_skips_docs_without_field(self):
        """验证 `测试 skips docs 不依赖 field` 场景的行为与断言结果保持一致。"""
        messages = [{"id": "m1"}, {"id": "m2", "content_ltks": "hello world."}]
        out = get_highlight_from_messages(messages, ["hello"], "content_ltks")
        assert "m2" in out and "<em>hello</em>" in out["m2"]
