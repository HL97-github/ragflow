"""
模块概述：
本模块收集 `test/unit_test/deepdoc/parser/test_naive_markdown_merge.py` 的单元测试，围绕 `naive markdown merge` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).parents[4]


class TestIsShortHeader:
    """归类 `TestIsShortHeader` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.fixture(autouse=True)
    def _lazy_import(self):
        """执行 `lazy 导入` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        sys.path.insert(0, str(_REPO))
        from rag.app.naive import _is_short_header

        self._is_short_header = _is_short_header

    def test_short_header_h1(self):
        """验证 `测试 短 header h1` 场景的行为与断言结果保持一致。"""
        text = "# Quick Start"
        result = self._is_short_header(text)
        assert result is True

    def test_short_header_h2(self):
        """验证 `测试 短 header h2` 场景的行为与断言结果保持一致。"""
        text = "## Quick Travel"
        result = self._is_short_header(text)
        assert result is True

    def test_short_header_h3(self):
        """验证 `测试 短 header h3` 场景的行为与断言结果保持一致。"""
        text = "### Setup"
        result = self._is_short_header(text)
        assert result is True

    def test_long_header(self):
        """验证 `测试 long header` 场景的行为与断言结果保持一致。"""
        text = "# " + "Very long header " * 20  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        result = self._is_short_header(text)
        assert result is False

    def test_non_header_short_text(self):
        """验证 `测试 non header 短 文本` 场景的行为与断言结果保持一致。"""
        text = "This is short"
        result = self._is_short_header(text)
        assert result is False

    def test_empty_text(self):
        """验证 `测试 empty 文本` 场景的行为与断言结果保持一致。"""
        text = ""
        result = self._is_short_header(text)
        assert result is False

    def test_whitespace_only(self):
        """验证 `测试 whitespace 仅` 场景的行为与断言结果保持一致。"""
        text = "   "
        result = self._is_short_header(text)
        assert result is False

    def test_header_exactly_50_tokens(self):
        """验证 `测试 header 完整地 50 token` 场景的行为与断言结果保持一致。"""
        words = ["word"] * 49
        text = "# " + " ".join(words)
        result = self._is_short_header(text, max_tokens=50)
        assert result is False

    def test_header_49_tokens(self):
        """验证 `测试 header 49 token` 场景的行为与断言结果保持一致。"""
        words = ["word"] * 48
        text = "# " + " ".join(words)
        result = self._is_short_header(text, max_tokens=50)
        assert result is True

    def test_custom_max_tokens(self):
        """验证 `测试 custom max token` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        text = "# Short"
        result = self._is_short_header(text, max_tokens=5)
        assert result is True  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

        result = self._is_short_header(text, max_tokens=2)
        assert result is False  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_header_with_special_chars(self):
        """验证 `测试 header with special chars` 场景的行为与断言结果保持一致。"""
        text = "## API Endpoint: /api/v1/users"
        result = self._is_short_header(text)
        assert result is True

    def test_header_with_cjk_chars(self):
        """验证 `测试 header with cjk chars` 场景的行为与断言结果保持一致。"""
        text = "## 快速旅行"
        result = self._is_short_header(text)
        assert result is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
