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
本模块收集 `test/unit_test/deepdoc/parser/test_html_parser.py` 的单元测试，围绕 `html parser` 相关行为组织断言。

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
from unittest import mock

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 分词器 是 之后 加载 一个 稳定可复现 伪造
_MOCK_MODULES = [
    "xgboost",
    "pdfplumber",
    "huggingface_hub",
    "PIL",
    "PIL.Image",
    "pypdf",
    "sklearn",
    "deepdoc.vision",
    "infinity",
    "infinity.rag_tokenizer",
]
for _m in _MOCK_MODULES:
    if _m not in sys.modules:
        sys.modules[_m] = mock.MagicMock()

if "rag" not in sys.modules:
    sys.modules["rag"] = mock.MagicMock()
if "rag.nlp" not in sys.modules:
    sys.modules["rag.nlp"] = mock.MagicMock()


def _find_project_root(marker="pyproject.toml"):
    """执行 `find project root` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, marker)):
            return d
        d = os.path.dirname(d)
    return None


_PROJECT_ROOT = _find_project_root()

_html_spec = importlib.util.spec_from_file_location(
    "deepdoc.parser.html_parser",
    os.path.join(_PROJECT_ROOT, "deepdoc", "parser", "html_parser.py"),
)
_html_mod = importlib.util.module_from_spec(_html_spec)
sys.modules["deepdoc.parser.html_parser"] = _html_mod
_html_spec.loader.exec_module(_html_mod)

RAGFlowHtmlParser = _html_mod.RAGFlowHtmlParser


class _FakeTokenizer:
    """提供 `FakeTokenizer` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    @staticmethod
    def tokenize(text):
        """执行 `tokenize` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        spaced = []
        for ch in text:
            if "一" <= ch <= "鿿":
                spaced.append(" " + ch + " ")
            else:
                spaced.append(ch)
        return " ".join(t.lower() for t in "".join(spaced).split())


# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
_html_mod.rag_tokenizer = _FakeTokenizer()


def _token_count(text):
    """执行 `token 计数` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return RAGFlowHtmlParser._token_count(text)


def test_oversized_english_block_preserves_original_text():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 oversized 英文 block preserves 原始 文本` 场景的行为与断言结果保持一致。"""
    block = "Hello World FOO Bar Baz Qux Lazy Dogs"
    chunks = RAGFlowHtmlParser.chunk_block([block], chunk_token_num=3)

    assert len(chunks) > 1
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert "".join(chunks) == block
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert "Hello" in chunks[0]
    assert all(c.lower() != c for c in chunks if any(ch.isalpha() for ch in c))
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert all(_token_count(c) <= 3 for c in chunks)


def test_oversized_chinese_block_is_split_and_preserved():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 字符
    """验证 `测试 oversized chinese block 是 切分 并且 保留` 场景的行为与断言结果保持一致。"""
    block = "你好世界这是一个测试用例需要被切分"
    chunks = RAGFlowHtmlParser.chunk_block([block], chunk_token_num=3)

    assert len(chunks) > 1
    assert "".join(chunks) == block
    assert all(" " not in c for c in chunks)
    assert all(_token_count(c) <= 3 for c in chunks)


def test_small_blocks_are_merged_unchanged():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 small blocks 会 合并 unchanged` 场景的行为与断言结果保持一致。"""
    chunks = RAGFlowHtmlParser.chunk_block(["Alpha Beta", "Gamma"], chunk_token_num=512)

    assert "Alpha Beta" in "".join(chunks)
    assert "Gamma" in "".join(chunks)


def test_parser_txt_extracts_bodyless_html_fragment():
    """验证 `测试 parser txt extracts bodyless html fragment` 场景的行为与断言结果保持一致。"""
    chunks = RAGFlowHtmlParser.parser_txt("<h1>Title</h1><p>Fragment text</p>", chunk_token_num=512)

    joined = "\n".join(chunks)
    assert "# Title" in joined
    assert "Fragment text" in joined
