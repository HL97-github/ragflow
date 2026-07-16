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
本模块收集 `test/unit_test/rag/test_is_english.py` 的单元测试，围绕 `是 英文` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
import types

import pytest


def _stub(name, **attrs):
    """执行 `桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules.setdefault(name, mod)
    return mod


# 中文学习注释：这里先做导入隔离或依赖打桩，避免测试拉起真实重依赖。
_stub("common.token_utils", num_tokens_from_string=lambda *a, **k: 0)
_stub("roman_numbers")
_stub("word2number", w2n=types.SimpleNamespace())
_stub("cn2an", cn2an=lambda *a, **k: 0)
_pil = _stub("PIL")
_pil.Image = _stub("PIL.Image")
_stub("chardet")

from rag.nlp import is_english


@pytest.mark.p2
def test_is_english_string_path_unchanged():
    """验证 `测试 是 英文 字符串 路径 unchanged` 场景的行为与断言结果保持一致。"""
    assert is_english("This is English") is True


@pytest.mark.p2
def test_is_english_list_of_english_sentences():
    """验证 `测试 是 英文 列表 的 英文 sentences` 场景的行为与断言结果保持一致。"""
    assert is_english(["The quick brown fox jumps.", "Hello world today.", "Good morning sir."]) is True


@pytest.mark.p2
def test_is_english_single_english_answer_in_list():
    """验证 `测试 是 英文 单个 英文 answer 在 列表` 场景的行为与断言结果保持一致。"""
    assert is_english(["This is a normal English answer."]) is True


@pytest.mark.p2
def test_is_english_multi_word_phrase():
    # 回归说明： 切分 一个 字符串 字符 导致 短 带空格的。
    """验证 `测试 是 英文 multi word phrase` 场景的行为与断言结果保持一致。"""
    assert is_english("I am good") is True


@pytest.mark.p2
def test_is_english_chinese_list_is_false():
    """验证 `测试 是 英文 chinese 列表 是 false` 场景的行为与断言结果保持一致。"""
    assert is_english(["这是中文段落。", "另一个中文段落。"]) is False
