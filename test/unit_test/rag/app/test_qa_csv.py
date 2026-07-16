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
本模块收集 `test/unit_test/rag/app/test_qa_csv.py` 的单元测试，围绕 `qa csv` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*", category=UserWarning)
    import pkg_resources  # noqa: F401 - stabilize xgboost import during collection

import pytest

from rag.app import qa


def _noop_callback(*_args, **_kwargs):
    """执行 `noop callback` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    pass


@pytest.fixture(autouse=True)
def _stub_rag_tokenizer(monkeypatch):
    """执行 `桩对象 rag 分词器` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    def fake_tokenize(text):
        """提供 `伪造 tokenize` 的测试替身逻辑，减少外部依赖干扰。"""
        return str(text)

    monkeypatch.setattr("rag.nlp.rag_tokenizer.tokenize", fake_tokenize)
    monkeypatch.setattr("rag.nlp.rag_tokenizer.fine_grained_tokenize", fake_tokenize)


@pytest.mark.p2
def test_csv_final_pair_uses_last_line_number():
    """验证 `测试 csv final pair 使用 last line 数量` 场景的行为与断言结果保持一致。"""
    chunks = qa.chunk(
        "qa.csv",
        binary=b"Question 1,Answer 1\nQuestion 2,Answer 2",
        lang="English",
        callback=_noop_callback,
    )

    assert len(chunks) == 2
    assert chunks[0]["top_int"] == [1]
    assert chunks[1]["top_int"] == [2]
