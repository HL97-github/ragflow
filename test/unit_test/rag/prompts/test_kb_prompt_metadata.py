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
本模块收集 `test/unit_test/rag/prompts/test_kb_prompt_metadata.py` 的单元测试，围绕 `kb prompt metadata` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from rag.prompts.generator import kb_prompt


@pytest.mark.p1
class TestKbPromptDocumentMetadata:
    """归类 `TestKbPromptDocumentMetadata` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p1
    def test_null_document_metadata_does_not_crash(self):
        """验证 `测试 null document metadata 会 不 crash` 场景的行为与断言结果保持一致。"""
        kbinfos = {
            "chunks": [
                {
                    "id": "chunk-1",
                    "content_with_weight": "hello world",
                    "docnm_kwd": "doc.pdf",
                    "document_metadata": None,
                }
            ]
        }

        rendered = kb_prompt(kbinfos, max_tokens=10000)

        assert len(rendered) == 1
        assert "hello world" in rendered[0]
        assert "doc.pdf" in rendered[0]

    @pytest.mark.p1
    def test_missing_document_metadata_key(self):
        """验证 `测试 missing document metadata key` 场景的行为与断言结果保持一致。"""
        kbinfos = {
            "chunks": [
                {
                    "id": "chunk-1",
                    "content_with_weight": "hello world",
                    "docnm_kwd": "doc.pdf",
                }
            ]
        }

        rendered = kb_prompt(kbinfos, max_tokens=10000)

        assert len(rendered) == 1
        assert "hello world" in rendered[0]

    @pytest.mark.p1
    def test_populated_document_metadata_renders_fields(self):
        """验证 `测试 populated document metadata renders fields` 场景的行为与断言结果保持一致。"""
        kbinfos = {
            "chunks": [
                {
                    "id": "chunk-1",
                    "content_with_weight": "hello world",
                    "docnm_kwd": "doc.pdf",
                    "document_metadata": {"author": "alice", "year": "2026"},
                }
            ]
        }

        rendered = kb_prompt(kbinfos, max_tokens=10000)

        assert len(rendered) == 1
        assert "author: alice" in rendered[0]
        assert "year: 2026" in rendered[0]
