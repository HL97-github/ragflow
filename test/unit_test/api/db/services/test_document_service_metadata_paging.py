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
本模块收集 `test/unit_test/api/db/services/test_document_service_metadata_paging.py` 的单元测试，围绕 `document 服务 metadata paging` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import warnings
from types import SimpleNamespace

import pytest

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="\\[Errno 13\\] Permission denied\\.  joblib will operate in serial mode",
    category=UserWarning,
)

from api.db.services import document_service


class _FakeOrderField:
    """提供 `FakeOrderField` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def desc(self):
        """执行 `desc` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def asc(self):
        """执行 `asc` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self


class _FakeField:
    """提供 `FakeField` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __eq__(self, other):
        """执行 `eq` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def in_(self, other):
        """执行 `在` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def not_in(self, other):
        """执行 `不 在` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self


class _FakeQuery:
    """提供 `FakeQuery` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, docs):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._all = list(docs)
        self._current = list(docs)

    def join(self, *args, **kwargs):
        """执行 `join` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def where(self, *args, **kwargs):
        """执行 `where` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def order_by(self, *args, **kwargs):
        """执行 `顺序 by` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    def count(self):
        """执行 `计数` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return len(self._all)

    def paginate(self, page, page_size):
        """执行 `paginate` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if page and page_size:
            start = (page - 1) * page_size
            end = start + page_size
            self._current = self._all[start:end]
        return self

    def dicts(self):
        """执行 `dicts` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return list(self._current)


@pytest.fixture
def metadata_calls(monkeypatch):
    """执行 `metadata 调用次数` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    sample_docs = [
        {"id": "doc-1"},
        {"id": "doc-2"},
        {"id": "doc-3"},
    ]

    model = SimpleNamespace(
        select=lambda *args, **kwargs: _FakeQuery(sample_docs),
        id=_FakeField(),
        kb_id=_FakeField(),
        name=_FakeField(),
        suffix=_FakeField(),
        run=_FakeField(),
        type=_FakeField(),
        created_by=_FakeField(),
        pipeline_id=_FakeField(),
        getter_by=lambda *_args, **_kwargs: _FakeOrderField(),
    )

    monkeypatch.setattr(document_service.DB, "connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(document_service.DB, "close", lambda *args, **kwargs: None)
    monkeypatch.setattr(document_service.DocumentService, "model", model)
    monkeypatch.setattr(
        document_service.DocumentService,
        "get_cls_model_fields",
        classmethod(lambda cls: []),
    )

    calls = []

    def _fake_get_metadata_for_documents(cls, doc_ids, kb_id):
        """提供 `伪造 get metadata 用于 文档` 的测试替身逻辑，减少外部依赖干扰。"""
        calls.append((doc_ids, kb_id))
        return {doc_id: {"source_url": f"url-{doc_id}"} for doc_id in (doc_ids or [])}

    monkeypatch.setattr(
        document_service.DocMetadataService,
        "get_metadata_for_documents",
        classmethod(_fake_get_metadata_for_documents),
    )

    return calls


@pytest.mark.p2
def test_get_list_fetches_metadata_for_page_document_ids(metadata_calls):
    """验证 `测试 get 列表 拉取 metadata 用于 页 document ids` 场景的行为与断言结果保持一致。"""
    docs, count = document_service.DocumentService.get_list(
        "kb-1",
        1,
        2,
        "create_time",
        True,
        "",
        None,
        None,
    )

    assert count == 3
    assert [doc["id"] for doc in docs] == ["doc-1", "doc-2"]
    assert docs[0]["meta_fields"]["source_url"] == "url-doc-1"
    assert metadata_calls == [(["doc-1", "doc-2"], "kb-1")]


@pytest.mark.p2
def test_get_by_kb_id_fetches_metadata_for_page_document_ids(metadata_calls):
    """验证 `测试 get by kb id 拉取 metadata 用于 页 document ids` 场景的行为与断言结果保持一致。"""
    docs, count = document_service.DocumentService.get_by_kb_id(
        "kb-1",
        2,
        1,
        "create_time",
        True,
        "",
        [],
        [],
        [],
        return_empty_metadata=False,
    )

    assert count == 3
    assert [doc["id"] for doc in docs] == ["doc-2"]
    assert docs[0]["meta_fields"]["source_url"] == "url-doc-2"
    assert metadata_calls == [(["doc-2"], "kb-1")]


@pytest.mark.p2
def test_get_by_kb_id_return_empty_metadata_keeps_dataset_wide_lookup(metadata_calls, monkeypatch):
    """验证 `测试 get by kb id 返回 empty metadata keeps dataset wide lookup` 场景的行为与断言结果保持一致。"""
    def _fake_get_metadata_for_documents(cls, doc_ids, kb_id):
        """提供 `伪造 get metadata 用于 文档` 的测试替身逻辑，减少外部依赖干扰。"""
        metadata_calls.append((doc_ids, kb_id))
        return {"doc-1": {"source_url": "url-doc-1"}} if doc_ids is None else {}

    monkeypatch.setattr(
        document_service.DocMetadataService,
        "get_metadata_for_documents",
        classmethod(_fake_get_metadata_for_documents),
    )

    docs, count = document_service.DocumentService.get_by_kb_id(
        "kb-1",
        1,
        2,
        "create_time",
        True,
        "",
        [],
        [],
        [],
        return_empty_metadata=True,
    )

    assert count == 3
    assert docs[0]["meta_fields"] == {}
    assert metadata_calls == [(None, "kb-1")]
