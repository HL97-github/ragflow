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
本模块收集 `test/unit_test/api/db/services/test_doc_metadata_service_pagination.py` 的单元测试，围绕 `doc metadata 服务 pagination` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from types import SimpleNamespace

import pytest

from common import settings
from common.metadata_utils import meta_filter
from api.db.services.doc_metadata_service import DocMetadataService
from api.db.db_models import DB

pytestmark = pytest.mark.p2

TOTAL_DOCS = 12000
CANON_ZERO_COUNT = 30  # 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _FakeDocStoreConn:
    """提供 `FakeDocStoreConn` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, total: int, canon_zero_count: int):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._docs = []
        for i in range(total):
            canon = "0" if i < canon_zero_count else "1"
            self._docs.append({"_id": f"doc-{i}", "_source": {"meta_fields": {"canon": canon}}})

    def index_exist(self, index_name, kb_id):
        """执行 `index exist` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return True

    def search(self, select_fields, highlight_fields, condition, match_expressions, order_by, offset, limit, index_names, knowledgebase_ids, agg_fields=None, rank_feature=None):
        """执行 `search` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        page = self._docs[offset : offset + limit]
        return {"hits": {"hits": page}}


def test_get_flatted_meta_by_kbs_returns_every_document_beyond_pushdown_cap(monkeypatch):
    """验证 `测试 get flatted meta by kbs 返回 every document beyond pushdown cap` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(DB, "connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(DB, "close", lambda *args, **kwargs: None)
    monkeypatch.setattr(settings, "docStoreConn", _FakeDocStoreConn(TOTAL_DOCS, CANON_ZERO_COUNT))
    monkeypatch.setattr(settings, "DOC_ENGINE_INFINITY", False)
    fake_kb = SimpleNamespace(tenant_id="tenant-1")
    monkeypatch.setattr("api.db.services.doc_metadata_service.Knowledgebase.get_by_id", lambda kb_id: fake_kb)

    metas = DocMetadataService.get_flatted_meta_by_kbs(["kb-1"])

    assert len(metas["canon"]["1"]) == TOTAL_DOCS - CANON_ZERO_COUNT
    assert len(metas["canon"]["0"]) == CANON_ZERO_COUNT


def test_manual_not_in_filter_matches_every_document_beyond_pushdown_cap(monkeypatch):
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 manual 不 在 filter matches every document beyond pushdown cap` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(DB, "connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(DB, "close", lambda *args, **kwargs: None)
    monkeypatch.setattr(settings, "docStoreConn", _FakeDocStoreConn(TOTAL_DOCS, CANON_ZERO_COUNT))
    monkeypatch.setattr(settings, "DOC_ENGINE_INFINITY", False)
    fake_kb = SimpleNamespace(tenant_id="tenant-1")
    monkeypatch.setattr("api.db.services.doc_metadata_service.Knowledgebase.get_by_id", lambda kb_id: fake_kb)

    metas = DocMetadataService.get_flatted_meta_by_kbs(["kb-1"])
    doc_ids = meta_filter(metas, [{"key": "canon", "op": "not in", "value": ["0"]}])

    assert len(doc_ids) == TOTAL_DOCS - CANON_ZERO_COUNT
