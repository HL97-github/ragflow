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
本模块收集 `test/unit_test/rag/utils/test_opensearch_doc_meta.py` 的单元测试，围绕 `opensearch doc meta` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


# 中文学习注释：这里先做导入隔离或依赖打桩，避免测试拉起真实重依赖。
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
opensearchpy = pytest.importorskip("opensearchpy")


def _install_module(name: str, **attrs) -> types.ModuleType:
    """执行 `install 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for key, value in attrs.items():
        if not hasattr(mod, key):
            setattr(mod, key, value)
    return mod


def _install_module_stubs() -> None:
    """执行 `install 模块 stubs` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    _install_module(
        "common.settings",
        OS={"hosts": "stub", "username": "u", "password": "p"},
        ES={},
        DOC_ENGINE_INFINITY=False,
        DOC_ENGINE_OCEANBASE=False,
        DOC_ENGINE="opensearch",
        docStoreConn=None,
    )
    _install_module(
        "rag.nlp",
        is_english=lambda *_args, **_kwargs: False,
        rag_tokenizer=MagicMock(),
    )


_install_module_stubs()


class _FakeFile:
    """提供 `FakeFile` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, content: str) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._content = content

    def read(self, *_args, **_kwargs) -> str:
        """执行 `read` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._content


def _open_returning_payload(payload: dict):
    """执行 `open returning 载荷` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    import json as _json

    fake_handle = MagicMock()
    fake_handle.__enter__ = MagicMock(return_value=_FakeFile(_json.dumps(payload)))
    fake_handle.__exit__ = MagicMock(return_value=False)
    return MagicMock(return_value=fake_handle)


def _resolve_os_connection_class():
    """执行 `resolve os connection class` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    from rag.utils import opensearch_conn

    candidate = opensearch_conn.OSConnection
    if isinstance(candidate, type):
        return candidate
    closure = getattr(candidate, "__closure__", None) or ()
    for cell in closure:
        contents = cell.cell_contents
        if isinstance(contents, type):
            return contents
    raise RuntimeError("Could not locate the OSConnection class in module scope")


def _make_os_connection():
    """构造 `make os connection` 所需的测试数据或替身对象，便于复用场景搭建。"""
    cls = _resolve_os_connection_class()
    instance = cls.__new__(cls)
    instance.os = MagicMock()
    instance.info = {"version": {"number": "2.18.0"}}
    instance.mapping = {"settings": {}, "mappings": {}}
    return instance


class TestOSConnectionMetaSurface:
    """归类 `TestOSConnectionMetaSurface` 相关的测试场景，便于集中阅读断言意图。"""

    def test_create_doc_meta_idx_exists(self):
        """验证 `测试 创建 doc meta idx 存在` 场景的行为与断言结果保持一致。"""
        cls = _resolve_os_connection_class()
        assert callable(getattr(cls, "create_doc_meta_idx", None)), (
            "OSConnection.create_doc_meta_idx is required so the metadata PATCH path does not raise AttributeError on OpenSearch backends (issue #14570)."
        )

    def test_refresh_idx_exists(self):
        """验证 `测试 refresh idx 存在` 场景的行为与断言结果保持一致。"""
        cls = _resolve_os_connection_class()
        assert callable(getattr(cls, "refresh_idx", None))

    def test_count_idx_exists(self):
        """验证 `测试 计数 idx 存在` 场景的行为与断言结果保持一致。"""
        cls = _resolve_os_connection_class()
        assert callable(getattr(cls, "count_idx", None))

    def test_replace_meta_fields_exists(self):
        """验证 `测试 replace meta fields 存在` 场景的行为与断言结果保持一致。"""
        cls = _resolve_os_connection_class()
        assert callable(getattr(cls, "replace_meta_fields", None))


class TestCreateDocMetaIdx:
    """归类 `TestCreateDocMetaIdx` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_true_when_index_already_exists(self):
        """验证 `测试 返回 true when index already 存在` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        with patch.object(_resolve_os_connection_class(), "index_exist", return_value=True) as exist:
            assert conn.create_doc_meta_idx("ragflow_doc_meta_t1") is True
        exist.assert_called_once_with("ragflow_doc_meta_t1", "")

    def test_creates_index_with_doc_meta_mapping(self):
        """验证 `测试 创建 index with doc meta mapping` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        fake_indices = MagicMock()
        fake_indices.create.return_value = {"acknowledged": True}
        cls = _resolve_os_connection_class()

        with (
            patch.object(cls, "index_exist", return_value=False),
            patch("rag.utils.opensearch_conn.os.path.exists", return_value=True),
            patch(
                "rag.utils.opensearch_conn.open",
                new=_open_returning_payload(
                    {
                        "settings": {"index": {"number_of_shards": 2}},
                        "mappings": {"properties": {"meta_fields": {"type": "object"}}},
                    }
                ),
                create=True,
            ),
            patch("opensearchpy.client.IndicesClient", return_value=fake_indices),
        ):
            result = conn.create_doc_meta_idx("ragflow_doc_meta_t1")

        assert result == {"acknowledged": True}
        fake_indices.create.assert_called_once()
        kwargs = fake_indices.create.call_args.kwargs
        assert kwargs["index"] == "ragflow_doc_meta_t1"
        body = kwargs["body"]
        assert "settings" in body and "mappings" in body
        assert body["mappings"]["properties"]["meta_fields"]["type"] == "object"

    def test_returns_false_when_mapping_file_missing(self):
        """验证 `测试 返回 false when mapping 文件 missing` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        cls = _resolve_os_connection_class()
        with patch.object(cls, "index_exist", return_value=False), patch("rag.utils.opensearch_conn.os.path.exists", return_value=False):
            assert conn.create_doc_meta_idx("ragflow_doc_meta_t1") is False

    def test_returns_false_when_create_call_explodes(self):
        """验证 `测试 返回 false when 创建 调用 explodes` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        cls = _resolve_os_connection_class()
        fake_indices = MagicMock()
        fake_indices.create.side_effect = RuntimeError("opensearch unreachable")

        with (
            patch.object(cls, "index_exist", return_value=False),
            patch("rag.utils.opensearch_conn.os.path.exists", return_value=True),
            patch(
                "rag.utils.opensearch_conn.open",
                new=_open_returning_payload({"settings": {}, "mappings": {}}),
                create=True,
            ),
            patch("opensearchpy.client.IndicesClient", return_value=fake_indices),
        ):
            assert conn.create_doc_meta_idx("ragflow_doc_meta_t1") is False


class TestRefreshIdx:
    """归类 `TestRefreshIdx` 相关的测试场景，便于集中阅读断言意图。"""
    def test_calls_indices_refresh(self):
        """验证 `测试 调用次数 indices refresh` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        assert conn.refresh_idx("ragflow_doc_meta_t1") is True
        conn.os.indices.refresh.assert_called_once_with(index="ragflow_doc_meta_t1")

    def test_returns_false_on_not_found(self):
        """验证 `测试 返回 false on 不 found` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.indices.refresh.side_effect = opensearchpy.NotFoundError(404, "index_not_found_exception", {})
        assert conn.refresh_idx("missing_idx") is False

    def test_swallows_other_errors_and_returns_false(self):
        """验证 `测试 swallows 其他 错误 并且 返回 false` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.indices.refresh.side_effect = RuntimeError("transient")
        assert conn.refresh_idx("ragflow_doc_meta_t1") is False


class TestCountIdx:
    """归类 `TestCountIdx` 相关的测试场景，便于集中阅读断言意图。"""
    def test_returns_count_value(self):
        """验证 `测试 返回 计数 值` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.count.return_value = {"count": 42}
        assert conn.count_idx("ragflow_doc_meta_t1") == 42
        conn.os.count.assert_called_once_with(index="ragflow_doc_meta_t1")

    def test_missing_index_reads_as_zero(self):
        """验证 `测试 missing index reads 作为 zero` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.count.side_effect = opensearchpy.NotFoundError(404, "index_not_found_exception", {})
        assert conn.count_idx("ragflow_doc_meta_t1") == 0

    def test_other_failure_returns_negative_one(self):
        """验证 `测试 其他 failure 返回 negative 一次` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.count.side_effect = RuntimeError("bad")
        assert conn.count_idx("ragflow_doc_meta_t1") == -1


class TestReplaceMetaFields:
    """归类 `TestReplaceMetaFields` 相关的测试场景，便于集中阅读断言意图。"""
    def test_emits_full_assignment_script(self):
        """验证 `测试 emits full assignment script` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.update.return_value = {"_id": "doc-1", "result": "updated"}
        meta = {"author": "alice", "year": 2026}

        ok = conn.replace_meta_fields("ragflow_doc_meta_t1", "doc-1", meta)

        assert ok is True
        conn.os.update.assert_called_once()
        kwargs = conn.os.update.call_args.kwargs
        assert kwargs["index"] == "ragflow_doc_meta_t1"
        assert kwargs["id"] == "doc-1"
        assert kwargs["refresh"] is True
        body = kwargs["body"]
        # 必须 meta_fields,
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert body["script"]["source"] == "ctx._source.meta_fields = params.meta_fields"
        assert body["script"]["params"]["meta_fields"] == meta

    def test_returns_false_when_doc_missing(self):
        """验证 `测试 返回 false when doc missing` 场景的行为与断言结果保持一致。"""
        conn = _make_os_connection()
        conn.os.update.side_effect = opensearchpy.NotFoundError(404, "document_missing_exception", {})
        assert conn.replace_meta_fields("ragflow_doc_meta_t1", "absent", {"a": 1}) is False
