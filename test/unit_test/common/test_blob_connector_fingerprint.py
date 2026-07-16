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
本模块收集 `test/unit_test/common/test_blob_connector_fingerprint.py` 的单元测试，围绕 `blob connector fingerprint` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import pytest
import xxhash


def _load_blob_connector_module():
    """执行 `加载 blob connector 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]
    package_name = "common.data_source"
    saved_modules = {name: module for name, module in sys.modules.items() if name == package_name or name.startswith(f"{package_name}.")}
    package_stub = ModuleType(package_name)
    package_stub.__path__ = [str(repo_root / "common" / "data_source")]
    sys.modules[package_name] = package_stub

    try:
        spec = importlib.util.spec_from_file_location(
            "_blob_connector_under_test",
            repo_root / "common" / "data_source" / "blob_connector.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in list(sys.modules):
            if name == package_name or name.startswith(f"{package_name}."):
                if name in saved_modules:
                    sys.modules[name] = saved_modules[name]
                else:
                    sys.modules.pop(name, None)


blob_connector = _load_blob_connector_module()
BlobStorageConnector = blob_connector.BlobStorageConnector
_normalize_etag = blob_connector._normalize_etag


# ---------------------------------------------------------------------------
# 伪造 S3 通过 一个
# ---------------------------------------------------------------------------


class _FakePaginator:
    """提供 `FakePaginator` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, pages: list[dict]) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._pages = pages

    def paginate(self, **_kwargs):
        """执行 `paginate` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        for page in self._pages:
            yield page


class _FakeS3Client:
    """提供 `FakeS3Client` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, objects: list[dict]) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._objects = objects
        self.get_object_calls: list[tuple[str, str]] = []
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        self._paginator = _FakePaginator([{"Contents": list(objects)}])

    def get_paginator(self, name: str):
        """执行 `get paginator` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        assert name == "list_objects_v2"
        return self._paginator

    def list_objects_v2(self, **_kwargs):
        """执行 `列表 objects v2` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {"Contents": self._objects, "KeyCount": len(self._objects)}

    def get_object(self, Bucket: str, Key: str):  # noqa: N803  (boto3 API)
        """执行 `get 对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.get_object_calls.append((Bucket, Key))
        body_text = f"body-of-{Key}".encode()
        return {
            "Body": _FakeBody(body_text),
            "ContentLength": len(body_text),
        }


class _FakeBody:
    """提供 `FakeBody` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def __init__(self, payload: bytes) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._payload = payload

    def read(self) -> bytes:
        """执行 `read` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._payload

    def iter_chunks(self, chunk_size: int = 65536):
        """执行 `iter 分块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        for i in range(0, len(self._payload), chunk_size):
            yield self._payload[i : i + chunk_size]

    def close(self) -> None:
        """执行 `关闭` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None


def _make_connector(s3_client) -> BlobStorageConnector:
    """构造 `make connector` 所需的测试数据或替身对象，便于复用场景搭建。"""
    connector = BlobStorageConnector(bucket_type="s3", bucket_name="test-bucket")
    connector.s3_client = s3_client
    return connector


def _s3_object(key: str, etag: str, size: int = 12) -> dict:
    """执行 `s3 对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return {
        "Key": key,
        "ETag": f'"{etag}"',
        "LastModified": datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
        "Size": size,
    }


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def test_normalize_etag_returns_32_char_hex_for_singlepart_etag():
    """验证 `测试 normalize etag 返回 32 char hex 用于 singlepart etag` 场景的行为与断言结果保持一致。"""
    fp = _normalize_etag('"d41d8cd98f00b204e9800998ecf8427e"')
    assert fp is not None
    assert len(fp) == 32
    assert all(c in "0123456789abcdef" for c in fp)


def test_normalize_etag_returns_32_char_hex_for_multipart_etag():
    """验证 `测试 normalize etag 返回 32 char hex 用于 multipart etag` 场景的行为与断言结果保持一致。"""
    fp = _normalize_etag('"d41d8cd98f00b204e9800998ecf8427e-7"')
    assert fp is not None
    assert len(fp) == 32


def test_normalize_etag_is_deterministic():
    """验证 `测试 normalize etag 是 稳定可复现` 场景的行为与断言结果保持一致。"""
    raw = '"abc123def456abc123def456abc123de"'
    assert _normalize_etag(raw) == _normalize_etag(raw)


def test_normalize_etag_strips_quotes_so_quoted_and_unquoted_match():
    """验证 `测试 normalize etag strips quotes 从而 quoted 并且 unquoted match` 场景的行为与断言结果保持一致。"""
    quoted = '"d41d8cd98f00b204e9800998ecf8427e"'
    unquoted = "d41d8cd98f00b204e9800998ecf8427e"
    assert _normalize_etag(quoted) == _normalize_etag(unquoted)


def test_normalize_etag_returns_none_for_empty_input():
    """验证 `测试 normalize etag 返回 none 用于 empty 输入` 场景的行为与断言结果保持一致。"""
    assert _normalize_etag("") is None
    assert _normalize_etag(None) is None


def test_list_keys_yields_one_keyrecord_per_object_with_fingerprint():
    """验证 `测试 列表 keys yields 一次 keyrecord 按 对象 with fingerprint` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client(
        [
            _s3_object("foo.txt", "etag-foo"),
            _s3_object("bar/baz.txt", "etag-baz"),
        ]
    )
    connector = _make_connector(s3)

    records = list(connector.list_keys())

    assert len(records) == 2
    assert {r.key for r in records} == {
        "BlobType.S3:test-bucket:foo.txt",
        "BlobType.S3:test-bucket:bar/baz.txt",
    }
    for record in records:
        assert record.fingerprint is not None
        assert len(record.fingerprint) == 32
        assert record.deleted is False


def test_list_keys_does_not_call_get_object():
    """验证 `测试 列表 keys 会 不 调用 get 对象` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-foo")])
    connector = _make_connector(s3)

    list(connector.list_keys())

    assert s3.get_object_calls == []


def test_list_keys_skips_directory_placeholder_keys():
    """验证 `测试 列表 keys skips directory placeholder keys` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client(
        [
            _s3_object("real-file.txt", "etag-real"),
            _s3_object("folder/", "etag-folder"),
        ]
    )
    connector = _make_connector(s3)

    keys = [r.key for r in connector.list_keys()]

    assert keys == ["BlobType.S3:test-bucket:real-file.txt"]


def test_get_value_returns_document_with_fingerprint_set():
    """验证 `测试 get 值 返回 document with fingerprint set` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-foo")])
    connector = _make_connector(s3)
    [record] = list(connector.list_keys())

    doc = connector.get_value(record.key)

    assert doc.id == "BlobType.S3:test-bucket:foo.txt"
    assert doc.fingerprint == record.fingerprint
    assert doc.fingerprint == xxhash.xxh128(b"etag-foo").hexdigest()


def test_get_value_calls_get_object_exactly_once_per_key():
    """验证 `测试 get 值 调用次数 get 对象 完整地 once 按 key` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-foo")])
    connector = _make_connector(s3)
    [record] = list(connector.list_keys())

    connector.get_value(record.key)

    assert s3.get_object_calls == [("test-bucket", "foo.txt")]


def test_get_value_raises_keyerror_when_called_before_list_keys():
    """验证 `测试 get 值 raises keyerror when called 之前 列表 keys` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-foo")])
    connector = _make_connector(s3)

    with pytest.raises(KeyError):
        connector.get_value("BlobType.S3:test-bucket:foo.txt")


def test_singlepart_and_multipart_etags_yield_different_fingerprints():
    """验证 `测试 singlepart 并且 multipart etags yield different fingerprints` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client(
        [
            _s3_object("a.bin", "d41d8cd98f00b204e9800998ecf8427e"),
            _s3_object("b.bin", "d41d8cd98f00b204e9800998ecf8427e-3"),
        ]
    )
    connector = _make_connector(s3)

    records = list(connector.list_keys())

    assert records[0].fingerprint != records[1].fingerprint


def test_fingerprint_stable_across_repeated_listings():
    """验证 `测试 fingerprint stable across repeated listings` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-stable")])
    connector = _make_connector(s3)

    fp_first = next(connector.list_keys()).fingerprint
    fp_second = next(connector.list_keys()).fingerprint

    assert fp_first == fp_second


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 是 不
# ---------------------------------------------------------------------------


def test_orchestrator_pattern_skips_get_object_when_fingerprint_matches():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 在 测试
    """验证 `测试 orchestrator pattern skips get 对象 when fingerprint matches` 场景的行为与断言结果保持一致。"""
    s3 = _FakeS3Client(
        [
            _s3_object("static.txt", "etag-static"),
            _s3_object("modified.txt", "etag-modified"),
        ]
    )
    connector = _make_connector(s3)

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 这里 是
    listed = list(connector.list_keys())
    static_record = next(r for r in listed if r.key.endswith(":static.txt"))
    modified_record = next(r for r in listed if r.key.endswith(":modified.txt"))
    persisted = {
        static_record.key: static_record.fingerprint,
        modified_record.key: "stale-fingerprint",
    }

    # 重置 调用 从而 仅 计数 对象 在
    s3.get_object_calls = []

    fetched = []
    for record in connector.list_keys():
        if record.fingerprint and persisted.get(record.key) == record.fingerprint:
            continue
        fetched.append(connector.get_value(record.key))

    assert [doc.id for doc in fetched] == ["BlobType.S3:test-bucket:modified.txt"]
    assert s3.get_object_calls == [("test-bucket", "modified.txt")]


def test_orchestrator_pattern_skips_deleted_records_without_calling_get_value():
    """验证 `测试 orchestrator pattern skips deleted records 不依赖 calling get 值` 场景的行为与断言结果保持一致。"""
    KeyRecord = blob_connector.KeyRecord

    s3 = _FakeS3Client([_s3_object("foo.txt", "etag-foo")])
    connector = _make_connector(s3)

    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    deleted_record = KeyRecord(
        key="BlobType.S3:test-bucket:gone.txt",
        fingerprint=None,
        deleted=True,
    )

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    fetched = []
    for record in [deleted_record]:
        if record.deleted:
            continue
        fetched.append(connector.get_value(record.key))

    assert fetched == []
    assert s3.get_object_calls == []
