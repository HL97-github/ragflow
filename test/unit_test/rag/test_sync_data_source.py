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
本模块收集 `test/unit_test/rag/test_sync_data_source.py` 的单元测试，围绕 `sync 数据 source` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib
import importlib.util
import os
import sys
import types
import warnings
from datetime import datetime, timezone

import pytest

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)


def _install_cv2_stub_if_unavailable():
    """执行 `install cv2 桩对象 如果 unavailable` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    try:
        importlib.import_module("cv2")
        return
    except Exception:
        pass

    stub = types.ModuleType("cv2")
    stub.INTER_LINEAR = 1
    stub.INTER_CUBIC = 2
    stub.BORDER_CONSTANT = 0
    stub.BORDER_REPLICATE = 1

    def _missing(*_args, **_kwargs):
        """执行 `missing` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise RuntimeError("cv2 runtime call is unavailable in this test environment")

    def _module_getattr(name):
        """执行 `模块 getattr` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if name.isupper():
            return 0
        return _missing

    stub.__getattr__ = _module_getattr
    sys.modules["cv2"] = stub


def _install_xgboost_stub_if_unavailable():
    """执行 `install xgboost 桩对象 如果 unavailable` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if "xgboost" in sys.modules:
        return
    if importlib.util.find_spec("xgboost") is not None:
        return
    sys.modules["xgboost"] = types.ModuleType("xgboost")


def _install_ollama_stub():
    """执行 `install ollama 桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    stub = types.ModuleType("ollama")

    class _DummyClient:
        """定义 `DummyClient` 相关的测试辅助类型，服务当前单元测试。"""
        def __init__(self, *_args, **_kwargs):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

    stub.Client = _DummyClient
    sys.modules["ollama"] = stub


for proxy_key in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
    os.environ.pop(proxy_key, None)

_install_cv2_stub_if_unavailable()
_install_xgboost_stub_if_unavailable()
_install_ollama_stub()

sync_data_source = importlib.import_module("rag.svr.sync_data_source")


class _FakeSync(sync_data_source.SyncBase):
    """提供 `FakeSync` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    SOURCE_NAME = "fake"

    def __init__(self, generate_output):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        super().__init__({})
        self._generate_output = generate_output

    async def _generate(self, task: dict):
        """异步执行 `generate` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._generate_output


def _make_fake_doc(doc_id="doc-1", updated_at=None):
    """构造 `make 伪造 doc` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return types.SimpleNamespace(
        id=doc_id,
        semantic_identifier=doc_id,
        extension=".txt",
        size_bytes=1,
        doc_updated_at=updated_at or datetime(2026, 1, 1, tzinfo=timezone.utc),
        blob=b"x",
        metadata=None,
    )


def _make_task():
    """构造 `make task` 所需的测试数据或替身对象，便于复用场景搭建。"""
    return {
        "id": "task-1",
        "connector_id": "connector-1",
        "kb_id": "kb-1",
        "tenant_id": "tenant-1",
        "poll_range_start": None,
        "auto_parse": False,
    }


def _patch_common_dependencies(monkeypatch):
    """封装 `补丁 通用 dependencies` 相关补丁过程，方便测试时按需启用。"""
    monkeypatch.setattr(
        sync_data_source.DocumentService,
        "list_doc_headers_by_kb_and_source_type",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "done",
        lambda *_args, **_kwargs: None,
    )


@pytest.mark.asyncio
@pytest.mark.p2
async def test_run_task_logic_skips_empty_sync_batches(monkeypatch):
    """验证 `测试 运行 task logic skips empty sync 分批` 场景的行为与断言结果保持一致。"""
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: pytest.fail("increase_docs should not be called for empty batches"),
    )
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: pytest.fail("get_by_id should not be called for empty batches"),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: pytest.fail("duplicate_and_parse should not be called for empty batches"),
    )

    await _FakeSync(iter(([],)))._run_task_logic(_make_task())


@pytest.mark.asyncio
@pytest.mark.p2
async def test_run_task_logic_skips_multiple_empty_sync_batches(monkeypatch):
    """验证 `测试 运行 task logic skips multiple empty sync 分批` 场景的行为与断言结果保持一致。"""
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: pytest.fail("increase_docs should not be called for empty batches"),
    )
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: pytest.fail("get_by_id should not be called for empty batches"),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: pytest.fail("duplicate_and_parse should not be called for empty batches"),
    )

    await _FakeSync(
        iter(
            (
                [],
                [],
            )
        )
    )._run_task_logic(_make_task())


@pytest.mark.asyncio
@pytest.mark.p2
async def test_run_prune_task_logic_cleans_up_for_empty_snapshot(monkeypatch):
    """验证 `测试 运行 prune task logic cleans up 用于 empty snapshot` 场景的行为与断言结果保持一致。"""
    cleanup_calls = []

    _patch_common_dependencies(monkeypatch)

    def _fake_cleanup(*args, **kwargs):
        """提供 `伪造 清理` 的测试替身逻辑，减少外部依赖干扰。"""
        cleanup_calls.append((args, kwargs))
        return 1, []

    monkeypatch.setattr(
        sync_data_source.ConnectorService,
        "cleanup_stale_documents_for_task",
        _fake_cleanup,
    )

    task = {**_make_task(), "task_type": sync_data_source.ConnectorTaskType.PRUNE}
    sync = _FakeSync(iter(()))
    sync.conf["sync_deleted_files"] = True
    sync.connector = types.SimpleNamespace(retrieve_all_slim_docs_perm_sync=lambda: iter(([],)))

    await sync._run_task_logic(task)

    assert cleanup_calls == [
        (
            (
                "task-1",
                "connector-1",
                "kb-1",
                "tenant-1",
                [],
            ),
            {},
        )
    ]


@pytest.mark.asyncio
@pytest.mark.p2
async def test_run_prune_task_logic_cleans_up_for_non_empty_snapshot(monkeypatch):
    """验证 `测试 运行 prune task logic cleans up 用于 non empty snapshot` 场景的行为与断言结果保持一致。"""
    cleanup_calls = []

    _patch_common_dependencies(monkeypatch)

    def _fake_cleanup(*args, **kwargs):
        """提供 `伪造 清理` 的测试替身逻辑，减少外部依赖干扰。"""
        cleanup_calls.append((args, kwargs))
        return 2, []

    monkeypatch.setattr(
        sync_data_source.ConnectorService,
        "cleanup_stale_documents_for_task",
        _fake_cleanup,
    )

    file_list = [types.SimpleNamespace(id="doc-1")]
    task = {**_make_task(), "task_type": sync_data_source.ConnectorTaskType.PRUNE}
    sync = _FakeSync(iter(()))
    sync.conf["sync_deleted_files"] = True
    sync.connector = types.SimpleNamespace(retrieve_all_slim_docs_perm_sync=lambda: iter((file_list,)))

    await sync._run_task_logic(task)

    assert cleanup_calls == [
        (
            (
                "task-1",
                "connector-1",
                "kb-1",
                "tenant-1",
                file_list,
            ),
            {},
        )
    ]


class _FakeRDBMSConnector:
    """提供 `FakeRDBMSConnector` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    instance = None

    def __init__(
        self,
        db_type,
        host,
        port,
        database,
        query,
        content_columns,
        metadata_columns=None,
        id_column=None,
        timestamp_column=None,
        batch_size=2,
    ):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.db_type = db_type
        self.host = host
        self.port = port
        self.database = database
        self.query = query
        self.content_columns = content_columns
        self.metadata_columns = metadata_columns
        self.id_column = id_column
        self.timestamp_column = timestamp_column
        self.batch_size = batch_size
        self.load_from_state_called = False
        self.retrieve_all_slim_docs_perm_sync_called = False
        self.prepare_sync_state_called = False
        self.load_from_cursor_range_called = False
        self.persist_sync_state_called = False
        self._pending_sync_cursor_value = None
        _FakeRDBMSConnector.instance = self

    def load_credentials(self, credentials):
        """执行 `加载 credentials` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.credentials = credentials

    def validate_connector_settings(self):
        """执行 `validate connector settings` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None

    def prepare_sync_state(self, connector_id, config):
        """执行 `prepare sync state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.prepare_sync_state_called = True
        self.prepare_sync_state_args = (connector_id, config)

    def get_saved_sync_cursor_value(self):
        """执行 `get saved sync cursor 值` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None

    def retrieve_all_slim_docs_perm_sync(self, callback=None):
        """执行 `retrieve 全部 slim docs perm sync` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        del callback
        self.retrieve_all_slim_docs_perm_sync_called = True
        yield [types.SimpleNamespace(id="row-1")]

    def load_from_state(self):
        """执行 `加载 从 state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.load_from_state_called = True
        return iter((["full-sync"],))

    def load_from_cursor_range(self, start_value=None, start_id=None, end_value=None):
        """执行 `加载 从 cursor range` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.load_from_cursor_range_called = True
        return iter(([_make_fake_doc("incremental-doc")],))

    def persist_sync_state(self):
        """执行 `persist sync state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.persist_sync_state_called = True


@pytest.mark.asyncio
@pytest.mark.p2
async def test_rdbms_generate_keeps_deleted_file_snapshot_without_timestamp_column(monkeypatch):
    """验证 `测试 rdbms generate keeps deleted 文件 snapshot 不依赖 timestamp column` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "RDBMSConnector", _FakeRDBMSConnector)

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.MySQL(
        {
            "host": "localhost",
            "port": 3306,
            "database": "db",
            "query": "SELECT * FROM t",
            "content_columns": "name",
            "credentials": {"username": "u", "password": "p"},
            "sync_deleted_files": True,
        }
    )

    document_generator = await sync._generate(task)
    connector = _FakeRDBMSConnector.instance

    assert connector is not None
    assert connector.load_from_state_called is True
    assert connector.load_from_cursor_range_called is False
    file_list = sync._collect_prune_snapshot(task)
    assert connector.retrieve_all_slim_docs_perm_sync_called is True
    assert file_list is not None
    assert [doc.id for doc in file_list] == ["row-1"]
    assert list(document_generator) == [["full-sync"]]


@pytest.mark.asyncio
@pytest.mark.p2
async def test_rdbms_cursor_persists_only_after_success(monkeypatch):
    """验证 `测试 rdbms cursor persists 仅 之后 success` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "RDBMSConnector", _FakeRDBMSConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: ([], ["parsed-doc-id"]),
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.MySQL(
        {
            "host": "localhost",
            "port": 3306,
            "database": "db",
            "query": "SELECT * FROM t",
            "content_columns": "name",
            "timestamp_column": "ts",
            "credentials": {"username": "u", "password": "p"},
            "sync_deleted_files": False,
        }
    )

    await sync._run_task_logic(task)

    connector = _FakeRDBMSConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is True


@pytest.mark.asyncio
@pytest.mark.p2
async def test_rdbms_cursor_does_not_persist_when_parse_returns_errors(monkeypatch):
    """验证 `测试 rdbms cursor 会 不 persist when parse 返回 错误` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "RDBMSConnector", _FakeRDBMSConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )

    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: (["parse error"], ["parsed-doc-id"]),
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.MySQL(
        {
            "host": "localhost",
            "port": 3306,
            "database": "db",
            "query": "SELECT * FROM t",
            "content_columns": "name",
            "timestamp_column": "ts",
            "credentials": {"username": "u", "password": "p"},
            "sync_deleted_files": False,
        }
    )

    await sync._run_task_logic(task)

    connector = _FakeRDBMSConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is False


@pytest.mark.asyncio
@pytest.mark.p2
async def test_rdbms_cursor_does_not_persist_when_batch_is_skipped(monkeypatch):
    """验证 `测试 rdbms cursor 会 不 persist when 批量 是 skipped` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "RDBMSConnector", _FakeRDBMSConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )

    def _raise_in_duplicate_and_parse(*_args, **_kwargs):
        """执行 `raise 在 duplicate 并且 parse` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise RuntimeError("batch failed")

    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        _raise_in_duplicate_and_parse,
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.MySQL(
        {
            "host": "localhost",
            "port": 3306,
            "database": "db",
            "query": "SELECT * FROM t",
            "content_columns": "name",
            "timestamp_column": "ts",
            "credentials": {"username": "u", "password": "p"},
            "sync_deleted_files": False,
        }
    )

    await sync._run_task_logic(task)

    connector = _FakeRDBMSConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is False


class _FakeBigQueryConnector:
    """提供 `FakeBigQueryConnector` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    instance = None

    def __init__(
        self,
        project_id,
        dataset_id=None,
        table_id=None,
        location=None,
        query="",
        content_columns="",
        metadata_columns=None,
        id_column=None,
        timestamp_column=None,
        batch_size=2,
        page_size=1000,
        maximum_bytes_billed=None,
        job_timeout_ms=None,
        use_query_cache=True,
    ):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.table_id = table_id
        self.query = query
        self.content_columns = content_columns
        self.timestamp_column = timestamp_column
        self.batch_size = batch_size
        self.load_from_state_called = False
        self.load_from_cursor_range_called = False
        self.retrieve_all_slim_docs_perm_sync_called = False
        self.prepare_sync_state_called = False
        self.persist_sync_state_called = False
        self._pending_sync_cursor_value = None
        _FakeBigQueryConnector.instance = self

    def load_credentials(self, credentials):
        """执行 `加载 credentials` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.credentials = credentials

    def validate_connector_settings(self):
        """执行 `validate connector settings` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None

    def prepare_sync_state(self, connector_id, config):
        """执行 `prepare sync state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.prepare_sync_state_called = True
        self.prepare_sync_state_args = (connector_id, config)

    def get_saved_sync_cursor_value(self):
        """执行 `get saved sync cursor 值` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None

    def retrieve_all_slim_docs_perm_sync(self, callback=None):
        """执行 `retrieve 全部 slim docs perm sync` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        del callback
        self.retrieve_all_slim_docs_perm_sync_called = True
        yield [types.SimpleNamespace(id="bq-row-1")]

    def load_from_state(self):
        """执行 `加载 从 state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.load_from_state_called = True
        return iter((["full-sync"],))

    def load_from_cursor_range(self, start_value=None, start_id=None, end_value=None):
        """执行 `加载 从 cursor range` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.load_from_cursor_range_called = True
        return iter(([_make_fake_doc("bq-incremental-doc")],))

    def persist_sync_state(self):
        """执行 `persist sync state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.persist_sync_state_called = True


def _bigquery_conf(**overrides):
    """执行 `bigquery conf` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    conf = {
        "project_id": "proj",
        "dataset_id": "ds",
        "table_id": "tbl",
        "content_columns": "name",
        "credentials": {"service_account_json": "{}"},
        "sync_deleted_files": False,
    }
    conf.update(overrides)
    return conf


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_generate_full_sync_on_first_run(monkeypatch):
    """验证 `测试 bigquery generate full sync on first 运行` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": None,
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf())

    document_generator = await sync._generate(task)
    connector = _FakeBigQueryConnector.instance

    assert connector is not None
    assert connector.prepare_sync_state_called is True
    assert connector.load_from_state_called is True
    assert connector.load_from_cursor_range_called is False
    assert list(document_generator) == [["full-sync"]]


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_generate_incremental_cursor_path(monkeypatch):
    """验证 `测试 bigquery generate incremental cursor 路径` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf(timestamp_column="updated_at"))

    document_generator = await sync._generate(task)
    connector = _FakeBigQueryConnector.instance

    assert connector is not None
    assert connector.load_from_cursor_range_called is True
    assert connector.load_from_state_called is False
    assert [doc.id for doc in list(document_generator)[0]] == ["bq-incremental-doc"]


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_cursor_persists_only_after_success(monkeypatch):
    """验证 `测试 bigquery cursor persists 仅 之后 success` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: ([], ["parsed-doc-id"]),
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf(timestamp_column="updated_at"))

    await sync._run_task_logic(task)

    connector = _FakeBigQueryConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is True


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_cursor_does_not_persist_when_parse_returns_errors(monkeypatch):
    """验证 `测试 bigquery cursor 会 不 persist when parse 返回 错误` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )

    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        lambda *_args, **_kwargs: (["parse error"], ["parsed-doc-id"]),
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf(timestamp_column="updated_at"))

    await sync._run_task_logic(task)

    connector = _FakeBigQueryConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is False


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_cursor_does_not_persist_when_batch_is_skipped(monkeypatch):
    """验证 `测试 bigquery cursor 会 不 persist when 批量 是 skipped` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)
    _patch_common_dependencies(monkeypatch)
    monkeypatch.setattr(
        sync_data_source.KnowledgebaseService,
        "get_by_id",
        lambda *_args, **_kwargs: (True, object()),
    )
    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "increase_docs",
        lambda *_args, **_kwargs: None,
    )

    def _raise_in_duplicate_and_parse(*_args, **_kwargs):
        """执行 `raise 在 duplicate 并且 parse` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        raise RuntimeError("batch failed")

    monkeypatch.setattr(
        sync_data_source.SyncLogsService,
        "duplicate_and_parse",
        _raise_in_duplicate_and_parse,
    )

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf(timestamp_column="updated_at"))

    await sync._run_task_logic(task)

    connector = _FakeBigQueryConnector.instance
    assert connector is not None
    assert connector.persist_sync_state_called is False


@pytest.mark.asyncio
@pytest.mark.p2
async def test_bigquery_collect_prune_snapshot_when_enabled(monkeypatch):
    """验证 `测试 bigquery collect prune snapshot when enabled` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "BigQueryConnector", _FakeBigQueryConnector)

    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": None,
        "skip_connection_log": True,
    }
    sync = sync_data_source.BigQuery(_bigquery_conf(sync_deleted_files=True))

    await sync._generate(task)
    file_list = sync._collect_prune_snapshot(task)
    connector = _FakeBigQueryConnector.instance

    assert connector.retrieve_all_slim_docs_perm_sync_called is True
    assert [doc.id for doc in file_list] == ["bq-row-1"]


class _FakeDropboxConnector:
    """提供 `FakeDropboxConnector` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    instance = None

    def __init__(self, batch_size):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.batch_size = batch_size
        self.credentials = None
        self.retrieve_all_slim_docs_perm_sync_called = False
        self.snapshot_called_before_poll = None
        self.poll_source_call = None
        self.load_from_state_called = False
        self.poll_source_called = False
        _FakeDropboxConnector.instance = self

    def load_credentials(self, credentials):
        """执行 `加载 credentials` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.credentials = credentials

    def retrieve_all_slim_docs_perm_sync(self, callback=None):
        """执行 `retrieve 全部 slim docs perm sync` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        del callback
        self.retrieve_all_slim_docs_perm_sync_called = True
        self.snapshot_called_before_poll = not self.poll_source_called
        yield [types.SimpleNamespace(id="dropbox:id-1")]
        yield [types.SimpleNamespace(id="dropbox:id-2")]

    def poll_source(self, start, end):
        """执行 `poll source` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.poll_source_called = True
        self.poll_source_call = (start, end)
        return iter((["poll-sync"],))

    def load_from_state(self):
        """执行 `加载 从 state` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.load_from_state_called = True
        return iter((["full-sync"],))


@pytest.mark.asyncio
@pytest.mark.p2
async def test_dropbox_generate_returns_snapshot_when_sync_deleted_enabled(monkeypatch):
    """验证 `测试 dropbox generate 返回 snapshot when sync deleted enabled` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "DropboxConnector", _FakeDropboxConnector)
    poll_start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    task = {
        **_make_task(),
        "reindex": "0",
        "poll_range_start": poll_start,
        "skip_connection_log": True,
    }
    sync = sync_data_source.Dropbox(
        {
            "batch_size": 2,
            "sync_deleted_files": True,
            "credentials": {"dropbox_access_token": "token-1"},
        }
    )

    document_generator = await sync._generate(task)
    connector = _FakeDropboxConnector.instance

    assert list(document_generator) == [["poll-sync"]]
    file_list = sync._collect_prune_snapshot(task)
    assert [doc.id for doc in file_list] == ["dropbox:id-1", "dropbox:id-2"]
    assert connector.credentials == {"dropbox_access_token": "token-1"}
    assert connector.retrieve_all_slim_docs_perm_sync_called is True
    assert connector.snapshot_called_before_poll is False
    assert connector.poll_source_call[0] == poll_start.timestamp()
    assert connector.poll_source_call[1] >= poll_start.timestamp()


@pytest.mark.asyncio
@pytest.mark.p2
async def test_dropbox_generate_skips_snapshot_for_full_reindex(monkeypatch):
    """验证 `测试 dropbox generate skips snapshot 用于 full reindex` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(sync_data_source, "DropboxConnector", _FakeDropboxConnector)
    task = {
        **_make_task(),
        "reindex": "1",
        "poll_range_start": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "skip_connection_log": True,
    }
    sync = sync_data_source.Dropbox(
        {
            "batch_size": 2,
            "sync_deleted_files": True,
            "credentials": {"dropbox_access_token": "token-1"},
        }
    )

    document_generator = await sync._generate(task)
    connector = _FakeDropboxConnector.instance

    assert list(document_generator) == [["full-sync"]]
    assert connector.load_from_state_called is True
    file_list = sync._collect_prune_snapshot(task)
    assert [doc.id for doc in file_list] == ["dropbox:id-1", "dropbox:id-2"]
    assert connector.retrieve_all_slim_docs_perm_sync_called is True
    assert connector.poll_source_called is False
