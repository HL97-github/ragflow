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
本模块收集 `test/unit_test/data_source/test_sharepoint_connector_unit.py` 的单元测试，围绕 `sharepoint connector unit` 相关行为组织断言。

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


def _load_sharepoint_connector_module():
    """执行 `加载 sharepoint connector 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]
    package_name = "common.data_source"
    saved_modules = {name: module for name, module in sys.modules.items() if name == package_name or name.startswith(f"{package_name}.")}
    package_stub = ModuleType(package_name)
    package_stub.__path__ = [str(repo_root / "common" / "data_source")]
    sys.modules[package_name] = package_stub

    try:
        spec = importlib.util.spec_from_file_location(
            "_sharepoint_connector_under_test",
            repo_root / "common" / "data_source" / "sharepoint_connector.py",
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


sharepoint_connector = _load_sharepoint_connector_module()
SharePointConnector = sharepoint_connector.SharePointConnector


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _Query:
    """定义 `Query` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, value):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._value = value

    def execute_query(self):
        """执行 `execute 查询` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._value


class _Content:
    """定义 `Content` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, value: bytes):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.value = value

    def execute_query(self):
        """执行 `execute 查询` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self


class _FakeDriveItem:
    """提供 `FakeDriveItem` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, item_id, name=None, content=None, modified=None, children=None, size=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.id = item_id
        self.name = name
        self.web_url = f"https://contoso.sharepoint.com/{item_id}"
        self.last_modified_datetime = modified
        self._content = content
        self._children = children or []
        self.properties = {}
        if children is not None:
            self.properties["folder"] = {"childCount": len(children)}
        else:
            self.properties["file"] = {"mimeType": "text/plain"}
        if size is not None:
            self.properties["size"] = size

    @property
    def children(self):
        """执行 `children` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _FakeDrivesAccessor(self._children)

    def get_content(self):
        """执行 `get content` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Content(self._content)


class _FakeDrive:
    """提供 `FakeDrive` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, name, root, drive_id=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.name = name
        self.root = root
        self.id = drive_id or f"drive-{name}"
        self.properties = {"name": name, "id": self.id}


class _FakeDrivesAccessor:
    """提供 `FakeDrivesAccessor` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, drives):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._drives = drives

    def get(self):
        """执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Query(self._drives)


class _FakeSite:
    """提供 `FakeSite` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, drives):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.drives = _FakeDrivesAccessor(drives)

    def __bool__(self):
        """执行 `bool` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return True


class _FakeSitesAccessor:
    """提供 `FakeSitesAccessor` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, site):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._site = site

    def get_by_url(self, url):
        """执行 `get by url` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Query(self._site)


class _FakeGraphClient:
    """提供 `FakeGraphClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, site):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.sites = _FakeSitesAccessor(site)


def _build_connector_with_tree():
    """执行 `构造 connector with tree` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    jan = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    feb = datetime(2026, 2, 1, 12, tzinfo=timezone.utc)

    readme = _FakeDriveItem("f1", "readme.txt", b"hello sharepoint", jan, size=16)
    nested = _FakeDriveItem("f2", "report.md", b"# Report", feb, size=8)
    subfolder = _FakeDriveItem("d2", "sub", children=[nested])
    root = _FakeDriveItem("d1", "root", children=[readme, subfolder])
    drive = _FakeDrive("Documents", root, drive_id="drv-A")
    site = _FakeSite([drive])

    connector = SharePointConnector(batch_size=10)
    connector.graph_client = _FakeGraphClient(site)
    connector._site_url = "https://contoso.sharepoint.com/sites/MySite"
    return connector, jan, feb


# --- -----------------------------------------------------


def test_load_credentials_incomplete_raises():
    """验证 `测试 加载 credentials incomplete raises` 场景的行为与断言结果保持一致。"""
    connector = SharePointConnector()
    with pytest.raises(sharepoint_connector.ConnectorMissingCredentialError):
        connector.load_credentials({"tenant_id": "t", "client_id": "c"})


def test_load_credentials_sets_graph_client(monkeypatch):
    """验证 `测试 加载 credentials sets graph client` 场景的行为与断言结果保持一致。"""
    captured = {}

    class _FakeApp:
        """提供 `FakeApp` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
        def __init__(self, **kwargs):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            captured.update(kwargs)

        def acquire_token_for_client(self, scopes):
            """执行 `acquire token 用于 client` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return {"access_token": "tok"}

    monkeypatch.setattr(sharepoint_connector.msal, "ConfidentialClientApplication", _FakeApp)
    monkeypatch.setattr(sharepoint_connector, "GraphClient", lambda token_callback: ("client", token_callback))

    connector = SharePointConnector()
    result = connector.load_credentials(
        {
            "tenant_id": "tenant",
            "client_id": "client",
            "client_secret": "secret",
            "site_url": "https://contoso.sharepoint.com/sites/MySite",
        }
    )

    assert result is None
    assert connector._site_url == "https://contoso.sharepoint.com/sites/MySite"
    assert connector.graph_client is not None


def test_fetch_without_credentials_raises():
    """验证 `测试 拉取 不依赖 credentials raises` 场景的行为与断言结果保持一致。"""
    connector = SharePointConnector()
    with pytest.raises(sharepoint_connector.ConnectorMissingCredentialError):
        list(connector.load_from_checkpoint(0.0, 9e12, connector.build_dummy_checkpoint()))


# --- ----------------------------------------------------


def _collect(generator):
    """执行 `collect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    docs = []
    try:
        while True:
            docs.append(next(generator))
    except StopIteration as stop:
        return docs, stop.value


def test_load_from_checkpoint_walks_libraries_and_downloads():
    """验证 `测试 加载 从 checkpoint walks libraries 并且 downloads` 场景的行为与断言结果保持一致。"""
    connector, _jan, _feb = _build_connector_with_tree()

    docs, checkpoint = _collect(connector.load_from_checkpoint(0.0, 9e12, connector.build_dummy_checkpoint()))

    assert checkpoint.has_more is False
    assert {doc.id for doc in docs} == {"drv-A:f1", "drv-A:f2"}

    by_id = {doc.id: doc for doc in docs}
    assert by_id["drv-A:f1"].blob == b"hello sharepoint"
    assert by_id["drv-A:f1"].extension == ".txt"
    assert by_id["drv-A:f1"].size_bytes == 16
    assert by_id["drv-A:f1"].source == "sharepoint"
    assert by_id["drv-A:f1"].metadata["drive"] == "Documents"
    assert by_id["drv-A:f1"].metadata["drive_id"] == "drv-A"
    assert by_id["drv-A:f1"].metadata["drive_item_id"] == "f1"
    assert by_id["drv-A:f2"].semantic_identifier == "report.md"
    assert by_id["drv-A:f2"].extension == ".md"


def test_load_from_checkpoint_filters_by_modified_window():
    """验证 `测试 加载 从 checkpoint 过滤条件 by modified window` 场景的行为与断言结果保持一致。"""
    connector, _jan, feb = _build_connector_with_tree()

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    start = datetime(2026, 1, 15, tzinfo=timezone.utc).timestamp()
    end = datetime(2026, 3, 1, tzinfo=timezone.utc).timestamp()

    docs, _ = _collect(connector.load_from_checkpoint(start, end, connector.build_dummy_checkpoint()))

    assert [doc.id for doc in docs] == ["drv-A:f2"]


def test_retrieve_all_slim_docs_lists_ids_without_download():
    """验证 `测试 retrieve 全部 slim docs lists ids 不依赖 download` 场景的行为与断言结果保持一致。"""
    connector, _jan, _feb = _build_connector_with_tree()

    batches = list(connector.retrieve_all_slim_docs_perm_sync())
    ids = [doc.id for batch in batches for doc in batch]

    assert sorted(ids) == ["drv-A:f1", "drv-A:f2"]


def test_document_ids_are_unique_across_drives_with_colliding_item_ids():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 低于 相同 IDs
    """验证 `测试 document ids 会 unique across drives with colliding item ids` 场景的行为与断言结果保持一致。"""
    jan = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)

    file_a = _FakeDriveItem("same-id", "a.txt", b"A", jan, size=1)
    root_a = _FakeDriveItem("rootA", "root", children=[file_a])
    drive_a = _FakeDrive("LibraryA", root_a, drive_id="drv-A")

    file_b = _FakeDriveItem("same-id", "b.txt", b"B", jan, size=1)
    root_b = _FakeDriveItem("rootB", "root", children=[file_b])
    drive_b = _FakeDrive("LibraryB", root_b, drive_id="drv-B")

    site = _FakeSite([drive_a, drive_b])
    connector = SharePointConnector(batch_size=10)
    connector.graph_client = _FakeGraphClient(site)
    connector._site_url = "https://contoso.sharepoint.com/sites/MySite"

    docs, _ = _collect(connector.load_from_checkpoint(0.0, 9e12, connector.build_dummy_checkpoint()))
    ids = {doc.id for doc in docs}
    assert ids == {"drv-A:same-id", "drv-B:same-id"}

    slim_ids = [doc.id for batch in connector.retrieve_all_slim_docs_perm_sync() for doc in batch]
    assert sorted(slim_ids) == ["drv-A:same-id", "drv-B:same-id"]
