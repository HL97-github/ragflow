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
本模块收集 `test/unit_test/common/test_dropbox_connector.py` 的单元测试，围绕 `dropbox connector` 相关行为组织断言。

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
from types import ModuleType, SimpleNamespace


def _load_dropbox_connector_module():
    """执行 `加载 dropbox connector 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]
    package_name = "common.data_source"
    saved_modules = {name: module for name, module in sys.modules.items() if name == package_name or name.startswith(f"{package_name}.")}
    package_stub = ModuleType(package_name)
    package_stub.__path__ = [str(repo_root / "common" / "data_source")]
    sys.modules[package_name] = package_stub

    try:
        spec = importlib.util.spec_from_file_location(
            "_dropbox_connector_under_test",
            repo_root / "common" / "data_source" / "dropbox_connector.py",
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


dropbox_connector = _load_dropbox_connector_module()
DropboxConnector = dropbox_connector.DropboxConnector


class _FakeFileMetadata:
    """提供 `FakeFileMetadata` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, file_id: str, name: str, path: str, client_modified: datetime, size: int = 10) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.id = file_id
        self.name = name
        self.path_display = path
        self.path_lower = path.lower()
        self.client_modified = client_modified
        self.size = size


class _FakeFolderMetadata:
    """提供 `FakeFolderMetadata` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, name: str, path: str) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.name = name
        self.path_display = path
        self.path_lower = path.lower()


class _FakeListResult:
    """提供 `FakeListResult` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, entries: list, cursor: str = "", has_more: bool = False) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.entries = entries
        self.cursor = cursor
        self.has_more = has_more


class _FakeDropboxClient:
    """提供 `FakeDropboxClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self) -> None:
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.downloaded_paths: list[str] = []
        self.root_file = _FakeFileMetadata(
            "id-root",
            "same.txt",
            "/same.txt",
            datetime(2026, 1, 1, 12, tzinfo=timezone.utc),
        )
        self.nested_file = _FakeFileMetadata(
            "id-nested",
            "same.txt",
            "/folder/same.txt",
            datetime(2026, 1, 1, 13, tzinfo=timezone.utc),
        )
        self.paged_file = _FakeFileMetadata(
            "id-paged",
            "unique.pdf",
            "/unique.pdf",
            datetime(2026, 1, 1, 14, tzinfo=timezone.utc),
        )

    def files_list_folder(self, path: str, **_kwargs):
        """执行 `files 列表 folder` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if path == "":
            return _FakeListResult(
                [self.root_file, _FakeFolderMetadata("folder", "/folder")],
                cursor="cursor-1",
                has_more=True,
            )
        if path == "/folder":
            return _FakeListResult([self.nested_file])
        raise AssertionError(f"unexpected Dropbox folder path: {path}")

    def files_list_folder_continue(self, cursor: str):
        """执行 `files 列表 folder continue` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        assert cursor == "cursor-1"
        return _FakeListResult([self.paged_file])

    def files_download(self, path: str):
        """执行 `files download` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        self.downloaded_paths.append(path)
        return None, SimpleNamespace(content=f"content:{path}".encode())


def test_retrieve_all_slim_docs_perm_sync_lists_current_file_ids_without_downloads(monkeypatch):
    """验证 `测试 retrieve 全部 slim docs perm sync lists 当前 文件 ids 不依赖 downloads` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(dropbox_connector, "FileMetadata", _FakeFileMetadata)
    monkeypatch.setattr(dropbox_connector, "FolderMetadata", _FakeFolderMetadata)
    connector = DropboxConnector(batch_size=2)
    fake_client = _FakeDropboxClient()
    connector.dropbox_client = fake_client

    batches = list(connector.retrieve_all_slim_docs_perm_sync())

    assert [[doc.id for doc in batch] for batch in batches] == [
        ["dropbox:id-root", "dropbox:id-nested"],
        ["dropbox:id-paged"],
    ]
    assert fake_client.downloaded_paths == []


def test_load_from_state_keeps_duplicate_filename_semantic_paths(monkeypatch):
    """验证 `测试 加载 从 state keeps duplicate filename semantic 路径` 场景的行为与断言结果保持一致。"""
    monkeypatch.setattr(dropbox_connector, "FileMetadata", _FakeFileMetadata)
    monkeypatch.setattr(dropbox_connector, "FolderMetadata", _FakeFolderMetadata)
    connector = DropboxConnector(batch_size=10)
    fake_client = _FakeDropboxClient()
    connector.dropbox_client = fake_client

    docs = list(next(connector.load_from_state()))

    assert [doc.id for doc in docs] == [
        "dropbox:id-root",
        "dropbox:id-nested",
        "dropbox:id-paged",
    ]
    assert [doc.semantic_identifier for doc in docs] == [
        "same.txt",
        "folder / same.txt",
        "unique.pdf",
    ]
    assert fake_client.downloaded_paths == [
        "/same.txt",
        "/folder/same.txt",
        "/unique.pdf",
    ]
