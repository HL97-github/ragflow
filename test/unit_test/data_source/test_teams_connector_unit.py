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
本模块收集 `test/unit_test/data_source/test_teams_connector_unit.py` 的单元测试，围绕 `teams connector unit` 相关行为组织断言。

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

import pytest


def _load_teams_connector_module():
    """执行 `加载 teams connector 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]
    package_name = "common.data_source"
    saved_modules = {name: module for name, module in sys.modules.items() if name == package_name or name.startswith(f"{package_name}.")}
    package_stub = ModuleType(package_name)
    package_stub.__path__ = [str(repo_root / "common" / "data_source")]
    sys.modules[package_name] = package_stub

    try:
        spec = importlib.util.spec_from_file_location(
            "_teams_connector_under_test",
            repo_root / "common" / "data_source" / "teams_connector.py",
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


teams_connector = _load_teams_connector_module()
TeamsConnector = teams_connector.TeamsConnector

pytestmark = pytest.mark.p2


# 中文学习注释：说明当前测试场景或辅助步骤的目的。


class _Query:
    """定义 `Query` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, value):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._value = value

    def execute_query(self):
        """执行 `execute 查询` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._value


class _Collection:
    """定义 `Collection` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, items):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._items = items

    def get(self):
        """执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Query(self._items)

    def get_all(self):
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        """执行 `get 全部` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Query(self._items)


class _Body:
    """定义 `Body` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, content, content_type="text"):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.content = content
        self.contentType = content_type


class _Message:
    """定义 `Message` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, msg_id, content, content_type="text", modified=None, replies=None):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.id = msg_id
        self.body = _Body(content, content_type)
        self.web_url = f"https://teams.microsoft.com/{msg_id}"
        self._replies = replies or []
        self.properties = {}
        if modified is not None:
            self.properties["lastModifiedDateTime"] = modified
            self.properties["createdDateTime"] = modified

    @property
    def replies(self):
        """执行 `replies` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Collection(self._replies)


class _Channel:
    """定义 `Channel` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, channel_id, display_name, messages):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.id = channel_id
        self._messages = messages
        self.properties = {"displayName": display_name}

    @property
    def messages(self):
        """执行 `messages` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Collection(self._messages)


class _Team:
    """定义 `Team` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, team_id, display_name, channels):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.id = team_id
        self._channels = channels
        self.properties = {"displayName": display_name}

    @property
    def channels(self):
        """执行 `channels` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _Collection(self._channels)


class _FakeGraphClient:
    """提供 `FakeGraphClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, teams):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.teams = _Collection(teams)


def _build_connector():
    """执行 `构造 connector` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    jan = "2026-01-01T12:00:00Z"
    feb = "2026-02-01T12:00:00Z"

    reply = _Message("m1-r1", "All set.", modified=jan)
    post1 = _Message("m1", "How do we deploy?", modified=jan, replies=[reply])
    post2 = _Message("m2", "<b>Release notes</b>", content_type="html", modified=feb)
    channel = _Channel("c1", "General", [post1, post2])
    team = _Team("t1", "Engineering", [channel])

    connector = TeamsConnector(batch_size=100)
    connector.graph_client = _FakeGraphClient([team])
    return connector


def _collect(generator):
    """执行 `collect` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    docs = []
    try:
        while True:
            docs.append(next(generator))
    except StopIteration as stop:
        return docs, stop.value


# --- ------------------------------------------------------------


def test_load_credentials_incomplete_raises():
    """验证 `测试 加载 credentials incomplete raises` 场景的行为与断言结果保持一致。"""
    connector = TeamsConnector()
    with pytest.raises(teams_connector.ConnectorMissingCredentialError):
        connector.load_credentials({"tenant_id": "t"})


def test_load_credentials_sets_graph_client(monkeypatch):
    """验证 `测试 加载 credentials sets graph client` 场景的行为与断言结果保持一致。"""
    class _FakeApp:
        """提供 `FakeApp` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
        def __init__(self, **kwargs):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

        def acquire_token_for_client(self, scopes):
            """执行 `acquire token 用于 client` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return {"access_token": "tok"}

    monkeypatch.setattr(teams_connector.msal, "ConfidentialClientApplication", _FakeApp)
    monkeypatch.setattr(teams_connector, "GraphClient", lambda token_callback: SimpleNamespace(cb=token_callback))

    connector = TeamsConnector()
    result = connector.load_credentials({"tenant_id": "tenant", "client_id": "client", "client_secret": "secret"})

    assert result is None
    assert connector.graph_client is not None


def test_fetch_without_credentials_raises():
    """验证 `测试 拉取 不依赖 credentials raises` 场景的行为与断言结果保持一致。"""
    connector = TeamsConnector()
    with pytest.raises(teams_connector.ConnectorMissingCredentialError):
        list(connector.load_from_checkpoint(0.0, 9e12, connector.build_dummy_checkpoint()))


def test_validate_without_client_raises():
    """验证 `测试 validate 不依赖 client raises` 场景的行为与断言结果保持一致。"""
    connector = TeamsConnector()
    with pytest.raises(teams_connector.ConnectorMissingCredentialError):
        connector.validate_connector_settings()


def test_validate_maps_permission_error():
    """验证 `测试 validate maps permission 错误` 场景的行为与断言结果保持一致。"""
    class _RaisingQuery:
        """定义 `RaisingQuery` 相关的测试辅助类型，服务当前单元测试。"""
        def execute_query(self):
            """执行 `execute 查询` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            raise Exception("(403) Forbidden: insufficient privileges")

    class _RaisingCollection:
        """定义 `RaisingCollection` 相关的测试辅助类型，服务当前单元测试。"""
        def get(self):
            """执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return _RaisingQuery()

    connector = TeamsConnector()
    connector.graph_client = SimpleNamespace(teams=_RaisingCollection())

    with pytest.raises(teams_connector.InsufficientPermissionsError):
        connector.validate_connector_settings()


# --- ----------------------------------------------------


def test_load_from_checkpoint_flattens_posts_and_replies():
    """验证 `测试 加载 从 checkpoint flattens posts 并且 replies` 场景的行为与断言结果保持一致。"""
    connector = _build_connector()

    docs, checkpoint = _collect(connector.load_from_checkpoint(0.0, 9e12, connector.build_dummy_checkpoint()))

    assert checkpoint.has_more is False
    assert {doc.id for doc in docs} == {"t1__c1__m1", "t1__c1__m2"}

    by_id = {doc.id: doc for doc in docs}
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert by_id["t1__c1__m1"].blob == b"How do we deploy?\n\nAll set."
    assert by_id["t1__c1__m1"].source == "teams"
    assert by_id["t1__c1__m1"].extension == ".txt"
    assert by_id["t1__c1__m1"].metadata == {
        "team": "Engineering",
        "channel": "General",
        "web_url": "https://teams.microsoft.com/m1",
    }
    # 中文学习注释：这里验证表格结构、单元格合并或 HTML 转义结果是否稳定。
    assert by_id["t1__c1__m2"].extension == ".html"
    assert by_id["t1__c1__m2"].blob == b"<b>Release notes</b>"


def test_load_from_checkpoint_filters_by_modified_window():
    """验证 `测试 加载 从 checkpoint 过滤条件 by modified window` 场景的行为与断言结果保持一致。"""
    connector = _build_connector()

    start = datetime(2026, 1, 15, tzinfo=timezone.utc).timestamp()
    end = datetime(2026, 3, 1, tzinfo=timezone.utc).timestamp()

    docs, _ = _collect(connector.load_from_checkpoint(start, end, connector.build_dummy_checkpoint()))

    assert [doc.id for doc in docs] == ["t1__c1__m2"]


def test_retrieve_all_slim_docs_lists_ids():
    """验证 `测试 retrieve 全部 slim docs lists ids` 场景的行为与断言结果保持一致。"""
    connector = _build_connector()

    batches = list(connector.retrieve_all_slim_docs_perm_sync())
    ids = [doc.id for batch in batches for doc in batch]

    assert sorted(ids) == ["t1__c1__m1", "t1__c1__m2"]
