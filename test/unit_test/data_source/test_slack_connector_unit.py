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
本模块收集 `test/unit_test/data_source/test_slack_connector_unit.py` 的单元测试，围绕 `slack connector unit` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_slack_connector_module():
    """执行 `加载 slack connector 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    repo_root = Path(__file__).resolve().parents[3]
    package_name = "common.data_source"
    saved_modules = {name: module for name, module in sys.modules.items() if name == package_name or name.startswith(f"{package_name}.")}
    package_stub = ModuleType(package_name)
    package_stub.__path__ = [str(repo_root / "common" / "data_source")]
    sys.modules[package_name] = package_stub

    try:
        spec = importlib.util.spec_from_file_location(
            "_slack_connector_under_test",
            repo_root / "common" / "data_source" / "slack_connector.py",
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


slack_connector = _load_slack_connector_module()
SlackConnector = slack_connector.SlackConnector
SlackTextCleaner = slack_connector.SlackTextCleaner


class _FakeResponse(dict):
    """提供 `FakeResponse` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""

    def validate(self):
        """执行 `validate` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self

    @property
    def data(self):
        """执行 `数据` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self


class _FakeSlackClient:
    """提供 `FakeSlackClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.token = "xoxb-test"
        self.joined = []
        self._users = {
            "U1": {
                "real_name": "Alice",
                "profile": {"display_name": "alice", "first_name": "Alice", "last_name": "A"},
            },
            "U2": {"real_name": "Bob", "profile": {"display_name": "bob"}},
            "U3": {"real_name": "Carol", "profile": {"display_name": "carol"}},
        }

    def conversations_list(self, cursor=None, limit=None, **kwargs):
        """执行 `conversations 列表` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _FakeResponse(
            {
                "channels": [
                    {"id": "C1", "name": "general", "is_member": True, "is_private": False},
                ],
                "response_metadata": {"next_cursor": ""},
            }
        )

    def conversations_history(self, cursor=None, limit=None, channel=None, oldest=None, latest=None, **kwargs):
        """执行 `conversations history` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _FakeResponse(
            {
                "messages": [
                    {"ts": "1.0", "user": "U1", "text": "Hello world"},
                    {"ts": "2.0", "user": "U2", "text": "Question?", "thread_ts": "2.0"},
                ],
                "response_metadata": {"next_cursor": ""},
            }
        )

    def conversations_replies(self, cursor=None, limit=None, channel=None, ts=None, **kwargs):
        """执行 `conversations replies` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _FakeResponse(
            {
                "messages": [
                    {"ts": "2.0", "user": "U2", "text": "Question?", "thread_ts": "2.0"},
                    {"ts": "3.0", "user": "U3", "text": "Answer!", "thread_ts": "2.0"},
                ],
                "response_metadata": {"next_cursor": ""},
            }
        )

    def users_info(self, user=None, **kwargs):
        """执行 `users info` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return _FakeResponse({"ok": True, "user": self._users.get(user, {})})


def _connector_with_fake_client(client, batch_size=10):
    """执行 `connector with 伪造 client` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    connector = SlackConnector(batch_size=batch_size)
    connector.client = client
    connector.text_cleaner = SlackTextCleaner(client=client)
    return connector


# --- -----------------------------------------------------


@pytest.mark.p2
def test_load_credentials_is_not_supported():
    """验证 `测试 加载 credentials 是 不 supported` 场景的行为与断言结果保持一致。"""
    connector = SlackConnector()
    with pytest.raises(NotImplementedError):
        connector.load_credentials({"slack_bot_token": "xoxb-abc"})


@pytest.mark.p2
def test_set_credentials_provider_initializes_clients():
    """验证 `测试 set credentials 提供方 initializes clients` 场景的行为与断言结果保持一致。"""
    connector = SlackConnector()

    class _Provider:
        """定义 `Provider` 相关的测试辅助类型，服务当前单元测试。"""
        def get_credentials(self):
            """执行 `get credentials` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return {"slack_bot_token": "xoxb-abc"}

    connector.set_credentials_provider(_Provider())

    assert connector.client is not None
    assert connector.fast_client is not None
    assert connector.text_cleaner is not None


@pytest.mark.p2
def test_fetch_without_credentials_raises():
    """验证 `测试 拉取 不依赖 credentials raises` 场景的行为与断言结果保持一致。"""
    connector = SlackConnector()
    with pytest.raises(slack_connector.ConnectorMissingCredentialError):
        list(connector.load_from_state())


# --- ----------------------------------------------------


@pytest.mark.p1
def test_load_from_state_generates_thread_documents():
    """验证 `测试 加载 从 state generates thread 文档` 场景的行为与断言结果保持一致。"""
    connector = _connector_with_fake_client(_FakeSlackClient())

    batches = list(connector.load_from_state())
    docs = [doc for batch in batches for doc in batch]

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert [doc.id for doc in docs] == ["C1__1.0", "C1__2.0"]

    standalone, thread_doc = docs
    assert standalone.source == "slack"
    assert standalone.extension == ".txt"
    assert standalone.blob == b"Hello world"
    assert standalone.size_bytes == len(b"Hello world")
    assert standalone.metadata == {"Channel": "general"}
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert standalone.semantic_identifier == "Alice in #general: Hello world"

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    assert thread_doc.blob == "Question?\n\nAnswer!".encode("utf-8")
    assert thread_doc.size_bytes == len(thread_doc.blob)
    assert thread_doc.semantic_identifier == "Bob in #general: Question?"


@pytest.mark.p1
def test_poll_source_passes_time_window():
    """验证 `测试 poll source passes time window` 场景的行为与断言结果保持一致。"""
    client = _FakeSlackClient()
    captured = {}

    def _history(cursor=None, limit=None, channel=None, oldest=None, latest=None, **kwargs):
        """执行 `history` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        captured["oldest"] = oldest
        captured["latest"] = latest
        return _FakeResponse({"messages": [], "response_metadata": {"next_cursor": ""}})

    client.conversations_history = _history
    connector = _connector_with_fake_client(client)

    list(connector.poll_source(100.0, 200.0))

    assert captured == {"oldest": "100.0", "latest": "200.0"}
