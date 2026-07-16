"""
模块概述：
本模块收集 `test/unit_test/agent/sandbox/test_sandbox_client.py` 的单元测试，围绕 `sandbox client` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from agent.sandbox import client as sandbox_client
from agent.sandbox.providers.self_managed import SelfManagedProvider

pytestmark = pytest.mark.p2


def test_client_defaults_to_self_managed(monkeypatch):
    """验证 `测试 client defaults 到 self managed` 场景的行为与断言结果保持一致。"""
    class FakeSettingsService:
        """提供 `FakeSettingsService` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
        @staticmethod
        def get_by_name(name):
            """执行 `get by name` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return []

    monkeypatch.setattr(sandbox_client, "SystemSettingsService", FakeSettingsService)
    monkeypatch.setattr(SelfManagedProvider, "initialize", lambda self, config: True)
    monkeypatch.setattr(sandbox_client, "_provider_manager", None)

    provider_manager = sandbox_client.get_provider_manager()

    assert provider_manager.get_provider_name() == "self_managed"
    assert isinstance(provider_manager.get_provider(), SelfManagedProvider)


def test_self_managed_schema_uses_env_for_deployment_defaults(monkeypatch):
    """验证 `测试 self managed schema 使用 env 用于 deployment defaults` 场景的行为与断言结果保持一致。"""
    monkeypatch.setenv("SANDBOX_EXECUTOR_MANAGER_IMAGE", "custom-executor:latest")
    monkeypatch.setenv("SANDBOX_EXECUTOR_MANAGER_POOL_SIZE", "7")
    monkeypatch.setenv("SANDBOX_BASE_PYTHON_IMAGE", "custom-python:latest")
    monkeypatch.setenv("SANDBOX_BASE_NODEJS_IMAGE", "custom-node:latest")
    monkeypatch.setenv("SANDBOX_EXECUTOR_MANAGER_PORT", "19485")
    monkeypatch.setenv("SANDBOX_ENABLE_SECCOMP", "true")
    monkeypatch.setenv("SANDBOX_MAX_MEMORY", "512m")
    monkeypatch.setenv("SANDBOX_TIMEOUT", "25s")

    schema = SelfManagedProvider.get_config_schema()

    assert schema["executor_manager_image"]["default"] == "custom-executor:latest"
    assert schema["executor_manager_pool_size"]["default"] == 7
    assert schema["base_python_image"]["default"] == "custom-python:latest"
    assert schema["base_nodejs_image"]["default"] == "custom-node:latest"
    assert schema["executor_manager_port"]["default"] == 19485
    assert schema["enable_seccomp"]["default"] is True
    assert schema["max_memory"]["default"] == "512m"
    assert schema["sandbox_timeout"]["default"] == "25s"
