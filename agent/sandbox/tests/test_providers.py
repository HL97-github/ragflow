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
================================================================================
Sandbox provider 抽象层单元测试（验证接口、数据结构与自托管实现）
================================================================================

【这个文件是干什么的？】
  用单元测试覆盖 Sandbox provider 抽象层的基础行为，包括数据类、管理器，以及
  自托管 provider 的初始化、执行、健康检查与语言归一化等逻辑。

【在项目中的角色】
  - 它是 provider 体系最基础的一层回归保护。
  - 这里大量使用 mock，目标是验证“接口契约与结果映射”是否正确，而不是联调真实服务。

【几个初学者需要知道的概念】
  - mock 测试适合隔离外部依赖，例如 HTTP 请求。
  - `SandboxProvider` 是抽象接口，`SelfManagedProvider` 是一个具体实现。
  - 这里测试的重点是“返回什么、如何映射”，不是容器是否真实启动。

【谁调用它？】
  - `pytest`
  - 修改 provider 抽象层或自托管实现的开发者
================================================================================
"""

import pytest
from unittest.mock import Mock, patch
import requests

from agent.sandbox.providers.base import SandboxProvider, SandboxInstance, ExecutionResult
from agent.sandbox.providers.manager import ProviderManager
from agent.sandbox.providers.self_managed import SelfManagedProvider


class TestSandboxDataclasses:
    """测试 Sandbox 相关数据类。"""

    def test_sandbox_instance_creation(self):
        """测试 `sandbox_instance_creation` 场景。"""
        instance = SandboxInstance(instance_id="test-123", provider="self_managed", status="running", metadata={"language": "python"})

        assert instance.instance_id == "test-123"
        assert instance.provider == "self_managed"
        assert instance.status == "running"
        assert instance.metadata == {"language": "python"}

    def test_sandbox_instance_default_metadata(self):
        """测试 `sandbox_instance_default_metadata` 场景。"""
        instance = SandboxInstance(instance_id="test-123", provider="self_managed", status="running", metadata=None)

        assert instance.metadata == {}

    def test_execution_result_creation(self):
        """测试 `execution_result_creation` 场景。"""
        result = ExecutionResult(stdout="Hello, World!", stderr="", exit_code=0, execution_time=1.5, metadata={"status": "success"})

        assert result.stdout == "Hello, World!"
        assert result.stderr == ""
        assert result.exit_code == 0
        assert result.execution_time == 1.5
        assert result.metadata == {"status": "success"}

    def test_execution_result_default_metadata(self):
        """测试 `execution_result_default_metadata` 场景。"""
        result = ExecutionResult(stdout="output", stderr="error", exit_code=1, execution_time=0.5, metadata=None)

        assert result.metadata == {}


class TestProviderManager:
    """测试 `ProviderManager` 的基本行为。"""

    def test_manager_initialization(self):
        """测试 `manager_initialization` 场景。"""
        manager = ProviderManager()

        assert manager.current_provider is None
        assert manager.current_provider_name is None
        assert not manager.is_configured()

    def test_set_provider(self):
        """测试 `set_provider` 场景。"""
        manager = ProviderManager()
        mock_provider = Mock(spec=SandboxProvider)

        manager.set_provider("self_managed", mock_provider)

        assert manager.current_provider == mock_provider
        assert manager.current_provider_name == "self_managed"
        assert manager.is_configured()

    def test_get_provider(self):
        """测试 `get_provider` 场景。"""
        manager = ProviderManager()
        mock_provider = Mock(spec=SandboxProvider)

        manager.set_provider("self_managed", mock_provider)

        assert manager.get_provider() == mock_provider

    def test_get_provider_name(self):
        """测试 `get_provider_name` 场景。"""
        manager = ProviderManager()
        mock_provider = Mock(spec=SandboxProvider)

        manager.set_provider("self_managed", mock_provider)

        assert manager.get_provider_name() == "self_managed"

    def test_get_provider_when_not_set(self):
        """测试 `get_provider_when_not_set` 场景。"""
        manager = ProviderManager()

        assert manager.get_provider() is None
        assert manager.get_provider_name() is None


class TestSelfManagedProvider:
    """测试 `SelfManagedProvider` 的核心实现。"""

    def test_provider_initialization(self):
        """测试 `provider_initialization` 场景。"""
        provider = SelfManagedProvider()

        assert provider.endpoint == "http://localhost:9385"
        assert provider.timeout == 30
        assert provider.max_retries == 3
        assert provider.pool_size == 10
        assert not provider._initialized

    @patch("requests.get")
    def test_initialize_success(self, mock_get):
        """测试 `initialize_success` 场景。"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        provider = SelfManagedProvider()
        result = provider.initialize({"endpoint": "http://test-endpoint:9385", "timeout": 60, "max_retries": 5, "pool_size": 20})

        assert result is True
        assert provider.endpoint == "http://test-endpoint:9385"
        assert provider.timeout == 60
        assert provider.max_retries == 5
        assert provider.pool_size == 20
        assert provider._initialized
        mock_get.assert_called_once_with("http://test-endpoint:9385/healthz", timeout=5)

    @patch("requests.get")
    def test_initialize_failure(self, mock_get):
        """测试 `initialize_failure` 场景。"""
        mock_get.side_effect = Exception("Connection error")

        provider = SelfManagedProvider()
        result = provider.initialize({"endpoint": "http://invalid:9385"})

        assert result is False
        assert not provider._initialized

    def test_initialize_default_config(self):
        """测试 `initialize_default_config` 场景。"""
        with patch("requests.get") as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_get.return_value = mock_response

            provider = SelfManagedProvider()
            result = provider.initialize({})

            assert result is True
            assert provider.endpoint == "http://localhost:9385"
            assert provider.timeout == 30

    def test_create_instance_python(self):
        """测试 `create_instance_python` 场景。"""
        provider = SelfManagedProvider()
        provider._initialized = True

        instance = provider.create_instance("python")

        assert instance.provider == "self_managed"
        assert instance.status == "running"
        assert instance.metadata["language"] == "python"
        assert instance.metadata["endpoint"] == "http://localhost:9385"
        assert len(instance.instance_id) > 0  # 确认已经生成逻辑实例 ID。

    def test_create_instance_nodejs(self):
        """测试 `create_instance_nodejs` 场景。"""
        provider = SelfManagedProvider()
        provider._initialized = True

        instance = provider.create_instance("nodejs")

        assert instance.metadata["language"] == "nodejs"

    def test_create_instance_not_initialized(self):
        """测试 `create_instance_not_initialized` 场景。"""
        provider = SelfManagedProvider()

        with pytest.raises(RuntimeError, match="Provider not initialized"):
            provider.create_instance("python")

    @patch("requests.post")
    def test_execute_code_success(self, mock_post):
        """测试 `execute_code_success` 场景。"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success", "stdout": '{"result": 42}', "stderr": "", "exit_code": 0, "time_used_ms": 100.0, "memory_used_kb": 1024.0}
        mock_post.return_value = mock_response

        provider = SelfManagedProvider()
        provider._initialized = True

        result = provider.execute_code(instance_id="test-123", code="def main(): return {'result': 42}", language="python", timeout=10)

        assert result.stdout == '{"result": 42}'
        assert result.stderr == ""
        assert result.exit_code == 0
        assert result.execution_time > 0
        assert result.metadata["status"] == "success"
        assert result.metadata["instance_id"] == "test-123"

    @patch("requests.post")
    def test_execute_code_maps_structured_result_into_metadata(self, mock_post):
        """测试 `execute_code_maps_structured_result_into_metadata` 场景。"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "success",
            "stdout": "debug line\n",
            "stderr": "",
            "exit_code": 0,
            "time_used_ms": 100.0,
            "memory_used_kb": 1024.0,
            "result": {
                "present": True,
                "value": {"items": ["a", "b"]},
                "type": "json",
            },
        }
        mock_post.return_value = mock_response

        provider = SelfManagedProvider()
        provider._initialized = True

        result = provider.execute_code(instance_id="test-123", code="def main(): return {'items': ['a', 'b']}", language="python", timeout=10)

        assert result.stdout == "debug line\n"
        assert result.metadata["result_present"] is True
        assert result.metadata["result_value"] == {"items": ["a", "b"]}
        assert result.metadata["result_type"] == "json"

    @patch("requests.post")
    def test_execute_code_timeout(self, mock_post):
        """测试 `execute_code_timeout` 场景。"""
        mock_post.side_effect = requests.Timeout()

        provider = SelfManagedProvider()
        provider._initialized = True

        with pytest.raises(TimeoutError, match="Execution timed out"):
            provider.execute_code(instance_id="test-123", code="while True: pass", language="python", timeout=5)

    @patch("requests.post")
    def test_execute_code_http_error(self, mock_post):
        """测试 `execute_code_http_error` 场景。"""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response

        provider = SelfManagedProvider()
        provider._initialized = True

        with pytest.raises(RuntimeError, match="HTTP 500"):
            provider.execute_code(instance_id="test-123", code="invalid code", language="python")

    def test_execute_code_not_initialized(self):
        """测试 `execute_code_not_initialized` 场景。"""
        provider = SelfManagedProvider()

        with pytest.raises(RuntimeError, match="Provider not initialized"):
            provider.execute_code(instance_id="test-123", code="print('hello')", language="python")

    def test_destroy_instance(self):
        """测试 `destroy_instance` 场景。"""
        provider = SelfManagedProvider()
        provider._initialized = True

        # 自托管 provider 的 destroy 只是逻辑层回收，不真正直接销毁容器。
        result = provider.destroy_instance("test-123")

        assert result is True

    @patch("requests.get")
    def test_health_check_success(self, mock_get):
        """测试 `health_check_success` 场景。"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        provider = SelfManagedProvider()

        result = provider.health_check()

        assert result is True
        mock_get.assert_called_once_with("http://localhost:9385/healthz", timeout=5)

    @patch("requests.get")
    def test_health_check_failure(self, mock_get):
        """测试 `health_check_failure` 场景。"""
        mock_get.side_effect = Exception("Connection error")

        provider = SelfManagedProvider()

        result = provider.health_check()

        assert result is False

    def test_get_supported_languages(self):
        """测试 `get_supported_languages` 场景。"""
        provider = SelfManagedProvider()

        languages = provider.get_supported_languages()

        assert "python" in languages
        assert "nodejs" in languages
        assert "javascript" in languages

    def test_get_config_schema(self):
        """测试 `get_config_schema` 场景。"""
        schema = SelfManagedProvider.get_config_schema()

        assert "endpoint" in schema
        assert schema["endpoint"]["type"] == "string"
        assert schema["endpoint"]["required"] is True
        assert schema["endpoint"]["default"] == "http://localhost:9385"

        assert "timeout" in schema
        assert schema["timeout"]["type"] == "integer"
        assert schema["timeout"]["default"] == 30

        assert "max_retries" in schema
        assert schema["max_retries"]["type"] == "integer"

        assert "pool_size" in schema
        assert schema["pool_size"]["type"] == "integer"

    def test_normalize_language_python(self):
        """测试 `normalize_language_python` 场景。"""
        provider = SelfManagedProvider()

        assert provider._normalize_language("python") == "python"
        assert provider._normalize_language("python3") == "python"
        assert provider._normalize_language("PYTHON") == "python"
        assert provider._normalize_language("Python3") == "python"

    def test_normalize_language_javascript(self):
        """测试 `normalize_language_javascript` 场景。"""
        provider = SelfManagedProvider()

        assert provider._normalize_language("javascript") == "nodejs"
        assert provider._normalize_language("nodejs") == "nodejs"
        assert provider._normalize_language("JavaScript") == "nodejs"
        assert provider._normalize_language("NodeJS") == "nodejs"

    def test_normalize_language_default(self):
        """测试 `normalize_language_default` 场景。"""
        provider = SelfManagedProvider()

        assert provider._normalize_language("") == "python"
        assert provider._normalize_language(None) == "python"
        assert provider._normalize_language("unknown") == "unknown"


class TestProviderInterface:
    """测试具体 provider 是否正确实现了统一接口。"""

    def test_self_managed_provider_is_abstract(self):
        """测试 `self_managed_provider_is_abstract` 场景。"""
        provider = SelfManagedProvider()

        assert isinstance(provider, SandboxProvider)

    def test_self_managed_provider_has_abstract_methods(self):
        """测试 `self_managed_provider_has_abstract_methods` 场景。"""
        provider = SelfManagedProvider()

        # 确认抽象接口要求的方法都已实现。
        assert hasattr(provider, "initialize")
        assert callable(provider.initialize)

        assert hasattr(provider, "create_instance")
        assert callable(provider.create_instance)

        assert hasattr(provider, "execute_code")
        assert callable(provider.execute_code)

        assert hasattr(provider, "destroy_instance")
        assert callable(provider.destroy_instance)

        assert hasattr(provider, "health_check")
        assert callable(provider.health_check)

        assert hasattr(provider, "get_supported_languages")
        assert callable(provider.get_supported_languages)
