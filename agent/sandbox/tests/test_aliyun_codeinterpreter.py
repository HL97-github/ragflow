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
阿里云 Code Interpreter provider 单元测试（以 mock 为主）
================================================================================

【这个文件是干什么的？】
  覆盖阿里云 Code Interpreter provider 的初始化、建实例、执行代码、配置校验、
  语言归一化等逻辑，重点验证 Python 侧的适配层行为是否符合预期。

【在项目中的角色】
  - 它是阿里云 provider 的快速回归测试，不依赖真实云凭证。
  - 这里主要 mock `agentrun-sdk`，用来验证调用参数、结果解析和错误分支。

【几个初学者需要知道的概念】
  - mock 单元测试不真的连到阿里云，而是模拟 SDK 返回值。
  - `context.execute()` 可以理解为“在已创建的沙箱上下文里执行一段代码”。
  - 结构化结果 marker 用来承载 `main()` 的返回值，不和普通 stdout 混在一起。

【谁调用它？】
  - `pytest`
  - 修改 `agent/sandbox/providers/aliyun_codeinterpreter.py` 的开发者
================================================================================
"""

import pytest
from unittest.mock import patch, MagicMock

from agent.sandbox.providers.base import SandboxProvider
from agent.sandbox.providers.aliyun_codeinterpreter import AliyunCodeInterpreterProvider


class TestAliyunCodeInterpreterProvider:
    """测试 `AliyunCodeInterpreterProvider` 的核心实现。"""

    def test_provider_initialization(self):
        """测试 `provider_initialization` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        assert provider.access_key_id == ""
        assert provider.access_key_secret == ""
        assert provider.account_id == ""
        assert provider.region == "cn-hangzhou"
        assert provider.template_name == ""
        assert provider.timeout == 30
        assert not provider._initialized

    @patch("agentrun.sandbox.Template")
    def test_initialize_success(self, mock_template):
        """测试 `initialize_success` 场景。"""
        # 模拟健康检查成功。
        mock_template.list_templates.return_value = []

        provider = AliyunCodeInterpreterProvider()
        result = provider.initialize(
            {
                "access_key_id": "LTAI5tXXXXXXXXXX",
                "access_key_secret": "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
                "account_id": "1234567890123456",
                "region": "cn-hangzhou",
                "template_name": "python-sandbox",
                "timeout": 20,
            }
        )

        assert result is True
        assert provider.access_key_id == "LTAI5tXXXXXXXXXX"
        assert provider.access_key_secret == "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
        assert provider.account_id == "1234567890123456"
        assert provider.region == "cn-hangzhou"
        assert provider.template_name == "python-sandbox"
        assert provider.timeout == 20
        assert provider._initialized

    def test_initialize_missing_credentials(self):
        """测试 `initialize_missing_credentials` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        # 缺少 `access_key_id`
        result = provider.initialize({"access_key_secret": "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"})
        assert result is False

        # 缺少 `access_key_secret`
        result = provider.initialize({"access_key_id": "LTAI5tXXXXXXXXXX"})
        assert result is False

        # 缺少 `account_id`
        provider2 = AliyunCodeInterpreterProvider()
        result = provider2.initialize({"access_key_id": "LTAI5tXXXXXXXXXX", "access_key_secret": "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"})
        assert result is False

    @patch("agentrun.sandbox.Template")
    def test_initialize_default_config(self, mock_template):
        """测试 `initialize_default_config` 场景。"""
        mock_template.list_templates.return_value = []

        provider = AliyunCodeInterpreterProvider()
        result = provider.initialize({"access_key_id": "LTAI5tXXXXXXXXXX", "access_key_secret": "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX", "account_id": "1234567890123456"})

        assert result is True
        assert provider.region == "cn-hangzhou"
        assert provider.template_name == ""

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Template")
    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_create_instance_python(self, mock_sandbox_class, mock_template):
        """测试 `create_instance_python` 场景。"""
        # 模拟创建实例成功。
        mock_sandbox = MagicMock()
        mock_sandbox.sandbox_id = "01JCED8Z9Y6XQVK8M2NRST5WXY"
        mock_sandbox_class.create.return_value = mock_sandbox
        mock_template.get_by_name.return_value = MagicMock()

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        instance = provider.create_instance("python")

        assert instance.provider == "aliyun_codeinterpreter"
        assert instance.status == "READY"
        assert instance.metadata["language"] == "python"

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Template")
    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_create_instance_javascript(self, mock_sandbox_class, mock_template):
        """测试 `create_instance_javascript` 场景。"""
        mock_sandbox = MagicMock()
        mock_sandbox.sandbox_id = "01JCED8Z9Y6XQVK8M2NRST5WXY"
        mock_sandbox_class.create.return_value = mock_sandbox
        mock_template.get_by_name.return_value = MagicMock()

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        instance = provider.create_instance("javascript")

        assert instance.metadata["language"] == "javascript"

    def test_create_instance_not_initialized(self):
        """测试 `create_instance_not_initialized` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        with pytest.raises(RuntimeError, match="Provider not initialized"):
            provider.create_instance("python")

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_execute_code_success(self, mock_sandbox_class):
        """测试 `execute_code_success` 场景。"""
        # 模拟已连接到远端 sandbox。
        mock_sandbox = MagicMock()
        mock_sandbox.context.execute.return_value = {
            "results": [{"type": "stdout", "text": "Hello, World!"}, {"type": "result", "text": "None"}, {"type": "endOfExecution", "status": "ok"}],
            "contextId": "kernel-12345-67890",
        }
        mock_sandbox_class.connect.return_value = mock_sandbox

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        result = provider.execute_code(instance_id="01JCED8Z9Y6XQVK8M2NRST5WXY", code="print('Hello, World!')", language="python", timeout=10)

        assert result.stdout == "Hello, World!"
        assert result.stderr == ""
        assert result.exit_code == 0
        assert result.execution_time > 0

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_execute_code_timeout(self, mock_sandbox_class):
        """测试 `execute_code_timeout` 场景。"""
        from agentrun.utils.exception import ServerError

        mock_sandbox = MagicMock()
        mock_sandbox.context.execute.side_effect = ServerError(408, "Request timeout")
        mock_sandbox_class.connect.return_value = mock_sandbox

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        with pytest.raises(TimeoutError, match="Execution timed out"):
            provider.execute_code(instance_id="01JCED8Z9Y6XQVK8M2NRST5WXY", code="while True: pass", language="python", timeout=5)

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_execute_code_with_error(self, mock_sandbox_class):
        """测试 `execute_code_with_error` 场景。"""
        mock_sandbox = MagicMock()
        mock_sandbox.context.execute.return_value = {
            "results": [{"type": "stderr", "text": "Traceback..."}, {"type": "error", "text": "NameError: name 'x' is not defined"}, {"type": "endOfExecution", "status": "error"}]
        }
        mock_sandbox_class.connect.return_value = mock_sandbox

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        result = provider.execute_code(instance_id="01JCED8Z9Y6XQVK8M2NRST5WXY", code="print(x)", language="python")

        assert result.exit_code != 0
        assert len(result.stderr) > 0

    @patch("agent.sandbox.providers.aliyun_codeinterpreter.Sandbox")
    def test_execute_code_uses_structured_result_marker_for_async_javascript(self, mock_sandbox_class):
        """测试 `execute_code_uses_structured_result_marker_for_async_javascript` 场景。"""
        mock_sandbox = MagicMock()
        mock_sandbox.context.execute.return_value = {
            "results": [{"type": "stdout", "text": "__RAGFLOW_RESULT__:eyJwcmVzZW50Ijp0cnVlLCJ2YWx1ZSI6eyJhIjoiYiJ9LCJ0eXBlIjoianNvbiJ9"}],
            "contextId": "kernel-12345-67890",
        }
        mock_sandbox_class.connect.return_value = mock_sandbox

        provider = AliyunCodeInterpreterProvider()
        provider._initialized = True
        provider._config = MagicMock()

        result = provider.execute_code(
            instance_id="01JCED8Z9Y6XQVK8M2NRST5WXY",
            code="async function main(args) { return { a: 'b' }; }",
            language="javascript",
            timeout=10,
        )

        wrapped_code = mock_sandbox.context.execute.call_args.kwargs["code"]
        assert "__RAGFLOW_RESULT__:" in wrapped_code
        assert "await Promise.resolve(main(" in wrapped_code
        assert result.metadata["result_present"] is True
        assert result.metadata["result_value"] == {"a": "b"}
        assert result.metadata["result_type"] == "json"

    def test_get_supported_languages(self):
        """测试 `get_supported_languages` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        languages = provider.get_supported_languages()

        assert "python" in languages
        assert "javascript" in languages

    def test_get_config_schema(self):
        """测试 `get_config_schema` 场景。"""
        schema = AliyunCodeInterpreterProvider.get_config_schema()

        assert "access_key_id" in schema
        assert schema["access_key_id"]["required"] is True

        assert "access_key_secret" in schema
        assert schema["access_key_secret"]["required"] is True

        assert "account_id" in schema
        assert schema["account_id"]["required"] is True

        assert "region" in schema
        assert "template_name" in schema
        assert "timeout" in schema

    def test_validate_config_success(self):
        """测试 `validate_config_success` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        is_valid, error_msg = provider.validate_config({"access_key_id": "LTAI5tXXXXXXXXXX", "account_id": "1234567890123456", "region": "cn-hangzhou"})

        assert is_valid is True
        assert error_msg is None

    def test_validate_config_invalid_access_key(self):
        """测试 `validate_config_invalid_access_key` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        is_valid, error_msg = provider.validate_config({"access_key_id": "INVALID_KEY"})

        assert is_valid is False
        assert "AccessKey ID format" in error_msg

    def test_validate_config_missing_account_id(self):
        """测试 `validate_config_missing_account_id` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        is_valid, error_msg = provider.validate_config({})

        assert is_valid is False
        assert "Account ID" in error_msg

    def test_validate_config_invalid_region(self):
        """测试 `validate_config_invalid_region` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        is_valid, error_msg = provider.validate_config(
            {
                "access_key_id": "LTAI5tXXXXXXXXXX",
                "account_id": "1234567890123456",  # Provide required field
                "region": "us-west-1",
            }
        )

        assert is_valid is False
        assert "Invalid region" in error_msg

    def test_validate_config_invalid_timeout(self):
        """测试 `validate_config_invalid_timeout` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        is_valid, error_msg = provider.validate_config(
            {
                "access_key_id": "LTAI5tXXXXXXXXXX",
                "account_id": "1234567890123456",  # Provide required field
                "timeout": 60,
            }
        )

        assert is_valid is False
        assert "Timeout must be between 1 and 30 seconds" in error_msg

    def test_normalize_language_python(self):
        """测试 `normalize_language_python` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        assert provider._normalize_language("python") == "python"
        assert provider._normalize_language("python3") == "python"
        assert provider._normalize_language("PYTHON") == "python"

    def test_normalize_language_javascript(self):
        """测试 `normalize_language_javascript` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        assert provider._normalize_language("javascript") == "javascript"
        assert provider._normalize_language("nodejs") == "javascript"
        assert provider._normalize_language("JavaScript") == "javascript"


class TestAliyunCodeInterpreterInterface:
    """测试阿里云 provider 是否正确实现了统一接口。"""

    def test_aliyun_provider_is_abstract(self):
        """测试 `aliyun_provider_is_abstract` 场景。"""
        provider = AliyunCodeInterpreterProvider()

        assert isinstance(provider, SandboxProvider)

    def test_aliyun_provider_has_abstract_methods(self):
        """测试 `aliyun_provider_has_abstract_methods` 场景。"""
        provider = AliyunCodeInterpreterProvider()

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
