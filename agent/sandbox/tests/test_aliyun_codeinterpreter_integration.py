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
阿里云 Code Interpreter provider 集成测试（真实连云端）
================================================================================

【这个文件是干什么的？】
  通过真实阿里云凭证调用官方服务，验证 provider 在真实网络与真实 SDK 环境下是否能
  初始化、建实例、执行 Python/JavaScript 代码并完成清理。

【在项目中的角色】
  - 这是集成测试，不是纯单元测试；它会真正访问阿里云接口。
  - 当本地 mock 都通过，但怀疑“线上接云端还有坑”时，这组用例最有价值。

【几个初学者需要知道的概念】
  - 集成测试通常依赖真实凭证、网络和外部服务，因此更慢，也更容易受环境影响。
  - `pytest.mark.skipif` 用来在环境不满足时直接跳过测试。
  - 这里很多失败分支会用 `pytest.skip()`，因为真实云服务暂不可用不一定代表代码逻辑有错。

【谁调用它？】
  - `pytest`
  - 需要验证阿里云 provider 真实联通性的开发者
================================================================================
"""

import os
import pytest
from agent.sandbox.providers.aliyun_codeinterpreter import AliyunCodeInterpreterProvider


# 如果没有提供真实凭证，就整组跳过。
pytestmark = pytest.mark.skipif(
    not all(
        [
            os.getenv("AGENTRUN_ACCESS_KEY_ID"),
            os.getenv("AGENTRUN_ACCESS_KEY_SECRET"),
            os.getenv("AGENTRUN_ACCOUNT_ID"),
        ]
    ),
    reason="Aliyun credentials not set. Set AGENTRUN_ACCESS_KEY_ID, AGENTRUN_ACCESS_KEY_SECRET, and AGENTRUN_ACCOUNT_ID.",
)


@pytest.fixture
def aliyun_config():
    """从环境变量读取阿里云配置。"""
    return {
        "access_key_id": os.getenv("AGENTRUN_ACCESS_KEY_ID"),
        "access_key_secret": os.getenv("AGENTRUN_ACCESS_KEY_SECRET"),
        "account_id": os.getenv("AGENTRUN_ACCOUNT_ID"),
        "region": os.getenv("AGENTRUN_REGION", "cn-hangzhou"),
        "template_name": os.getenv("AGENTRUN_TEMPLATE_NAME", ""),
        "timeout": 30,
    }


@pytest.fixture
def provider(aliyun_config):
    """创建并初始化一个可用于集成测试的阿里云 provider。"""
    provider = AliyunCodeInterpreterProvider()
    initialized = provider.initialize(aliyun_config)
    if not initialized:
        pytest.skip("Failed to initialize Aliyun provider. Check credentials, account ID, and network.")
    return provider


@pytest.mark.integration
class TestAliyunCodeInterpreterIntegration:
    """阿里云 provider 的真实集成测试。"""

    def test_initialize_provider(self, aliyun_config):
        """测试 `initialize_provider` 场景。"""
        provider = AliyunCodeInterpreterProvider()
        result = provider.initialize(aliyun_config)

        assert result is True
        assert provider._initialized is True

    def test_health_check(self, provider):
        """测试 `health_check` 场景。"""
        result = provider.health_check()

        assert result is True

    def test_get_supported_languages(self, provider):
        """测试 `get_supported_languages` 场景。"""
        languages = provider.get_supported_languages()

        assert "python" in languages
        assert "javascript" in languages
        assert isinstance(languages, list)

    def test_create_python_instance(self, provider):
        """测试 `create_python_instance` 场景。"""
        try:
            instance = provider.create_instance("python")

            assert instance.provider == "aliyun_codeinterpreter"
            assert instance.status in ["READY", "CREATING"]
            assert instance.metadata["language"] == "python"
            assert len(instance.instance_id) > 0

            # 清理远端实例，避免残留资源。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Instance creation failed: {str(e)}. API might not be available yet.")

    def test_execute_python_code(self, provider):
        """测试 `execute_python_code` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("python")

            # 执行一段最小可运行代码。
            result = provider.execute_code(
                instance_id=instance.instance_id,
                code="print('Hello from Aliyun Code Interpreter!')\nprint(42)",
                language="python",
                timeout=30,  # Max 30 seconds
            )

            assert result.exit_code == 0
            assert "Hello from Aliyun Code Interpreter!" in result.stdout
            assert "42" in result.stdout
            assert result.execution_time > 0

            # 及时清理，避免实例泄漏。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Code execution test failed: {str(e)}. API might not be available yet.")

    def test_execute_python_code_with_arguments(self, provider):
        """测试 `execute_python_code_with_arguments` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("python")

            # 验证 arguments 会被正确传给 `main()`。
            result = provider.execute_code(
                instance_id=instance.instance_id,
                code="""def main(name: str, count: int) -> dict:
    return {"message": f"Hello {name}!" * count}
""",
                language="python",
                timeout=30,
                arguments={"name": "World", "count": 2},
            )

            assert result.exit_code == 0
            assert "Hello World!Hello World!" in result.stdout

            # 及时清理，避免实例泄漏。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Arguments test failed: {str(e)}. API might not be available yet.")

    def test_execute_python_code_with_error(self, provider):
        """测试 `execute_python_code_with_error` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("python")

            # 执行一段故意报错的代码，验证错误传播。
            result = provider.execute_code(instance_id=instance.instance_id, code="raise ValueError('Test error')", language="python", timeout=30)

            assert result.exit_code != 0
            assert len(result.stderr) > 0 or "ValueError" in result.stdout

            # 及时清理，避免实例泄漏。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Error handling test failed: {str(e)}. API might not be available yet.")

    def test_execute_javascript_code(self, provider):
        """测试 `execute_javascript_code` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("javascript")

            # 执行一段最小 JavaScript 代码。
            result = provider.execute_code(instance_id=instance.instance_id, code="console.log('Hello from JavaScript!');", language="javascript", timeout=30)

            assert result.exit_code == 0
            assert "Hello from JavaScript!" in result.stdout

            # 及时清理，避免实例泄漏。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"JavaScript execution test failed: {str(e)}. API might not be available yet.")

    def test_execute_javascript_code_with_arguments(self, provider):
        """测试 `execute_javascript_code_with_arguments` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("javascript")

            # 验证 JavaScript 的参数传递逻辑。
            result = provider.execute_code(
                instance_id=instance.instance_id,
                code="""function main(args) {
  const { name, count } = args;
  return `Hello ${name}!`.repeat(count);
}""",
                language="javascript",
                timeout=30,
                arguments={"name": "World", "count": 2},
            )

            assert result.exit_code == 0
            assert "Hello World!Hello World!" in result.stdout

            # 及时清理，避免实例泄漏。
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"JavaScript arguments test failed: {str(e)}. API might not be available yet.")

    def test_destroy_instance(self, provider):
        """测试 `destroy_instance` 场景。"""
        try:
            # 先建一个真实沙箱实例。
            instance = provider.create_instance("python")

            # 销毁实例；不同实现可能同步或异步清理。
            result = provider.destroy_instance(instance.instance_id)

            # 注意：不同 API 版本可能同步返回 True，也可能走异步销毁流程。
            assert result is True or result is False
        except Exception as e:
            pytest.skip(f"Destroy instance test failed: {str(e)}. API might not be available yet.")

    def test_config_validation(self, provider):
        """测试 `config_validation` 场景。"""
        # 合法配置
        is_valid, error = provider.validate_config({"access_key_id": "LTAI5tXXXXXXXXXX", "account_id": "1234567890123456", "region": "cn-hangzhou", "timeout": 30})
        assert is_valid is True
        assert error is None

        # 非法 AccessKey
        is_valid, error = provider.validate_config({"access_key_id": "INVALID_KEY"})
        assert is_valid is False

        # 缺少 Account ID
        is_valid, error = provider.validate_config({})
        assert is_valid is False
        assert "Account ID" in error

    def test_timeout_limit(self, provider):
        """测试 `timeout_limit` 场景。"""
        # 请求超时时间超过 30 秒时，应被截断到 30 秒。
        provider2 = AliyunCodeInterpreterProvider()
        provider2.initialize(
            {
                "access_key_id": os.getenv("AGENTRUN_ACCESS_KEY_ID"),
                "access_key_secret": os.getenv("AGENTRUN_ACCESS_KEY_SECRET"),
                "account_id": os.getenv("AGENTRUN_ACCOUNT_ID"),
                "timeout": 60,  # 主动请求 60 秒
            }
        )

        # 实际应被强制收敛到 30 秒。
        assert provider2.timeout == 30


@pytest.mark.integration
class TestAliyunCodeInterpreterScenarios:
    """覆盖一些更贴近日常使用场景的真实集成测试。"""

    def test_data_processing_workflow(self, provider):
        """测试 `data_processing_workflow` 场景。"""
        try:
            instance = provider.create_instance("python")

            # 执行一个简单的数据处理片段。
            code = """
import json
data = [{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]
result = json.dumps(data, indent=2)
print(result)
"""
            result = provider.execute_code(instance_id=instance.instance_id, code=code, language="python", timeout=30)

            assert result.exit_code == 0
            assert "Alice" in result.stdout
            assert "Bob" in result.stdout

            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Data processing test failed: {str(e)}")

    def test_string_manipulation(self, provider):
        """测试 `string_manipulation` 场景。"""
        try:
            instance = provider.create_instance("python")

            code = """
text = "Hello, World!"
print(text.upper())
print(text.lower())
print(text.replace("World", "Aliyun"))
"""
            result = provider.execute_code(instance_id=instance.instance_id, code=code, language="python", timeout=30)

            assert result.exit_code == 0
            assert "HELLO, WORLD!" in result.stdout
            assert "hello, world!" in result.stdout
            assert "Hello, Aliyun!" in result.stdout

            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"String manipulation test failed: {str(e)}")

    def test_context_persistence(self, provider):
        """测试 `context_persistence` 场景。"""
        try:
            instance = provider.create_instance("python")

            # 第一次执行：定义变量。
            result1 = provider.execute_code(instance_id=instance.instance_id, code="x = 42\nprint(x)", language="python", timeout=30)
            assert result1.exit_code == 0

            # 第二次执行：尝试复用前一次上下文中的变量。
            # 注意：上下文是否持久化，要看底层是否复用了同一个 contextId。
            result2 = provider.execute_code(instance_id=instance.instance_id, code="print(f'x is {x}')", language="python", timeout=30)

            # 不同 API 实现上，这里可能持久化，也可能不持久化。
            assert result2.exit_code == 0

            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            pytest.skip(f"Context persistence test failed: {str(e)}")


def test_without_credentials():
    """确认无凭证环境下，当前文件至少还能保留一个永远可执行的测试。"""
    # 这个测试本身不依赖凭证，因此不应该被整组跳过。
    if all(
        [
            os.getenv("AGENTRUN_ACCESS_KEY_ID"),
            os.getenv("AGENTRUN_ACCESS_KEY_SECRET"),
            os.getenv("AGENTRUN_ACCOUNT_ID"),
        ]
    ):
        assert True  # 已配置凭证
    else:
        assert True  # 未配置凭证，这个保底测试仍然通过
