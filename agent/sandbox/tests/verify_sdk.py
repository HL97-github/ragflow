#!/usr/bin/env python3
"""
================================================================================
阿里云 SDK 快速校验脚本（检查 provider 与依赖是否就绪）
================================================================================

【这个文件是干什么的？】
  用一个可直接运行的小脚本，快速验证阿里云 Code Interpreter provider 是否能导入，
  以及官方 `agentrun-sdk` 依赖是否安装完整。

【在项目中的角色】
  - 它属于测试辅助文件，不是正式单元测试。
  - 当开发者怀疑“provider 写好了，但 SDK 依赖没装对”时，这个脚本能先做一次低成本排查。

【几个初学者需要知道的概念】
  - 这类脚本更偏“环境自检”，和 `pytest` 用例的职责不同。
  - `importlib.util.find_spec()` 可以用来探测模块是否可导入。
  - `sys.path.insert(0, ".")` 是为了优先按仓库当前目录导入本地代码。

【谁调用它？】
  - 开发者手动运行
  - 排查阿里云 provider / SDK 环境问题时的辅助流程
================================================================================
"""

import importlib.util
import sys

sys.path.insert(0, ".")

print("=" * 60)
print("Aliyun Code Interpreter Provider - SDK Verification")
print("=" * 60)

# 测试 1：确认 provider 模块能正常导入。
print("\n[1/5] Testing provider import...")
try:
    from agent.sandbox.providers.aliyun_codeinterpreter import AliyunCodeInterpreterProvider

    print("✓ Provider imported successfully")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# 测试 2：确认 provider 类具备约定的方法。
print("\n[2/5] Testing provider class...")
provider = AliyunCodeInterpreterProvider()
assert hasattr(provider, "initialize")
assert hasattr(provider, "create_instance")
assert hasattr(provider, "execute_code")
assert hasattr(provider, "destroy_instance")
assert hasattr(provider, "health_check")
print("✓ Provider has all required methods")

# 测试 3：确认官方 SDK 相关模块都可用。
print("\n[3/5] Testing SDK imports...")
try:
    # 先用 importlib 探测 SDK 是否存在，避免直接 import 报错信息不够聚焦。
    if importlib.util.find_spec("agentrun.sandbox") is None or importlib.util.find_spec("agentrun.utils.config") is None or importlib.util.find_spec("agentrun.utils.exception") is None:
        raise ImportError("agentrun SDK not found")

    # 再实际导入一次；赋给 `_` 是为了明确这些导入是刻意未使用。
    from agentrun.sandbox import CodeInterpreterSandbox, TemplateType, CodeLanguage
    from agentrun.utils.config import Config
    from agentrun.utils.exception import ServerError

    _ = (CodeInterpreterSandbox, TemplateType, CodeLanguage, Config, ServerError)

    print("✓ SDK modules imported successfully")
except ImportError as e:
    print(f"✗ SDK import failed: {e}")
    sys.exit(1)

# 测试 4：确认配置 schema 至少包含必要字段。
print("\n[4/5] Testing configuration schema...")
schema = AliyunCodeInterpreterProvider.get_config_schema()
required_fields = ["access_key_id", "access_key_secret", "account_id"]
for field in required_fields:
    assert field in schema
    assert schema[field]["required"] is True
print(f"✓ All required fields present: {', '.join(required_fields)}")

# 测试 5：确认 provider 宣告的语言能力符合预期。
print("\n[5/5] Testing supported languages...")
languages = provider.get_supported_languages()
assert "python" in languages
assert "javascript" in languages
print(f"✓ Supported languages: {', '.join(languages)}")

print("\n" + "=" * 60)
print("All verification tests passed! ✓")
print("=" * 60)
print("\nNote: This provider now uses the official agentrun-sdk.")
print("SDK Documentation: https://github.com/Serverless-Devs/agentrun-sdk-python")
print("API Documentation: https://help.aliyun.com/zh/functioncompute/fc/sandbox-sandbox-code-interepreter")
