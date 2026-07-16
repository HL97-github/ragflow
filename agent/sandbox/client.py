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
Sandbox 客户端入口（给 Agent 组件提供统一执行接口）
================================================================================

【这个文件是干什么的？】
  对上层 Agent 组件暴露统一的 Sandbox 调用入口，包括加载当前启用的 provider、
  执行代码、健康检查和返回 provider 信息。

【在项目中的角色】
  - 它是 `agent.sandbox` 的客户端层，屏蔽“底层到底是本地、SSH、自托管、E2B 还是阿里云”。
  - 上层只需要调用 `execute_code()`，不需要自己关心 provider 的实例化和配置来源。

【几个初学者需要知道的概念】
  - Sandbox 用于安全执行 Agent 生成的代码。
  - provider 是“执行后端适配器”，可以接本地、E2B、SSH、阿里云、自托管容器池等实现。
  - 这里的全局 `_provider_manager` 充当懒加载单例，避免每次执行都重新装配 provider。

【谁调用它？】
  - 需要执行代码的 Agent 组件
  - 管理界面或健康检查相关逻辑
================================================================================
"""

import json
import logging
from typing import Dict, Any, Optional

from api.db.services.system_settings_service import SystemSettingsService
from agent.sandbox.providers import ProviderManager
from agent.sandbox.providers.base import ExecutionResult, SandboxProviderConfigError

logger = logging.getLogger(__name__)


# 全局 provider 管理器：按需初始化，整个进程内复用。
_provider_manager: Optional[ProviderManager] = None


def get_provider_manager() -> ProviderManager:
    """
    获取全局 provider 管理器实例。

    Returns:
        已装入当前 active provider 的 `ProviderManager`
    """
    global _provider_manager

    if _provider_manager is not None:
        return _provider_manager

    _provider_manager = ProviderManager()
    _load_provider_from_settings()

    return _provider_manager


def _load_provider_from_settings() -> None:
    """
    从系统设置中加载 Sandbox provider，并配置到 provider 管理器里。

    这个函数会先解析当前启用的 provider 类型，再读取该 provider 对应的配置。
    """
    global _provider_manager

    if _provider_manager is None:
        return

    try:
        provider_type = _resolve_provider_type()
        config = _load_provider_config(provider_type)

        # 按配置导入并实例化具体 provider。
        from agent.sandbox.providers import (
            SelfManagedProvider,
            AliyunCodeInterpreterProvider,
            E2BProvider,
            LocalProvider,
            SSHProvider,
        )

        provider_classes = {
            "self_managed": SelfManagedProvider,
            "aliyun_codeinterpreter": AliyunCodeInterpreterProvider,
            "e2b": E2BProvider,
            "local": LocalProvider,
            "ssh": SSHProvider,
        }

        if provider_type not in provider_classes:
            logger.error(f"Unknown provider type: {provider_type}")
            return

        provider_class = provider_classes[provider_type]
        provider = provider_class()

        # 初始化 provider；本地和 SSH 属于显式强依赖配置，初始化失败要直接抛错。
        if not provider.initialize(config):
            message = f"Failed to initialize sandbox provider: {provider_type}. Config keys: {list(config.keys())}"
            if provider_type in {"local", "ssh"}:
                raise SandboxProviderConfigError(message)
            logger.error(message)
            return

        # 把初始化成功的 provider 设为当前生效后端。
        _provider_manager.set_provider(provider_type, provider)
        logger.info(f"Sandbox provider '{provider_type}' initialized successfully")

    except SandboxProviderConfigError:
        raise
    except Exception as e:
        logger.error(f"Failed to load sandbox provider from settings: {e}")
        import traceback

        traceback.print_exc()


def _load_provider_config_from_settings(provider_type: str) -> Dict[str, Any]:
    """执行内部加载流程。"""
    provider_config_settings = SystemSettingsService.get_by_name(f"sandbox.{provider_type}")
    if not provider_config_settings:
        logger.warning(f"No configuration found for provider: {provider_type}")
        return {}

    try:
        return json.loads(provider_config_settings[0].value)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse sandbox config for {provider_type}: {e}")
        return {}


def _resolve_provider_type() -> str:
    """解析内部依赖或引用关系。"""
    provider_type_settings = SystemSettingsService.get_by_name("sandbox.provider_type")
    if not provider_type_settings:
        return "self_managed"
    return provider_type_settings[0].value


def _load_provider_config(provider_type: str) -> Dict[str, Any]:
    """执行内部加载流程。"""
    return _load_provider_config_from_settings(provider_type)


def reload_provider() -> None:
    """
    从系统设置重新加载 Sandbox provider。

    当管理后台修改了 Sandbox 配置后，可调用这里强制刷新当前 provider。
    """
    global _provider_manager
    _provider_manager = None
    _load_provider_from_settings()


def execute_code(code: str, language: str = "python", timeout: int = 30, arguments: Optional[Dict[str, Any]] = None) -> ExecutionResult:
    """
    在当前配置好的 Sandbox 中执行代码。

    这是 Agent 组件发起代码执行时最主要的统一入口。

    Args:
        code: 要执行的源码
        language: 编程语言（python、nodejs、javascript）
        timeout: 最大执行秒数
        arguments: 传给 `main()` 的可选参数字典

    Returns:
        包含 stdout、stderr、exit_code、metadata 的 `ExecutionResult`

    Raises:
        RuntimeError: 未配置 provider 或执行失败时抛出
    """
    provider_manager = get_provider_manager()

    if not provider_manager.is_configured():
        raise RuntimeError("No sandbox provider configured. Please configure sandbox settings in the admin panel.")

    provider = provider_manager.get_provider()
    provider_name = provider_manager.get_provider_name() or getattr(provider, "__class__", type(provider)).__name__

    logger.info(
        "CodeExec using sandbox provider '%s' (language=%s, timeout=%ss)",
        provider_name,
        language,
        timeout,
    )

    # 先创建一个执行实例；不同 provider 会把它映射到本地目录、远端工作区或云端 sandbox。
    instance = provider.create_instance(template=language)

    try:
        # 真正执行代码。
        result = provider.execute_code(instance_id=instance.instance_id, code=code, language=language, timeout=timeout, arguments=arguments)

        return result

    finally:
        # 无论执行是否成功，都尽量回收实例，避免残留临时目录或远端资源。
        try:
            provider.destroy_instance(instance.instance_id)
        except Exception as e:
            logger.warning(f"Failed to destroy sandbox instance {instance.instance_id}: {e}")


def health_check() -> bool:
    """
    检查当前 Sandbox provider 是否健康。

    Returns:
        已配置且健康返回 True，否则返回 False
    """
    try:
        provider_manager = get_provider_manager()

        if not provider_manager.is_configured():
            return False

        provider = provider_manager.get_provider()
        return provider.health_check()

    except Exception as e:
        logger.error(f"Sandbox health check failed: {e}")
        return False


def get_provider_info() -> Dict[str, Any]:
    """
    获取当前 Sandbox provider 的信息。

    Returns:
        包含 provider 信息的字典：
        - `provider_type`: 当前启用的 provider 类型
        - `configured`: 是否已配置 provider
        - `healthy`: provider 当前是否健康
    """
    try:
        provider_manager = get_provider_manager()

        return {
            "provider_type": provider_manager.get_provider_name(),
            "configured": provider_manager.is_configured(),
            "healthy": health_check(),
        }

    except Exception as e:
        logger.error(f"Failed to get provider info: {e}")
        return {
            "provider_type": None,
            "configured": False,
            "healthy": False,
        }
