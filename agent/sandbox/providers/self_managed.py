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
自托管 Sandbox provider（对接仓库内置 executor_manager）
================================================================================

【这个文件是干什么的？】
  提供一个“自托管”版 provider：通过 HTTP 调用仓库现有的 `executor_manager`，
  让它使用容器池来执行 Agent 代码。

【在项目中的角色】
  - 它是当前仓库里最贴近正式运行路径的 provider 之一。
  - 上层只看统一接口；底层真正的容器管理、资源限制和隔离由 `executor_manager` 负责。

【几个初学者需要知道的概念】
  - self-managed 的意思是“由我们自己部署执行服务”，不是调用第三方 SaaS。
  - 这里的 provider 更像 HTTP 客户端适配层，本身不直接起容器。
  - `executor_manager` 会管理容器池，因此这里创建的 instance 更多是逻辑句柄。

【谁调用它？】
  - `agent/sandbox/client.py`
  - `agent/sandbox/tests/test_providers.py`
================================================================================
"""

import base64
import os
import time
import uuid
from typing import Dict, Any, List, Optional

import requests

from .base import SandboxProvider, SandboxInstance, ExecutionResult


class SelfManagedProvider(SandboxProvider):
    """
    基于自托管执行器的 Sandbox provider。

    它通过 HTTP 调用 `executor_manager`，由后者管理容器池并完成真实代码执行。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.endpoint: str = "http://sandbox-executor-manager:9385"
        self.timeout: int = 30
        self.max_retries: int = 3
        self.pool_size: int = 3
        self._initialized: bool = False

    def initialize(self, config: Dict[str, Any]) -> bool:
        """
        使用配置初始化 provider。

        Args:
            config: 配置字典，常见字段包括：
                - `endpoint`: HTTP 入口地址
                - `timeout`: 请求超时时间，单位秒
                - `max_retries`: 最大重试次数
                - `pool_size`: 容器池大小（信息展示用）

        Returns:
            初始化成功返回 True，否则返回 False
        """
        self.endpoint = config.get("endpoint", "http://sandbox-executor-manager:9385")
        self.timeout = config.get("timeout", 30)
        self.max_retries = config.get("max_retries", 3)
        self.pool_size = config.get("executor_manager_pool_size", config.get("pool_size", 3))

        # 初始化时先确认执行服务可达，避免把不可用 provider 设成 active。
        if not self.health_check():
            return False

        self._initialized = True
        return True

    def create_instance(self, template: str = "python") -> SandboxInstance:
        """
        创建一个新的逻辑 Sandbox 实例。

        注意：自托管 provider 的真实实例由 `executor_manager` 容器池内部管理；
        这里返回的主要是给上层跟踪流程用的逻辑句柄。

        Args:
            template: 编程语言（如 `python`、`nodejs`）

        Returns:
            代表该实例的 `SandboxInstance`

        Raises:
            RuntimeError: 创建失败时抛出
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # 统一语言标识，避免上层传入别名。
        language = self._normalize_language(template)

        # 真正的容器生命周期由执行器内部维护；这里自己生成一个逻辑实例 ID 供上层跟踪。
        instance_id = str(uuid.uuid4())

        return SandboxInstance(
            instance_id=instance_id,
            provider="self_managed",
            status="running",
            metadata={
                "language": language,
                "endpoint": self.endpoint,
                "pool_size": self.pool_size,
            },
        )

    def execute_code(self, instance_id: str, code: str, language: str, timeout: int = 10, arguments: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        在自托管执行器中执行代码。

        Args:
            instance_id: 逻辑实例 ID（自托管实现里主要用于跟踪）
            code: 要执行的源码
            language: 编程语言（如 python、nodejs、javascript）
            timeout: 最大执行秒数
            arguments: 传给 `main()` 的可选参数字典

        Returns:
            包含 stdout、stderr、exit_code、metadata 的 `ExecutionResult`

        Raises:
            RuntimeError: 执行失败时抛出
            TimeoutError: 执行超时时抛出
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # 统一语言标识，和执行器约定保持一致。
        normalized_lang = self._normalize_language(language)

        # 组装请求体，把源码编码后发给执行器服务。
        code_b64 = base64.b64encode(code.encode("utf-8")).decode("utf-8")
        payload = {"code_b64": code_b64, "language": normalized_lang, "arguments": arguments or {}}

        url = f"{self.endpoint}/run"
        exec_timeout = timeout or self.timeout

        start_time = time.time()

        try:
            response = requests.post(url, json=payload, timeout=exec_timeout, headers={"Content-Type": "application/json"})

            execution_time = time.time() - start_time

            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text}")

            result = response.json()
            structured_result = result.get("result") or {}

            return ExecutionResult(
                stdout=result.get("stdout", ""),
                stderr=result.get("stderr", ""),
                exit_code=result.get("exit_code", 0),
                execution_time=execution_time,
                metadata={
                    "status": result.get("status"),
                    "time_used_ms": result.get("time_used_ms"),
                    "memory_used_kb": result.get("memory_used_kb"),
                    "detail": result.get("detail"),
                    "instance_id": instance_id,
                    "artifacts": result.get("artifacts", []),
                    "result_present": structured_result.get("present", False),
                    "result_value": structured_result.get("value"),
                    "result_type": structured_result.get("type"),
                },
            )

        except requests.Timeout:
            execution_time = time.time() - start_time
            raise TimeoutError(f"Execution timed out after {exec_timeout} seconds")

        except requests.RequestException as e:
            raise RuntimeError(f"HTTP request failed: {str(e)}")

    def destroy_instance(self, instance_id: str) -> bool:
        """
        销毁一个逻辑 Sandbox 实例。

        注意：对自托管 provider 来说，真实实例会在执行结束后由 `executor_manager`
        自动归还到内部池中；因此这里主要是逻辑层的 no-op。

        Args:
            instance_id: 要销毁的实例 ID

        Returns:
            True（对自托管实现来说这里恒为成功）
        """
        # 容器生命周期由 `executor_manager` 自己管理，执行完成后会自动回收到池中。
        return True

    def health_check(self) -> bool:
        """
        检查 provider 是否健康、执行器接口是否可达。

        Returns:
            健康时返回 True，否则返回 False
        """
        try:
            url = f"{self.endpoint}/healthz"
            response = requests.get(url, timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def get_supported_languages(self) -> List[str]:
        """
        返回支持的语言列表。

        Returns:
            语言标识列表
        """
        return ["python", "nodejs", "javascript"]

    @staticmethod
    def get_config_schema() -> Dict[str, Dict]:
        """
        返回自托管 provider 的配置 schema。

        Returns:
            字段 schema 字典
        """
        return {
            "endpoint": {
                "type": "string",
                "required": True,
                "label": "Executor Manager Endpoint",
                "placeholder": "http://sandbox-executor-manager:9385",
                "default": "http://sandbox-executor-manager:9385",
                "description": "HTTP endpoint used by RAGFlow to call sandbox-executor-manager.",
                "scope": "runtime",
                "readonly": False,
            },
            "timeout": {
                "type": "integer",
                "required": False,
                "label": "Request Timeout (seconds)",
                "default": 30,
                "min": 5,
                "max": 300,
                "description": "Maximum request time for a single code execution call. Unit: seconds.",
                "scope": "runtime",
                "readonly": False,
            },
            "executor_manager_image": {
                "type": "string",
                "required": False,
                "label": "Executor Manager Image",
                "default": os.getenv("SANDBOX_EXECUTOR_MANAGER_IMAGE", "infiniflow/sandbox-executor-manager:latest"),
                "description": "Docker image used by sandbox-executor-manager.",
                "scope": "deployment",
                "readonly": True,
            },
            "executor_manager_pool_size": {
                "type": "integer",
                "required": False,
                "label": "Container Pool Size",
                "default": int(os.getenv("SANDBOX_EXECUTOR_MANAGER_POOL_SIZE", "3")),
                "min": 1,
                "max": 100,
                "description": "Container pool size used by sandbox-executor-manager.",
                "scope": "deployment",
                "readonly": True,
            },
            "base_python_image": {
                "type": "string",
                "required": False,
                "label": "Base Python Image",
                "default": os.getenv("SANDBOX_BASE_PYTHON_IMAGE", "infiniflow/sandbox-base-python:latest"),
                "description": "Python runtime image used by executor-managed containers.",
                "scope": "deployment",
                "readonly": True,
            },
            "base_nodejs_image": {
                "type": "string",
                "required": False,
                "label": "Base Node.js Image",
                "default": os.getenv("SANDBOX_BASE_NODEJS_IMAGE", "infiniflow/sandbox-base-nodejs:latest"),
                "description": "Node.js runtime image used by executor-managed containers.",
                "scope": "deployment",
                "readonly": True,
            },
            "executor_manager_port": {
                "type": "integer",
                "required": False,
                "label": "Executor Manager Port",
                "default": int(os.getenv("SANDBOX_EXECUTOR_MANAGER_PORT", "9385")),
                "min": 1,
                "max": 65535,
                "description": "Host port exposed by sandbox-executor-manager.",
                "scope": "deployment",
                "readonly": True,
            },
            "enable_seccomp": {
                "type": "boolean",
                "required": False,
                "label": "Enable Seccomp",
                "default": os.getenv("SANDBOX_ENABLE_SECCOMP", "false").lower() == "true",
                "description": "Whether sandbox-executor-manager starts containers with seccomp enabled.",
                "scope": "deployment",
                "readonly": True,
            },
            "max_memory": {
                "type": "string",
                "required": False,
                "label": "Max Memory",
                "default": os.getenv("SANDBOX_MAX_MEMORY", "256m"),
                "description": "Memory limit applied to each sandbox container. Common format: 256m or 1g.",
                "scope": "deployment",
                "readonly": True,
            },
            "sandbox_timeout": {
                "type": "string",
                "required": False,
                "label": "Sandbox Timeout",
                "default": os.getenv("SANDBOX_TIMEOUT", "10s"),
                "description": "Executor-manager container timeout for each sandbox run. Common format: 10s or 1m.",
                "scope": "deployment",
                "readonly": True,
            },
        }

    def _normalize_language(self, language: str) -> str:
        """
        把语言标识归一化成 `executor_manager` 接受的格式。

        Args:
            language: 语言标识（如 python、python3、nodejs、javascript）

        Returns:
            归一化后的语言标识
        """
        if not language:
            return "python"

        lang_lower = language.lower()
        if lang_lower in ("python", "python3"):
            return "python"
        elif lang_lower in ("javascript", "nodejs"):
            return "nodejs"
        else:
            return language

    def validate_config(self, config: dict) -> tuple[bool, Optional[str]]:
        """
        校验自托管 provider 的配置。

        这里会在基础 schema 之外，补充 URL、超时、重试次数等自定义校验。

        Args:
            config: 要校验的配置字典

        Returns:
            `(is_valid, error_message)` 二元组
        """
        # 校验 endpoint URL 基本格式。
        endpoint = config.get("endpoint", "")
        if endpoint:
            # 允许标准 HTTP/HTTPS URL，也兼容一些本地开发场景。
            import re

            url_pattern = r"^(https?://|http://localhost|http://[\d\.]+:[a-z]+:[/]|http://[\w\.]+:)"
            if not re.match(url_pattern, endpoint):
                return False, f"Invalid endpoint format: {endpoint}. Must start with http:// or https://"

        # 校验容器池大小必须为正数。
        pool_size = config.get("executor_manager_pool_size", config.get("pool_size", 3))
        if isinstance(pool_size, int) and pool_size <= 0:
            return False, "Pool size must be greater than 0"

        # 校验超时时间范围，避免明显不合理的配置。
        timeout = config.get("timeout", 30)
        if isinstance(timeout, int) and (timeout < 1 or timeout > 600):
            return False, "Timeout must be between 1 and 600 seconds"

        # 校验最大重试次数范围。
        max_retries = config.get("max_retries", 3)
        if isinstance(max_retries, int) and (max_retries < 0 or max_retries > 10):
            return False, "Max retries must be between 0 and 10"

        return True, None
