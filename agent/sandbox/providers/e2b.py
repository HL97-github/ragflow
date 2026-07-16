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
E2B Sandbox provider（对接 E2B 云端执行后端）
================================================================================

【这个文件是干什么的？】
  定义 E2B provider 的适配层，目标是把 RAGFlow 统一的 Sandbox 接口映射到
  E2B Cloud 的沙箱执行能力上。

【在项目中的角色】
  - 它代表一种“外部 SaaS 执行后端”接法。
  - 目前实现仍偏骨架化，很多地方保留了待接入 E2B API 的占位逻辑。

【几个初学者需要知道的概念】
  - E2B 是专门做云端代码执行环境的服务。
  - `Firecracker microVM` 可以理解为一种更轻量的隔离虚拟机。
  - 这里的 provider 重点是接口对齐，真实 API 调用还没有完全补齐。

【谁调用它？】
  - `agent/sandbox/client.py`
  - 未来启用 E2B 作为执行后端的运行环境
================================================================================
"""

import uuid
from typing import Dict, Any, List

from .base import SandboxProvider, SandboxInstance, ExecutionResult


class E2BProvider(SandboxProvider):
    """
    E2B provider 的具体实现。

    它计划通过 E2B Cloud 在 Firecracker microVM 中执行代码。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.api_key: str = ""
        self.region: str = "us"
        self.timeout: int = 30
        self._initialized: bool = False

    def initialize(self, config: Dict[str, Any]) -> bool:
        """
        使用 E2B 凭证初始化 provider。

        Args:
            config: 配置字典，常见字段包括：
                - `api_key`: E2B API Key
                - `region`: 地域（如 `us`、`eu`）
                - `timeout`: 请求超时时间，单位秒

        Returns:
            初始化成功返回 True，否则返回 False
        """
        self.api_key = config.get("api_key", "")
        self.region = config.get("region", "us")
        self.timeout = config.get("timeout", 30)

        # 先校验最基本的必填项。
        if not self.api_key:
            return False

        # TODO: 这里还没有真正接入 E2B SDK / API 客户端。
        # 当前先标记为已初始化，但真实执行仍会在后续步骤失败。
        self._initialized = True
        return True

    def create_instance(self, template: str = "python") -> SandboxInstance:
        """
        在 E2B 中创建一个新的 Sandbox 实例。

        Args:
            template: 语言模板（如 `python`、`nodejs`、`go`、`bash`）

        Returns:
            代表该实例的 `SandboxInstance`

        Raises:
            RuntimeError: 创建失败时抛出
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # 统一语言标识，避免上层传入 `python3` / `javascript` 之类别名。
        language = self._normalize_language(template)

        # TODO: 未来这里应替换为真实的 E2B 创建实例 API 调用。
        instance_id = str(uuid.uuid4())

        return SandboxInstance(
            instance_id=instance_id,
            provider="e2b",
            status="running",
            metadata={
                "language": language,
                "region": self.region,
            },
        )

    def execute_code(self, instance_id: str, code: str, language: str, timeout: int = 10) -> ExecutionResult:
        """
        在 E2B 实例中执行代码。

        Args:
            instance_id: Sandbox 实例 ID
            code: 要执行的源码
            language: 编程语言
            timeout: 最大执行秒数

        Returns:
            `ExecutionResult`

        Raises:
            RuntimeError: 执行失败时抛出
            TimeoutError: 执行超时时抛出
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # TODO: 未来这里应替换为真实的 E2B 执行 API 调用。

        raise RuntimeError(
            "E2B provider is not yet fully implemented. Please use the self-managed provider or implement the E2B API integration. See https://github.com/e2b-dev/e2b for API documentation."
        )

    def destroy_instance(self, instance_id: str) -> bool:
        """
        销毁一个 E2B 实例。

        Args:
            instance_id: 要销毁的实例 ID

        Returns:
            成功返回 True，否则返回 False
        """
        if not self._initialized:
            raise RuntimeError("Provider not initialized. Call initialize() first.")

        # TODO: 未来这里应替换为真实的 E2B 销毁 API 调用。
        return True

    def health_check(self) -> bool:
        """
        检查 E2B 服务是否可访问。

        Returns:
            provider 健康时返回 True，否则返回 False
        """
        if not self._initialized:
            return False

        # TODO: 未来这里应替换为真实的 E2B 健康检查 API 调用。
        # 当前只要初始化时拿到了 API key，就先视为“基础配置存在”。
        return bool(self.api_key)

    def get_supported_languages(self) -> List[str]:
        """
        返回支持的语言列表。

        Returns:
            语言标识列表
        """
        return ["python", "nodejs", "javascript", "go", "bash"]

    @staticmethod
    def get_config_schema() -> Dict[str, Dict]:
        """
        返回 E2B provider 的配置 schema。

        Returns:
            字段 schema 字典
        """
        return {
            "api_key": {
                "type": "string",
                "required": True,
                "label": "API Key",
                "placeholder": "e2b_sk_...",
                "description": "E2B API key for authentication",
                "secret": True,
            },
            "region": {
                "type": "string",
                "required": False,
                "label": "Region",
                "default": "us",
                "description": "E2B service region (us or eu)",
            },
            "timeout": {
                "type": "integer",
                "required": False,
                "label": "Request Timeout (seconds)",
                "default": 30,
                "min": 5,
                "max": 300,
                "description": "API request timeout for code execution",
            },
        }

    def _normalize_language(self, language: str) -> str:
        """
        把语言标识归一化成 E2B 使用的模板格式。

        Args:
            language: 语言标识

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
