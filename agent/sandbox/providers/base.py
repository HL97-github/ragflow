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
Sandbox provider 抽象基类（统一不同执行后端的接口）
================================================================================

【这个文件是干什么的？】
  定义所有 Sandbox provider 都必须遵守的公共接口，以及执行实例、执行结果、
  配置错误等基础数据结构。

【在项目中的角色】
  - 它是 provider 体系的“契约层”，上层客户端只依赖这里定义的统一能力。
  - 无论底层接本地进程、E2B、SSH 还是阿里云，都要实现这里的抽象方法。

【几个初学者需要知道的概念】
  - `ABC` / `@abstractmethod` 表示抽象基类和抽象方法，子类必须实现。
  - `dataclass` 适合承载结构化数据，省去样板构造代码。
  - `ExecutionResult` 是统一结果对象，避免每个 provider 返回各自风格的数据。

【谁调用它？】
  - `agent/sandbox/providers/*.py` 中的各个具体 provider
  - `agent/sandbox/client.py`
  - `agent/sandbox/tests/test_providers.py`
================================================================================
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, List


class SandboxProviderConfigError(Exception):
    """当用户明确选择了某个 provider，但配置不可用时抛出。"""


@dataclass
class SandboxInstance:
    """表示一次 Sandbox 执行实例。"""

    instance_id: str
    provider: str
    status: str  # 常见状态：running / stopped / error
    metadata: Dict[str, Any]

    def __post_init__(self):
        """处理 `__post_init__` 相关逻辑。"""
        if self.metadata is None:
            self.metadata = {}


@dataclass
class ExecutionResult:
    """表示一次 Sandbox 代码执行结果。"""

    stdout: str
    stderr: str
    exit_code: int
    execution_time: float  # 执行耗时，单位秒
    metadata: Dict[str, Any]

    def __post_init__(self):
        """处理 `__post_init__` 相关逻辑。"""
        if self.metadata is None:
            self.metadata = {}


class SandboxProvider(ABC):
    """
    所有 Sandbox provider 的统一抽象接口。

    每个具体实现（如自托管、阿里云、E2B、SSH、本地）都要实现这里的方法，
    才能被上层以一致方式调用。
    """

    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> bool:
        """
        使用配置初始化 provider。

        Args:
            config: provider 自己关心的配置字典

        Returns:
            初始化成功返回 True，否则返回 False
        """
        pass

    @abstractmethod
    def create_instance(self, template: str = "python") -> SandboxInstance:
        """
        创建一个新的 Sandbox 实例。

        Args:
            template: 实例使用的语言/模板
                     （例如 `"python"`、`"nodejs"`、`"bash"`）

        Returns:
            代表该实例的 `SandboxInstance`

        Raises:
            RuntimeError: 创建实例失败时抛出
        """
        pass

    @abstractmethod
    def execute_code(self, instance_id: str, code: str, language: str, timeout: int = 10, arguments: Optional[Dict[str, Any]] = None) -> ExecutionResult:
        """
        在指定 Sandbox 实例中执行代码。

        Args:
            instance_id: Sandbox 实例 ID
            code: 要执行的源码
            language: 编程语言（如 python、javascript）
            timeout: 最大执行秒数
            arguments: 传给 `main()` 的可选参数字典

        Returns:
            包含 stdout、stderr、exit_code、metadata 的 `ExecutionResult`

        Raises:
            RuntimeError: 执行失败时抛出
            TimeoutError: 执行超时抛出
        """
        pass

    @abstractmethod
    def destroy_instance(self, instance_id: str) -> bool:
        """
        销毁一个 Sandbox 实例。

        Args:
            instance_id: 要销毁的实例 ID

        Returns:
            销毁成功返回 True，否则返回 False

        Raises:
            RuntimeError: 销毁失败时抛出
        """
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """
        检查 provider 是否健康、是否可访问。

        Returns:
            provider 健康时返回 True，否则返回 False
        """
        pass

    @abstractmethod
    def get_supported_languages(self) -> List[str]:
        """
        返回当前 provider 支持的语言列表。

        Returns:
            语言标识列表（例如 `["python", "javascript", "go"]`）
        """
        pass

    @staticmethod
    def get_config_schema() -> Dict[str, Dict]:
        """
        返回当前 provider 的配置 schema。

        这个 schema 用来描述哪些字段必填、字段类型是什么、校验范围是什么，
        以及管理界面该如何展示它们。

        Returns:
            以字段名为键、字段 schema 为值的字典。

        示例：
            {
                "endpoint": {
                    "type": "string",
                    "required": True,
                    "label": "API Endpoint",
                    "placeholder": "http://localhost:9385"
                },
                "timeout": {
                    "type": "integer",
                    "default": 30,
                    "label": "Timeout (seconds)",
                    "min": 5,
                    "max": 300
                }
            }
        """
        return {}

    def validate_config(self, config: Dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        校验 provider 自己的配置。

        当基础 schema 校验不够时，子类可以覆写这里，补充 URL、密钥格式、
        端口范围等 provider 特有的检查逻辑。

        Args:
            config: 要校验的配置字典

        Returns:
            `(is_valid, error_message)` 二元组：
                - `is_valid`: 配置合法时为 True，否则为 False
                - `error_message`: 配置不合法时给出错误消息，合法则为 None

        示例：
            >>> def validate_config(self, config):
            >>>     endpoint = config.get("endpoint", "")
            >>>     if not endpoint.startswith(("http://", "https://")):
            >>>         return False, "Endpoint must start with http:// or https://"
            >>>     return True, None
        """
        # 默认实现：不额外做 provider 特有校验。
        return True, None
