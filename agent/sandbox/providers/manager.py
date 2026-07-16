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
# distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

"""
================================================================================
Sandbox provider 管理器（保存当前启用的执行后端）
================================================================================

【这个文件是干什么的？】
  提供一个很薄的管理器对象，用来保存“当前生效的 Sandbox provider 是谁”以及
  它的名字，方便上层统一查询和切换。

【在项目中的角色】
  - 因为当前 Sandbox 配置是系统级全局配置，所以运行时只会有一个 active provider。
  - 这个文件不负责读取数据库配置，也不负责真正执行代码，只负责托管当前 provider 引用。

【几个初学者需要知道的概念】
  - manager 这里更像一个“持有状态的小容器”，不是复杂的调度中心。
  - `Optional[...]` 表示这个值可能存在，也可能还没设置。
  - `is_configured()` 的含义是“当前有没有装入 provider”，不是“远端服务一定健康”。

【谁调用它？】
  - `agent/sandbox/client.py`
  - provider 相关单元测试
================================================================================
"""

from typing import Optional
from .base import SandboxProvider


class ProviderManager:
    """
    管理当前激活的 Sandbox provider。

    由于配置是全局唯一的，这里只维护一个当前 provider 的引用和名称。
    """

    def __init__(self):
        """初始化一个尚未装入 provider 的空管理器。"""
        self.current_provider: Optional[SandboxProvider] = None
        self.current_provider_name: Optional[str] = None

    def set_provider(self, name: str, provider: SandboxProvider):
        """
        设置当前激活的 provider。

        Args:
            name: provider 标识（如 `"self_managed"`、`"e2b"`）
            provider: provider 实例
        """
        self.current_provider = provider
        self.current_provider_name = name

    def get_provider(self) -> Optional[SandboxProvider]:
        """
        获取当前激活的 provider。

        Returns:
            当前生效的 `SandboxProvider`；如果尚未设置，则返回 None
        """
        return self.current_provider

    def get_provider_name(self) -> Optional[str]:
        """
        获取当前激活 provider 的名字。

        Returns:
            provider 名称（如 `"self_managed"`）；未设置则返回 None
        """
        return self.current_provider_name

    def is_configured(self) -> bool:
        """
        判断是否已经配置了 provider。

        Returns:
            已设置 provider 返回 True，否则返回 False
        """
        return self.current_provider is not None
