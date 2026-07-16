"""
================================================================================
聊天渠道注册表（把渠道名称映射到实例构建函数）
================================================================================

【这个文件是干什么的？】
  提供一个简单注册表：各个平台在 import 时调用 `register_channel()` 注册自己，
  上层再通过 `build_channels()` 按配置批量构建渠道实例。

【在项目中的角色】
  - 它是 `bootstrap.py` 和各平台适配器之间的“装配点”。
  - 上层只需要知道渠道名字，例如 `feishu`、`telegram`，不需要硬编码每个平台的构造细节。

【几个初学者需要知道的概念】
  - 自注册（self-register）：模块被导入时顺手把自己的 builder 放进注册表。
  - builder：输入账号 ID 和配置，输出一个可运行的 `Channel` 实例。
  - 配置归一：`build_channels()` 会把共享配置与账号级配置合并后再交给 builder。

【谁调用它？】
  - 各平台包在导入时会调用 `register_channel()`。
  - `api.channels.bootstrap` 会调用 `build_channels()` 根据数据库配置创建渠道实例。
================================================================================
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List

from .base import Channel

LOGGER = logging.getLogger(__name__)


ChannelBuilder = Callable[[str, dict], Channel]

_BUILDERS: Dict[str, ChannelBuilder] = {}


def register_channel(name: str, builder: ChannelBuilder) -> None:

    """注册渠道。"""
    _BUILDERS[name] = builder


def registered_channel_ids() -> List[str]:

    """处理registered渠道ids。"""
    return sorted(_BUILDERS)


def build_channels(config: dict) -> List[Channel]:
    """遍历 `config.channels.<name>.accounts.<id>`，为每个账号构建一个渠道实例。"""
    instances: List[Channel] = []
    channels_cfg = config.get("channels") or {}
    for name, raw in channels_cfg.items():
        if not isinstance(raw, dict) or raw.get("enabled") is False:
            continue
        builder = _BUILDERS.get(name)
        if builder is None:
            LOGGER.warning("no builder registered for channel '%s'; skipping", name)
            continue
        accounts = raw.get("accounts") or {}
        if not accounts:
            # 兼容扁平单账号配置：即使没有 `accounts:` 包裹层，也按一个默认账号来处理。
            accounts = {"default": {k: v for k, v in raw.items() if k != "accounts"}}
        shared = {k: v for k, v in raw.items() if k not in ("accounts", "default_account")}
        for account_id, account_cfg in accounts.items():
            if not isinstance(account_cfg, dict):
                continue
            if account_cfg.get("enabled") is False:
                continue
            merged = {**shared, **account_cfg}
            instances.append(builder(str(account_id), merged))
    return instances
