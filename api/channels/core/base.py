"""
================================================================================
聊天渠道基础数据结构与抽象基类（统一各平台接入面）
================================================================================

【这个文件是干什么的？】
  定义渠道系统最核心的几个概念：入站消息 `IncomingMessage`、出站消息
  `OutgoingMessage`、消息处理器类型 `MessageHandler`，以及所有渠道都要继承的
  抽象基类 `Channel`。

【在项目中的角色】
  - 它是各个平台适配器共享的“协议层”。
  - 只要某个平台实现了这里要求的 `start()`、`stop()`、`send()`，上层就能把它当成
    一个标准渠道来管理，并把外部消息桥接到 RAGFlow 助手。

【几个初学者需要知道的概念】
  - 入站消息：外部平台发进来的用户消息，已经被整理成统一字段。
  - 出站消息：RAGFlow 助手生成后，要发回外部平台的回复消息。
  - 分发（dispatch）：渠道收到原始事件后，转成统一消息对象，再交给上层处理函数。

【谁调用它？】
  - `api.channels.bootstrap` 会给每个 `Channel` 实例挂上统一的消息处理器。
  - 各平台 `channel.py` 都会继承 `Channel`，并在内部调用 `_dispatch()` 把消息送入 RAGFlow。
================================================================================
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, ClassVar, Optional

LOGGER = logging.getLogger(__name__)


@dataclass
class IncomingMessage:
    channel: str
    account_id: str
    chat_id: str
    chat_type: str
    message_id: str
    sender_id: str
    text: str
    raw: Any = None


@dataclass
class OutgoingMessage:
    chat_id: str
    text: str
    reply_to_message_id: Optional[str] = None


MessageHandler = Callable[[IncomingMessage], Awaitable[None]]


class Channel(ABC):
    """一个外部消息平台上的单个已配置机器人实例。"""

    channel_id: ClassVar[str]
    account_id: str

    def __init__(self) -> None:

        """初始化实例。"""
        self._handler: Optional[MessageHandler] = None

    def set_message_handler(self, handler: MessageHandler) -> None:

        """设置消息handler。"""
        self._handler = handler

    async def _dispatch(self, message: IncomingMessage) -> None:
        """处理dispatch。"""
        if self._handler is None:
            return
        try:
            await self._handler(message)
        except Exception:  # 框架边界：单条坏消息不应把整个渠道实例拖垮。
            LOGGER.error("[%s:%s] handler error", self.channel_id, self.account_id, exc_info=True)

    @abstractmethod
    async def start(self) -> None:
        """处理start。"""
        ...

    @abstractmethod
    async def stop(self) -> None:
        """处理stop。"""
        ...

    @abstractmethod
    async def send(self, message: OutgoingMessage) -> None:
        """发送相关数据。"""
        ...
