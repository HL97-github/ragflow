"""
================================================================================
Telegram 渠道适配器（把 Telegram 消息桥接到 RAGFlow 助手）
================================================================================

【这个文件是干什么的？】
  实现 Telegram 机器人的接入逻辑：通过 long polling 接收更新事件，把私聊、群组、
  频道等消息归一成统一 `IncomingMessage`，再将 RAGFlow 生成的回复发送回对应聊天。

【在项目中的角色】
  - 它是统一 `Channel` 抽象在 Telegram 平台上的实现。
  - 上层只负责渠道生命周期和对话路由；Telegram SDK 的初始化、拉取更新、发送回复都在这里完成。

【几个初学者需要知道的概念】
  - long polling：客户端持续向 Telegram 拉取更新，而不是暴露一个对外 webhook 地址。
  - chat_type：Telegram 有 private、group、supergroup、channel 等聊天类型，这里会统一映射。
  - 桥接：平台消息会先归一为统一结构，再进入 RAGFlow 的会话与问答流程。

【谁调用它？】
  - `api.channels.telegram.__init__` 导入本模块后，会把 `_build` 注册进渠道注册表。
  - `api.channels.bootstrap` 会创建 `TelegramChannel`，并给它挂上统一消息处理器。
================================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from telegram import ReplyParameters, Update
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from ..core.base import Channel, IncomingMessage, OutgoingMessage
from ..core.registry import register_channel

LOGGER = logging.getLogger(__name__)


@dataclass
class TelegramAccount:
    account_id: str
    token: str


def _chat_type(chat) -> str:
    """处理对话type。"""
    t = getattr(chat, "type", "")
    if t == "private":
        return "p2p"
    if t in ("group", "supergroup"):
        return "group"
    if t == "channel":
        return "channel"
    return str(t) or "unknown"


class TelegramChannel(Channel):
    channel_id = "telegram"

    def __init__(self, account: TelegramAccount) -> None:
        """初始化实例。"""
        super().__init__()
        self.account = account
        self.account_id = account.account_id
        self._app: Optional[Application] = None

    async def start(self) -> None:
        """处理start。"""
        self._app = Application.builder().token(self.account.token).build()
        self._app.add_handler(MessageHandler(filters.ALL, self._on_update))
        LOGGER.info("[telegram:%s] starting long-poll", self.account_id)
        await self._app.initialize()
        await self._app.start()
        await self._app.updater.start_polling(drop_pending_updates=True)

    async def stop(self) -> None:
        """处理stop。"""
        if self._app is None:
            return
        try:
            if self._app.updater and self._app.updater.running:
                await self._app.updater.stop()
            await self._app.stop()
            await self._app.shutdown()
        except Exception:
            LOGGER.error("[telegram:%s] stop error", self.account_id, exc_info=True)
        finally:
            self._app = None

    async def send(self, message: OutgoingMessage) -> None:
        """发送相关数据。"""
        if self._app is None:
            return
        try:
            chat_id = int(message.chat_id)
        except (TypeError, ValueError):
            LOGGER.error("[telegram:%s] invalid chat_id: %r", self.account_id, message.chat_id)
            return

        reply_parameters = None
        if message.reply_to_message_id:
            try:
                reply_parameters = ReplyParameters(
                    message_id=int(message.reply_to_message_id),
                    allow_sending_without_reply=True,
                )
            except (TypeError, ValueError):
                reply_parameters = None
        try:
            await self._app.bot.send_message(
                chat_id=chat_id,
                text=message.text,
                reply_parameters=reply_parameters,
            )
        except Exception:
            LOGGER.error("[telegram:%s] send failed", self.account_id, exc_info=True)

    async def _on_update(self, update: Update, _ctx: ContextTypes.DEFAULT_TYPE) -> None:
        """处理onupdate。"""
        try:
            msg = update.effective_message
            if msg is None or msg.from_user is None or msg.from_user.is_bot:
                return
            text = msg.text or msg.caption or ""
            incoming = IncomingMessage(
                channel=self.channel_id,
                account_id=self.account_id,
                chat_id=str(msg.chat.id),
                chat_type=_chat_type(msg.chat),
                message_id=str(msg.message_id),
                sender_id=str(msg.from_user.id),
                text=text,
                raw=update,
            )
            await self._dispatch(incoming)
        except Exception:
            LOGGER.error("[telegram:%s] inbound message handling error", self.account_id, exc_info=True)


def _build(account_id: str, cfg: dict) -> Channel:
    """构建相关数据。"""
    token = cfg.get("token")
    if not token:
        raise ValueError(f"telegram account '{account_id}' is missing token")
    return TelegramChannel(TelegramAccount(account_id=account_id, token=str(token)))


register_channel("telegram", _build)
