"""
================================================================================
Discord 渠道适配器（把 Discord 消息桥接到 RAGFlow 助手）
================================================================================

【这个文件是干什么的？】
  实现 Discord 机器人的具体接入：连接 Discord 网关、接收频道/私聊消息、过滤机器人自己
  发出的内容，把消息归一为统一 `IncomingMessage`，再把 RAGFlow 生成的回答回发到
  对应频道或私聊中。

【在项目中的角色】
  - 它是统一 `Channel` 抽象在 Discord 平台上的实现。
  - 上层渠道运行时只负责生命周期管理和对话桥接，Discord SDK 的细节都封装在这里。

【几个初学者需要知道的概念】
  - 网关事件：Discord 机器人通过长连接接收消息事件，而不是自己开 HTTP webhook。
  - Intent：Discord 用来控制机器人能看到哪些事件；某些能力需要在开发者后台额外开启。
  - 归一化：Discord 的频道、线程、私聊会先被转换成统一 chat_type/chat_id，方便后续复用。

【谁调用它？】
  - `api.channels.discord.__init__` 导入本模块后，会把 `_build` 注册进渠道注册表。
  - `api.channels.bootstrap` 会创建 `DiscordChannel` 并把统一消息处理器挂到它上面。
================================================================================
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

import discord

from ..core.base import Channel, IncomingMessage, OutgoingMessage
from ..core.registry import register_channel

LOGGER = logging.getLogger(__name__)


@dataclass
class DiscordAccount:
    account_id: str
    token: str


def _chat_type(channel: discord.abc.Messageable) -> str:
    """处理对话type。"""
    if isinstance(channel, discord.DMChannel):
        return "p2p"
    if isinstance(channel, discord.Thread):
        return "thread"
    if isinstance(channel, (discord.TextChannel, discord.VoiceChannel, discord.StageChannel)):
        return "group"
    return type(channel).__name__


class DiscordChannel(Channel):
    channel_id = "discord"

    def __init__(self, account: DiscordAccount) -> None:
        """初始化实例。"""
        super().__init__()
        self.account = account
        self.account_id = account.account_id
        intents = discord.Intents.default()
        # `message_content` 属于受限 intent；除了代码里打开，还要在 Discord 开发者后台
        # 的 Bot 配置页中手动启用，否则机器人收不到文本内容。
        intents.message_content = True
        self._client = discord.Client(intents=intents)
        self._run_task: Optional[asyncio.Task] = None
        self._register_handlers()

    def _register_handlers(self) -> None:
        """注册handlers。"""
        @self._client.event
        async def on_ready() -> None:
            """处理onready。"""
            try:
                user = self._client.user
                LOGGER.info(
                    "[discord:%s] connected as %s (id=%s)",
                    self.account_id,
                    user,
                    user.id if user else "unknown",
                )
            except Exception:
                LOGGER.error("[discord:%s] on_ready error", self.account_id, exc_info=True)

        @self._client.event
        async def on_message(message: discord.Message) -> None:
            """处理on消息。"""
            try:
                if message.author.bot:
                    return
                me = self._client.user
                if me is not None and message.author.id == me.id:
                    return
                incoming = IncomingMessage(
                    channel=self.channel_id,
                    account_id=self.account_id,
                    chat_id=str(message.channel.id),
                    chat_type=_chat_type(message.channel),
                    message_id=str(message.id),
                    sender_id=str(message.author.id),
                    text=message.content or "",
                    raw=message,
                )
                await self._dispatch(incoming)
            except Exception:
                LOGGER.error("[discord:%s] inbound message handling error", self.account_id, exc_info=True)

    async def start(self) -> None:
        """处理start。"""
        LOGGER.info("[discord:%s] starting gateway client", self.account_id)
        self._run_task = asyncio.create_task(self._client.start(self.account.token))

    async def stop(self) -> None:
        """处理stop。"""
        if not self._client.is_closed():
            await self._client.close()
        if self._run_task and not self._run_task.done():
            try:
                await self._run_task
            except (asyncio.CancelledError, Exception):
                pass

    async def send(self, message: OutgoingMessage) -> None:
        """发送相关数据。"""
        try:
            channel_id = int(message.chat_id)
        except (TypeError, ValueError):
            LOGGER.error("[discord:%s] invalid chat_id: %r", self.account_id, message.chat_id)
            return

        target = self._client.get_channel(channel_id)
        if target is None:
            try:
                target = await self._client.fetch_channel(channel_id)
            except discord.HTTPException as err:
                LOGGER.error("[discord:%s] fetch_channel failed: %s", self.account_id, err)
                return

        reference = None
        if message.reply_to_message_id:
            try:
                reference = discord.MessageReference(
                    message_id=int(message.reply_to_message_id),
                    channel_id=channel_id,
                    fail_if_not_exists=False,
                )
            except (TypeError, ValueError):
                reference = None

        try:
            await target.send(message.text, reference=reference)
        except discord.HTTPException as err:
            LOGGER.error("[discord:%s] send failed: %s", self.account_id, err)


def _build(account_id: str, cfg: dict) -> Channel:
    """构建相关数据。"""
    token = cfg.get("token")
    if not token:
        raise ValueError(f"discord account '{account_id}' is missing token")
    return DiscordChannel(DiscordAccount(account_id=account_id, token=str(token)))


register_channel("discord", _build)
