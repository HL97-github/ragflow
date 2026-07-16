"""
================================================================================
飞书渠道适配器（把飞书/Lark 消息桥接到 RAGFlow 助手）
================================================================================

【这个文件是干什么的？】
  实现飞书与 Lark 机器人的接入逻辑：初始化 REST 客户端与 WebSocket 客户端，接收飞书
  事件消息，把它们归一为统一 `IncomingMessage`，并将 RAGFlow 生成的回答通过飞书消息
  API 回发给用户或群聊。

【在项目中的角色】
  - 它是统一 `Channel` 抽象在飞书平台上的实现。
  - 上层 `bootstrap.py` 只负责把飞书消息接入整体会话链路，底层线程、事件循环与 SDK 细节都封装在这里。

【几个初学者需要知道的概念】
  - 飞书与 Lark：同一套 SDK，可通过不同 domain 连接国内版或国际版。
  - 线程隔离：飞书 SDK 会捕获当前事件循环，所以这里专门用独立线程与独立 loop 运行它。
  - 桥接：飞书原始事件先被标准化，再送入 RAGFlow 对话系统生成回复。

【谁调用它？】
  - `api.channels.feishu.__init__` 导入本模块后，会把 `_build` 注册进渠道注册表。
  - `api.channels.bootstrap` 会创建 `FeishuChannel`，并在收到消息后把它路由到对应助手。
================================================================================
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from typing import Optional

import lark_oapi as lark
import lark_oapi.ws.client as lark_ws_client
from websockets.exceptions import ConnectionClosedOK
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    P2ImMessageReceiveV1,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

from ..core.base import Channel, IncomingMessage, OutgoingMessage
from ..core.registry import register_channel

LOGGER = logging.getLogger(__name__)


@dataclass
class FeishuAccount:
    account_id: str
    app_id: str
    app_secret: str
    domain: str = "feishu"  # "feishu" or "lark"


def _lark_domain(domain: str) -> str:

    """处理larkdomain。"""
    return lark.FEISHU_DOMAIN if domain != "lark" else lark.LARK_DOMAIN


class FeishuChannel(Channel):
    channel_id = "feishu"

    def __init__(self, account: FeishuAccount) -> None:
        """初始化实例。"""
        super().__init__()
        self.account = account
        self.account_id = account.account_id
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_client = None
        self._ws_thread: Optional[threading.Thread] = None
        self._rest = lark.Client.builder().app_id(account.app_id).app_secret(account.app_secret).domain(_lark_domain(account.domain)).log_level(lark.LogLevel.DEBUG).build()

    async def start(self) -> None:
        # 渠道主事件循环是跨线程分发入站消息的目标 loop。
        """处理start。"""
        self._loop = asyncio.get_running_loop()
        LOGGER.info("[feishu:%s] starting WebSocket client", self.account_id)
        self._ws_thread = threading.Thread(
            target=self._run_ws,
            name=f"feishu-ws-{self.account_id}",
            daemon=True,
        )
        self._ws_thread.start()

    def _run_ws(self) -> None:
        # lark 相关对象必须在“这个线程自己的事件循环”里创建并运行。
        # 因为 lark 会在构建 handler / client 以及 start() 时捕获当前 loop；
        # 若错误地在渠道守护 loop 上创建，就会让它把 WebSocket 调度到错误的 loop，
        # 进而和 run_channels() 冲突（例如出现 "Leaving task ... does not match"
        # 或 "cannot enter context: already entered"）。专用隔离 loop 可以避免此类问题。
        """运行ws。"""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.set_exception_handler(self._handle_loop_exception)
        # `lark_oapi.ws.client` 在模块级保存了一个 `loop` 变量，后续 WebSocket 任务
        # 调度都会走它。这里重新绑定为当前线程的 loop，确保飞书渠道使用线程本地 loop，
        # 而不是 API 服务主线程的事件循环。
        lark_ws_client.loop = loop
        try:
            handler = lark.EventDispatcherHandler.builder("", "").register_p2_im_message_receive_v1(self._on_message_receive).build()
            self._ws_client = lark.ws.Client(
                self.account.app_id,
                self.account.app_secret,
                domain=_lark_domain(self.account.domain),
                event_handler=handler,
                auto_reconnect=False,
                log_level=lark.LogLevel.DEBUG,
            )
            # 这里会阻塞当前线程，运行 lark 自己的连接/重连循环。
            self._ws_client.start()
        except Exception:
            LOGGER.error("[feishu:%s] WebSocket client crashed", self.account_id, exc_info=True)
        finally:
            try:
                loop.close()
            except Exception:
                pass

    def _handle_loop_exception(self, loop, context) -> None:
        """处理handleloopexception。"""
        exc = context.get("exception")
        if isinstance(exc, ConnectionClosedOK):
            return
        loop.default_exception_handler(context)

    async def stop(self) -> None:
        # lark 的 WebSocket 客户端没有干净的公共 stop 接口，只能尽力断开。
        """处理stop。"""
        client = self._ws_client
        if client is not None:
            for attr in ("stop", "_disconnect", "disconnect"):
                fn = getattr(client, attr, None)
                if callable(fn):
                    try:
                        result = fn()
                        if asyncio.iscoroutine(result):
                            ws_loop = lark_ws_client.loop
                            if ws_loop and not ws_loop.is_closed():
                                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(result, ws_loop))
                            else:
                                await result
                    except Exception:
                        LOGGER.error("[feishu:%s] ws stop error", self.account_id, exc_info=True)
                    break
        self._ws_client = None
        if self._ws_thread and self._ws_thread.is_alive():
            await asyncio.to_thread(self._ws_thread.join, 5)
        self._ws_thread = None

    async def send(self, message: OutgoingMessage) -> None:
        """发送相关数据。"""
        content = json.dumps({"text": message.text}, ensure_ascii=False)
        if message.reply_to_message_id:
            req = ReplyMessageRequest.builder().message_id(message.reply_to_message_id).request_body(ReplyMessageRequestBody.builder().content(content).msg_type("text").build()).build()
            resp = await asyncio.to_thread(self._rest.im.v1.message.reply, req)
        else:
            req = (
                CreateMessageRequest.builder().receive_id_type("chat_id").request_body(CreateMessageRequestBody.builder().receive_id(message.chat_id).content(content).msg_type("text").build()).build()
            )
            resp = await asyncio.to_thread(self._rest.im.v1.message.create, req)
        if not resp.success():
            LOGGER.error(
                "[feishu:%s] send failed: code=%s msg=%s",
                self.account_id,
                resp.code,
                resp.msg,
            )

    def _on_message_receive(self, data: P2ImMessageReceiveV1) -> None:
        # 这里运行在 lark-oapi 的 WebSocket 线程里，需要再跳回 asyncio loop 继续后续处理。
        """处理on消息receive。"""
        try:
            incoming = self._normalize(data)
            if self._loop and not self._loop.is_closed():
                future = asyncio.run_coroutine_threadsafe(self._dispatch(incoming), self._loop)
                future.add_done_callback(self._log_dispatch_result)
        except Exception:
            LOGGER.error("[feishu:%s] inbound message handling error", self.account_id, exc_info=True)

    def _log_dispatch_result(self, future) -> None:
        """处理logdispatchresult。"""
        try:
            future.result()
        except Exception:
            LOGGER.error("[feishu:%s] dispatch error", self.account_id, exc_info=True)

    def _normalize(self, data: P2ImMessageReceiveV1) -> IncomingMessage:
        """规范化相关数据。"""
        event = data.event
        msg = event.message
        sender = event.sender
        text = ""
        if msg.content:
            try:
                payload = json.loads(msg.content)
                text = payload.get("text", "") if isinstance(payload, dict) else ""
            except (json.JSONDecodeError, TypeError):
                text = msg.content
        sender_id = ""
        if sender and getattr(sender, "sender_id", None):
            sender_id = getattr(sender.sender_id, "open_id", "") or ""
        return IncomingMessage(
            channel=self.channel_id,
            account_id=self.account_id,
            chat_id=msg.chat_id or "",
            chat_type=msg.chat_type or "",
            message_id=msg.message_id or "",
            sender_id=sender_id,
            text=text,
            raw=data,
        )


def _build(account_id: str, cfg: dict) -> Channel:
    """构建相关数据。"""
    app_id = cfg.get("app_id")
    app_secret = cfg.get("app_secret")
    if not app_id or not app_secret:
        raise ValueError(f"feishu account '{account_id}' is missing app_id or app_secret")
    return FeishuChannel(
        FeishuAccount(
            account_id=account_id,
            app_id=str(app_id),
            app_secret=str(app_secret),
            domain=str(cfg.get("domain", "feishu")),
        )
    )


register_channel("feishu", _build)
