#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
聊天渠道运行时入口（在 API 进程里托管全部外部机器人）
================================================================================

【这个文件是干什么的？】
  这是聊天渠道系统的运行时入口。它会持续对比数据库 `chat_channel` 表中的期望配置
  与当前已运行的渠道实例：新建的机器人会被启动，删除的会被停止，凭证或渠道类型改动的
  会被重启，而且整个过程不需要重启 RAGFlow 服务。

【在项目中的角色】
  - 它相当于“渠道总调度器”，负责导入各平台、注册 builder、启动/停止实例、做热更新。
  - 也是“外部聊天消息桥接到 RAGFlow 助手”的关键入口：外部消息进来后，会在这里被路由到
    对应对话，再调用 RAG 生成回复并回发到原平台。

【几个初学者需要知道的概念】
  - 聊天渠道：钉钉、飞书、企微、Discord、Telegram 等外部消息平台的接入实例。
  - 对账/收敛（reconcile）：把“数据库里应该运行什么”同步成“进程里实际运行什么”。
  - 桥接：把平台原始事件转成统一消息对象，再接入 RAGFlow 的会话与问答链路。

【谁调用它？】
  - API 服务启动流程会启动这里的渠道运行线程。
  - 各平台 `channel.py` 由这里统一导入并注册；数据库里的聊天渠道配置也由这里周期性读取。
================================================================================
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import logging
import threading

LOGGER = logging.getLogger(__name__)

# `api/channels` 下内置的平台包；导入后会把自己的 builder 注册进注册表。
_BUNDLED_CHANNELS = (
    "feishu",
    "discord",
    "telegram",
    "line",
    "wecom",
    "qqbot",
    "dingtalk",
    "whatsapp",
)

# 运行中的渠道实例与数据库配置做一次对账的时间间隔（秒）。
_RECONCILE_INTERVAL_SECS = 10


def _register_channels() -> None:
    """导入各个平台包，让它们完成自注册。

    每个平台独立导入：即使某个平台缺少可选依赖，也只会禁用该平台，
    不会把整个聊天渠道服务一起拖垮。
    """
    for name in _BUNDLED_CHANNELS:
        try:
            importlib.import_module(f"api.channels.{name}")
        except Exception as ex:
            LOGGER.warning("chat channel '%s' unavailable: %s", name, ex)


def _fingerprint(channel: str, credential: dict) -> str:
    """对“会影响渠道重启”的关键配置做稳定哈希。"""
    payload = json.dumps(
        {"channel": channel, "credential": credential},
        sort_keys=True,
        default=str,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _desired_channels() -> dict:
    """返回启用中的目标渠道映射：`{chat_channel.id: (渠道类型, 凭证, 指纹)}`。"""
    from api.db.services.chat_channel_service import ChatChannelService

    desired: dict = {}
    for row in ChatChannelService.list_active():
        credential = (row.config or {}).get("credential", {}) or {}
        desired[row.id] = (row.channel, credential, _fingerprint(row.channel, credential))
    return desired


def _build_one(account_id: str, channel: str, credential: dict):
    """构建单个渠道实例；若该类型未注册 builder，则返回 `None`。"""
    from api.channels.core.registry import build_channels

    # 这里的 account_id 直接使用 `chat_channel.id`，便于和数据库记录一一对应。
    instances = build_channels({"channels": {channel: {"accounts": {account_id: credential}}}})
    return instances[0] if instances else None


def _make_chat_handler(ch):
    """构建绑定到单个渠道实例的入站消息处理器。

    这条链路和 `session_completion` 的非流式路径基本一致：先把用户消息追加到
    该机器人绑定对话下、按终端用户维度维护的会话中，再调用 RAG 生成回答，最后把
    回复发回原平台。对话连接关系会在每条消息到来时重新读取，因此即使后台改了绑定，
    也能即时生效而无需重启渠道。若机器人尚未连接任何对话，则直接忽略来消息。
    """
    from api.channels.core.base import IncomingMessage, OutgoingMessage

    from api.db.services.chat_channel_service import ChatChannelService
    from api.db.services.conversation_service import ConversationService, structure_answer
    from api.db.services.dialog_service import DialogService, async_chat
    from common.misc_utils import get_uuid

    async def handle(msg: IncomingMessage) -> None:
        """处理handle。"""
        if not (msg.text or "").strip():
            return

        # account_id 就是 chat_channel.id；这里重新读取一次，确保“重新绑定对话”能立即生效。
        e, cc = ChatChannelService.get_by_id(ch.account_id)
        if not e or not cc.chat_id:
            LOGGER.info(
                "[%s:%s] no dialog connected; ignoring message",
                ch.channel_id,
                ch.account_id,
            )
            return

        e, dia = DialogService.get_by_id(cc.chat_id)
        if not e:
            LOGGER.warning("[%s:%s] connected dialog not found: %s", ch.channel_id, ch.account_id, cc.chat_id)
            return

        conv = ConversationService.get_or_create_for_channel(cc.chat_id, ch.account_id, msg.chat_id)
        if conv is None:
            LOGGER.warning("[%s:%s] failed to get conversation for chat %s", ch.channel_id, ch.account_id, msg.chat_id)
            return

        message_id = get_uuid()
        if not conv.message:
            conv.message = []
        conv.message.append({"role": "user", "content": msg.text, "id": message_id})
        if not conv.reference:
            conv.reference = []
        conv.reference = [r for r in conv.reference if r]
        conv.reference.append({"chunks": [], "doc_aggs": []})

        history = []
        for m in conv.message:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant" and not history:
                continue
            history.append(m)

        answer_text = ""
        try:
            chat_kwargs = {"quote": False}
            if "{knowledge}" in (dia.prompt_config or {}).get("system", ""):
                chat_kwargs["knowledge"] = ""
            async for ans in async_chat(dia, history, False, **chat_kwargs):
                structure_answer(conv, ans, message_id, conv.id)
                answer_text = (ans or {}).get("answer", "") or ""
                ConversationService.update_by_id(conv.id, conv.to_dict())
                break
        except Exception as ex:
            LOGGER.exception("[%s:%s] completion failed: %s", ch.channel_id, ch.account_id, ex)
            answer_text = f"**ERROR**: {ex}"

        if answer_text:
            await ch.send(
                OutgoingMessage(
                    chat_id=msg.chat_id,
                    text=answer_text,
                    reply_to_message_id=msg.message_id or None,
                )
            )

    return handle


async def _stop_channel(running: dict, account_id: str) -> None:
    """处理stop渠道。"""
    entry = running.pop(account_id, None)
    if not entry:
        return
    ch = entry["ch"]
    try:
        await ch.stop()
        LOGGER.info("stopped chat channel %s:%s", ch.channel_id, account_id)
    except Exception as ex:
        LOGGER.error("failed to stop chat channel %s: %s", account_id, ex)


async def _start_channel(running: dict, account_id: str, channel: str, credential: dict, fp: str) -> bool:
    """构建、挂接处理器并启动一个渠道实例；成功时返回 `True`。

    任意失败（例如凭证错误）都被限制在这里处理，这样单个坏配置不会中断
    本轮对账，也不会影响其他渠道继续启动。
    """
    try:
        ch = _build_one(account_id, channel, credential)
    except Exception as ex:
        LOGGER.error(
            "failed to build chat channel %s (%s); check its credentials: %s",
            account_id,
            channel,
            ex,
        )
        return False
    if ch is None:
        return False

    ch.set_message_handler(_make_chat_handler(ch))
    try:
        await ch.start()
    except Exception as ex:
        LOGGER.error("failed to start chat channel %s (%s): %s", account_id, channel, ex)
        return False

    running[account_id] = {"ch": ch, "fp": fp}
    LOGGER.info("started chat channel %s:%s", ch.channel_id, account_id)
    return True


async def _reconcile(running: dict, failed: dict) -> None:
    """比较“数据库目标状态”和“当前运行状态”，并执行启动/停止/重启。

    `failed` 会记住那些当前配置下启动失败的渠道，避免每个轮询周期都重复重试、
    重复打日志；只有当配置（通常是凭证）发生变化后，才会再次尝试启动。
    """
    desired = await asyncio.to_thread(_desired_channels)

    # 停掉已删除的渠道，或那些“渠道类型 / 凭证”发生变化、需要重启的实例。
    for account_id in list(running.keys()):
        changed = account_id in desired and desired[account_id][2] != running[account_id]["fp"]
        if account_id not in desired or changed:
            await _stop_channel(running, account_id)

    # 清理已失效的失败记录：被删掉的，或配置已变更的，都允许重新尝试启动。
    for account_id in list(failed.keys()):
        if account_id not in desired or desired[account_id][2] != failed[account_id]:
            failed.pop(account_id, None)

    active_whatsapp = any(channel == "whatsapp" for channel, _, _ in desired.values())
    if not active_whatsapp:
        active_whatsapp = any(entry["ch"].channel_id == "whatsapp" for entry in running.values())
    from api.channels.whatsapp.gateway import sync_whatsapp_gateway

    try:
        await sync_whatsapp_gateway(active_whatsapp)
    except Exception:
        LOGGER.exception("failed to sync WhatsApp gateway enabled=%s", active_whatsapp)

    # 启动新增渠道；若该配置已知会失败，则先跳过，避免无意义重复重试。
    for account_id, (channel, credential, fp) in desired.items():
        if account_id in running or failed.get(account_id) == fp:
            continue
        if not await _start_channel(running, account_id, channel, credential, fp):
            failed[account_id] = fp


async def run_channels(stop_event: threading.Event) -> None:
    """持续运行渠道对账循环，直到 `stop_event` 被置位。"""
    _register_channels()

    running: dict = {}
    failed: dict = {}
    try:
        while not stop_event.is_set():
            try:
                await _reconcile(running, failed)
            except Exception as ex:
                LOGGER.error("chat channel reconcile failed: %s", ex)

            for _ in range(_RECONCILE_INTERVAL_SECS):
                if stop_event.is_set():
                    break
                await asyncio.sleep(1)
    finally:
        LOGGER.info("Stopping chat channels...")
        for account_id in list(running.keys()):
            await _stop_channel(running, account_id)


def start_channel_server(stop_event: threading.Event) -> None:
    """线程入口：启动渠道事件循环，并把异常隔离在该线程内。"""
    try:
        asyncio.run(run_channels(stop_event))
    except Exception as ex:
        LOGGER.exception("Chat channel server crashed: %s", ex)
