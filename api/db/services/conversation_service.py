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
会话消息（api/db/services/conversation_service.py）
================================================================================

【这个文件是干什么的？】
  Chat 会话 Conversation 表：消息历史读写。

【在 RAGFlow 中的位置】
  api/db/services/ 业务数据访问层。

【主要被谁调用？】
  conversation / dialog 接口

【阅读建议】
  ConversationService
================================================================================
"""
import hashlib
import time
import logging
from uuid import uuid4
from peewee import IntegrityError
from common.constants import StatusEnum
from api.db.db_models import Conversation, DB
from api.db.services.api_service import API4ConversationService
from api.db.services.common_service import CommonService
from api.db.services.dialog_service import DialogService, async_chat
from common.misc_utils import get_uuid
import json

from rag.prompts.generator import chunks_format


logger = logging.getLogger(__name__)


class ConversationService(CommonService):
    model = Conversation

    @classmethod
    @DB.connection_context()
    def get_list(cls, dialog_id, page_number, items_per_page, orderby, desc, id, name, user_id=None):
        sessions = cls.model.select().where(cls.model.dialog_id == dialog_id)
        if id:
            sessions = sessions.where(cls.model.id == id)
        if name:
            sessions = sessions.where(cls.model.name == name)
        if user_id:
            sessions = sessions.where(cls.model.user_id == user_id)
        if desc:
            sessions = sessions.order_by(cls.model.getter_by(orderby).desc())
        else:
            sessions = sessions.order_by(cls.model.getter_by(orderby).asc())

        if items_per_page > 0:
            sessions = sessions.paginate(page_number, items_per_page)

        return list(sessions.dicts())

    @classmethod
    @DB.connection_context()
    def get_or_create_for_channel(cls, dialog_id, channel_id, chat_id, name=None):
        """Find or create the conversation backing one channel end-user chat.

        A chat_channel is bound to a dialog; each end-user chat on that channel
        keeps its own conversation history. The conversation is identified by a
        deterministic id derived from (dialog_id, channel_id, chat_id) so
        history persists across restarts without a back-reference column on the
        conversation, while still separating histories when the channel is
        re-bound to a different dialog.
        """
        # 使用 SHA-256 代替 MD5：CodeQL 会将 MD5 标记为弱
        # 敏感数据哈希原语。这里的哈希仅用于
        # 推导确定性的 conversation id（并非用于
        # 身份认证），但切换到 SHA-256 能让该调用点
        # 与我们的哈希策略保持一致。截断为 32 个
        # 十六进制字符后，仍能保持现有 ID 的长度与形态。
        #
        # 我们同时保留旧的基于 MD5 生成的 id，作为兜底查询路径
        # 这样旧哈希方案下创建的已有记录
        # 在部署后的首次读取时仍能被找到；否则
        # 缺少这个兜底分支会导致写入方创建重复的
        # conversation（把同一频道的历史拆成两份）。
        sha256_id = hashlib.sha256(f"{dialog_id}:{channel_id}:{chat_id}".encode("utf-8")).hexdigest()[:32]
        # codeql[py/weak-sensitive-data-hashing] 有意为之：这里的
        # MD5 仅用于向后兼容地查找旧记录，
        # 这些记录是在旧哈希方案下创建的。
        # 对应的 SHA-256 查询才是新的写入路径；这里的
        # MD5 只读，只用于查找并迁移
        # 首次访问时的旧记录。它不会被用于
        # 身份认证或任何其他安全敏感用途。
        legacy_id = hashlib.md5(f"{dialog_id}:{channel_id}:{chat_id}".encode("utf-8")).hexdigest()[:32]
        conv = cls.model.get_or_none(cls.model.id == sha256_id)
        if conv is not None:
            # SHA 版本的记录已经存在。之前一次调用可能
            # 在插入 SHA 记录和删除旧记录之间崩溃，
            # 导致 MD5 行残留在库中，这里顺手清理掉，避免
            # 按 dialog_id 列表查询时同一个频道会话出现两次。
            try:
                cls.model.delete_by_id(legacy_id)
            except cls.model.DoesNotExist:
                pass
            return conv
        # 命中旧记录：该行是按旧 MD5 id 写入的。现在将其迁移
        # 到新格式：在 SHA-256 id 下写入新记录（保留原有
        # message/reference 历史），然后删除旧行，避免
        # 依赖 dialog_id 的列表查询路径
        # 在发布窗口内把同一个频道会话显示两次。
        #
        # cls.save 和 delete 都运行在 @DB.connection_context() 下
        # 的类级连接上下文中；这里的迁移与
        # cls.save 不是一个事务整体，因为新的 id 写入需要先对
        # 并发调用方可见，随后才能删除旧记录，否则
        # 竞争中的读取方会短暂地看不到任何记录。并发
        # 重复插入会通过 IntegrityError 被捕获并收敛为
        # 重新读取 SHA-256 记录（见下文）。
        legacy = cls.model.get_or_none(cls.model.id == legacy_id)
        if legacy is not None:
            try:
                cls.save(
                    id=sha256_id,
                    dialog_id=legacy.dialog_id,
                    name=legacy.name,
                    message=list(legacy.message or []),
                    reference=list(legacy.reference or []),
                )
            except IntegrityError:
                # 另一个调用方赢得了竞争，已经写入了 SHA-256
                # 记录。这里重新读取并返回；如果重新读取
                # 仍然读不到，那就是真正的约束失败
                # (e.g. schema mismatch) — re-raise rather than mask
                # 不能把错误悄悄吞成 None。
                #
                # 竞争胜出的调用方也可能在自己的
                # SHA 插入与旧记录删除之间崩溃；这里顺手
                # 再做一次清理（如果旧记录已不存在，DoesNotExist
                # 就相当于 no-op）。
                conv = cls.model.get_or_none(cls.model.id == sha256_id)
                if conv is not None:
                    try:
                        cls.model.delete_by_id(legacy_id)
                    except cls.model.DoesNotExist:
                        pass
                    return conv
                raise
            else:
                # 迁移成功后，删除旧记录，使其不再
                # 出现在按 dialog_id 的列表查询里；如果它已被
                # 删除（例如被并发迁移者删掉），则直接跳过。
                try:
                    cls.model.delete_by_id(legacy_id)
                except cls.model.DoesNotExist:
                    pass
                return cls.model.get_or_none(cls.model.id == sha256_id)
        try:
            cls.save(
                id=sha256_id,
                dialog_id=dialog_id,
                name=name or f"channel:{channel_id}:{chat_id}",
                message=[],
                reference=[],
            )
        except IntegrityError:
            # 并发调用方已经插入了该记录；重新读取即可。
            # 规则同上：如果重读仍然缺失，说明这不是竞争，
            # 而是真正的约束失败，需要继续抛出。
            conv = cls.model.get_or_none(cls.model.id == sha256_id)
            if conv is not None:
                return conv
            raise
        return cls.model.get_or_none(cls.model.id == sha256_id)

    @classmethod
    @DB.connection_context()
    def get_all_conversation_by_dialog_ids(cls, dialog_ids):
        sessions = cls.model.select().where(cls.model.dialog_id.in_(dialog_ids))
        sessions.order_by(cls.model.create_time.asc())
        offset, limit = 0, 100
        res = []
        while True:
            s_batch = sessions.offset(offset).limit(limit)
            _temp = list(s_batch.dicts())
            if not _temp:
                break
            res.extend(_temp)
            offset += limit
        return res


def structure_answer(conv, ans, message_id, session_id):
    reference = ans["reference"]
    if not isinstance(reference, dict):
        reference = {}
        ans["reference"] = {}
    is_final = ans.get("final", True)

    chunk_list = chunks_format(reference)

    reference["chunks"] = chunk_list
    ans["id"] = message_id
    ans["session_id"] = session_id

    if not conv:
        return ans

    if not conv.message:
        conv.message = []
    content = ans["answer"]
    if ans.get("start_to_think"):
        content = "<think>"
    elif ans.get("end_to_think"):
        content = "</think>"

    if not conv.message or conv.message[-1].get("role", "") != "assistant":
        conv.message.append({"role": "assistant", "content": content, "created_at": time.time(), "id": message_id})
    else:
        if is_final:
            if ans.get("answer"):
                conv.message[-1] = {"role": "assistant", "content": ans["answer"], "created_at": time.time(), "id": message_id}
            else:
                conv.message[-1]["created_at"] = time.time()
                conv.message[-1]["id"] = message_id
        else:
            conv.message[-1]["content"] = (conv.message[-1].get("content") or "") + content
            conv.message[-1]["created_at"] = time.time()
            conv.message[-1]["id"] = message_id
    if conv.reference:
        should_update_reference = is_final or bool(reference.get("chunks")) or bool(reference.get("doc_aggs"))
        if should_update_reference:
            conv.reference[-1] = reference
    return ans


async def async_completion(tenant_id, chat_id, question, name="New session", session_id=None, stream=True, **kwargs):
    assert name, "`name` can not be empty."
    dia = DialogService.query(id=chat_id, tenant_id=tenant_id, status=StatusEnum.VALID.value)
    assert dia, "You do not own the chat."

    if not session_id:
        session_id = get_uuid()
        conv = {
            "id": session_id,
            "dialog_id": chat_id,
            "name": name,
            "message": [{"role": "assistant", "content": dia[0].prompt_config.get("prologue"), "created_at": time.time()}],
            "user_id": kwargs.get("user_id", ""),
        }
        ConversationService.save(**conv)
        if stream:
            yield (
                "data:"
                + json.dumps(
                    {"code": 0, "message": "", "data": {"answer": conv["message"][0]["content"], "reference": {}, "audio_binary": None, "id": None, "session_id": session_id}}, ensure_ascii=False
                )
                + "\n\n"
            )
            yield "data:" + json.dumps({"code": 0, "message": "", "data": True}, ensure_ascii=False) + "\n\n"
            return
        else:
            answer = {"answer": conv["message"][0]["content"], "reference": {}, "audio_binary": None, "id": None, "session_id": session_id}
            yield answer
            return

    conv = ConversationService.query(id=session_id, dialog_id=chat_id)
    if not conv:
        raise LookupError("Session does not exist")

    conv = conv[0]
    msg = []
    question = {"content": question, "role": "user", "id": str(uuid4())}

    # 透传运行时附件，让下游 chat 流程可以解析文件内容。
    if isinstance(kwargs.get("files"), list) and kwargs["files"]:
        question["files"] = kwargs["files"]

    conv.message.append(question)
    for m in conv.message:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant" and not msg:
            continue
        msg.append(m)
    message_id = msg[-1].get("id")
    e, dia = DialogService.get_by_id(conv.dialog_id)

    kb_ids = kwargs.get("kb_ids", [])
    dia.kb_ids = list(set(dia.kb_ids + kb_ids))
    if not conv.reference:
        conv.reference = []
    conv.message.append({"role": "assistant", "content": "", "id": message_id})
    conv.reference.append({"chunks": [], "doc_aggs": []})

    if stream:
        try:
            async for ans in async_chat(dia, msg, True, session_id=session_id, **kwargs):
                ans = structure_answer(conv, ans, message_id, session_id)
                yield "data:" + json.dumps({"code": 0, "data": ans}, ensure_ascii=False) + "\n\n"
            ConversationService.update_by_id(conv.id, conv.to_dict())
        except Exception as e:
            yield "data:" + json.dumps({"code": 500, "message": str(e), "data": {"answer": "**ERROR**: " + str(e), "reference": []}}, ensure_ascii=False) + "\n\n"
        yield "data:" + json.dumps({"code": 0, "data": True}, ensure_ascii=False) + "\n\n"

    else:
        answer = None
        async for ans in async_chat(dia, msg, False, session_id=session_id, **kwargs):
            answer = structure_answer(conv, ans, message_id, session_id)
            ConversationService.update_by_id(conv.id, conv.to_dict())
            break
        yield answer


async def async_iframe_completion(dialog_id, question, session_id=None, stream=True, tenant_id=None, **kwargs):
    if tenant_id:
        exists, dia = DialogService.get_by_id(dialog_id)
        if not exists or getattr(dia, "tenant_id", None) != tenant_id or str(getattr(dia, "status", "")) != StatusEnum.VALID.value:
            logger.warning(
                "Dialog lookup failed for tenant-scoped iframe completion: tenant_id=%s dialog_id=%s required_status=%s",
                tenant_id,
                dialog_id,
                StatusEnum.VALID.value,
            )
            raise AssertionError("Dialog not found")
    else:
        e, dia = DialogService.get_by_id(dialog_id)
        assert e, "Dialog not found"
    if not session_id:
        session_id = get_uuid()
        conv = {"id": session_id, "dialog_id": dialog_id, "user_id": kwargs.get("user_id", ""), "message": [{"role": "assistant", "content": dia.prompt_config["prologue"], "created_at": time.time()}]}
        API4ConversationService.save(**conv)
        yield (
            "data:"
            + json.dumps({"code": 0, "message": "", "data": {"answer": conv["message"][0]["content"], "reference": {}, "audio_binary": None, "id": None, "session_id": session_id}}, ensure_ascii=False)
            + "\n\n"
        )
        yield "data:" + json.dumps({"code": 0, "message": "", "data": True}, ensure_ascii=False) + "\n\n"
        return
    else:
        session_id = session_id
        e, conv = API4ConversationService.get_by_id(session_id)
        assert e, "Session not found!"
        assert conv.dialog_id == dialog_id, "Session does not belong to this dialog"

    if not conv.message:
        conv.message = []
    messages = conv.message
    question = {"role": "user", "content": question, "id": str(uuid4())}
    messages.append(question)

    msg = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant" and not msg:
            continue
        msg.append(m)
    if not msg[-1].get("id"):
        msg[-1]["id"] = get_uuid()
    message_id = msg[-1]["id"]

    if not conv.reference:
        conv.reference = []
    conv.reference.append({"chunks": [], "doc_aggs": []})

    if stream:
        try:
            async for ans in async_chat(dia, msg, True, session_id=session_id, **kwargs):
                ans = structure_answer(conv, ans, message_id, session_id)
                yield "data:" + json.dumps({"code": 0, "message": "", "data": ans}, ensure_ascii=False) + "\n\n"
            API4ConversationService.append_message(conv.id, conv.to_dict())
        except Exception as e:
            yield "data:" + json.dumps({"code": 500, "message": str(e), "data": {"answer": "**ERROR**: " + str(e), "reference": []}}, ensure_ascii=False) + "\n\n"
        yield "data:" + json.dumps({"code": 0, "message": "", "data": True}, ensure_ascii=False) + "\n\n"

    else:
        answer = None
        async for ans in async_chat(dia, msg, False, session_id=session_id, **kwargs):
            answer = structure_answer(conv, ans, message_id, session_id)
            API4ConversationService.append_message(conv.id, conv.to_dict())
            break
        yield answer
