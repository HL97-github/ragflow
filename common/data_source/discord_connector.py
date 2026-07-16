"""
================================================================================
Discord 连接器。
================================================================================

【这个文件是干什么的？】
  - 对接 Discord，抓取文本频道与线程中的消息，并转换成内部文档。

【在项目中的角色】
  - 它为 Discord 数据源提供全量抓取、时间窗口轮询以及 slim 文档输出。

【几个初学者需要知道的概念】
  - TextChannel：普通文本频道。
- Thread：频道中的讨论线程。
- AsyncIterable：Discord SDK 很多接口是异步的，这里又被桥接回同步接口。

【谁调用它？】
  - 索引任务、增量同步任务、轻量文档同步流程。
================================================================================
"""

import asyncio
import logging
import os
from contextlib import suppress
from datetime import datetime, timezone
from queue import Queue
from typing import Any, AsyncIterable, Iterable

from discord import Client, MessageType
from discord.channel import TextChannel, Thread
from discord.flags import Intents
from discord.message import Message as DiscordMessage

from common.data_source.config import INDEX_BATCH_SIZE, DocumentSource
from common.data_source.exceptions import ConnectorMissingCredentialError
from common.data_source.interfaces import LoadConnector, PollConnector, SecondsSinceUnixEpoch, SlimConnectorWithPermSync
from common.data_source.models import (
    Document,
    GenerateDocumentsOutput,
    GenerateSlimDocumentOutput,
    SlimDocument,
    TextSection,
)

_DISCORD_DOC_ID_PREFIX = "DISCORD_"
_SNIPPET_LENGTH = 30


def _convert_message_to_document(
    message: DiscordMessage,
    sections: list[TextSection],
) -> Document:
    """把一条 Discord 消息转换成文档。

    之所以在外面先准备好 sections，是因为如果消息带线程，
    历史内容需要通过异步调用先行拉取。
    """

    metadata: dict[str, str | list[str]] = {}
    semantic_substring = ""

    # 理论上这里只有文本频道消息，但仍然做一次显式判断更稳妥
    if isinstance(message.channel, TextChannel) and (channel_name := message.channel.name):
        metadata["Channel"] = channel_name
        semantic_substring += f" in Channel: #{channel_name}"

    # 如果消息来自线程，就把线程信息补到元数据和语义标识里
    if isinstance(message.channel, Thread):
        # 线程对象会有独立标题
        title = message.channel.name

        # 把线程标题也拼进语义标识，便于检索时辨认
        semantic_substring += f" in Thread: {title}"

    snippet: str = message.content[:_SNIPPET_LENGTH].rstrip() + "..." if len(message.content) > _SNIPPET_LENGTH else message.content

    semantic_identifier = f"{message.author.name} said{semantic_substring}: {snippet}"

    # 如果没有编辑时间，就退回到创建时间
    doc_updated_at = message.edited_at if message.edited_at else message.created_at
    if doc_updated_at and doc_updated_at.tzinfo is None:
        doc_updated_at = doc_updated_at.replace(tzinfo=timezone.utc)
    elif doc_updated_at:
        doc_updated_at = doc_updated_at.astimezone(timezone.utc)

    return Document(
        id=f"{_DISCORD_DOC_ID_PREFIX}{message.id}",
        source=DocumentSource.DISCORD,
        semantic_identifier=semantic_identifier,
        doc_updated_at=doc_updated_at,
        blob=message.content.encode("utf-8"),
        extension=".txt",
        size_bytes=len(message.content.encode("utf-8")),
        metadata=metadata if metadata else None,
    )


async def _fetch_filtered_channels(
    discord_client: Client,
    server_ids: list[int] | None,
    channel_names: list[str] | None,
) -> list[TextChannel]:
    filtered_channels: list[TextChannel] = []

    for channel in discord_client.get_all_channels():
        if not channel.permissions_for(channel.guild.me).read_message_history:
            continue
        if not isinstance(channel, TextChannel):
            continue
        if server_ids and len(server_ids) > 0 and channel.guild.id not in server_ids:
            continue
        if channel_names and channel.name not in channel_names:
            continue
        filtered_channels.append(channel)

    logging.info(f"Found {len(filtered_channels)} channels for the authenticated user")
    return filtered_channels


async def _fetch_documents_from_channel(
    channel: TextChannel,
    start_time: datetime | None,
) -> AsyncIterable[DiscordMessage]:
    """遍历一个频道及其线程中的原始 Discord 消息。

    这里先停留在“消息层”，让上层自己决定是要构造成完整文档，
    还是只做轻量 ID 统计。
    """
    # Discord 的时间纪元从 2015-01-01 开始
    discord_epoch = datetime(2015, 1, 1, tzinfo=timezone.utc)
    if start_time and start_time < discord_epoch:
        start_time = discord_epoch

    # 注意：这里必须用 `limit=None`，才能由 SDK 自动完成分页并取全量
    # 该 SDK 对 `limit` 的语义处理比较混杂，同时影响分页和返回条数
    # 如果不这么写，历史消息和归档线程常常只返回 100 条
    # 设成 `None` 后，SDK 会按每次 100 条的节奏自动翻页

    async for channel_message in channel.history(
        limit=None,
        after=start_time,
    ):
        # 跳过系统消息等非默认类型消息
        if channel_message.type != MessageType.default:
            continue

        yield channel_message

    for active_thread in channel.threads:
        async for thread_message in active_thread.history(
            limit=None,
            after=start_time,
        ):
            # 跳过系统消息等非默认类型消息
            if thread_message.type != MessageType.default:
                continue

            yield thread_message

    async for archived_thread in channel.archived_threads(
        limit=None,
    ):
        async for thread_message in archived_thread.history(
            limit=None,
            after=start_time,
        ):
            # 跳过系统消息等非默认类型消息
            if thread_message.type != MessageType.default:
                continue

            yield thread_message


async def _manage_async_retrieval(
    token: str,
    requested_start_date_string: str,
    channel_names: list[str],
    server_ids: list[int],
    start: datetime | None = None,
) -> AsyncIterable[DiscordMessage]:
    """使用异步 Discord 客户端抓取消息。

    这里的 `start` 只作为底层抓取的下界。
    如果上层需要更窄的时间窗口，应在迭代时自行过滤，
    这样同一套全量扫描逻辑也能兼容其他同步场景。
    """
    # 把配置中的开始日期字符串解析成 datetime
    pull_date: datetime | None = datetime.strptime(requested_start_date_string, "%Y-%m-%d").replace(tzinfo=timezone.utc) if requested_start_date_string else None

    # 把配置里的开始日期当作全量扫描的最早下界
    start_time = max(filter(None, [start, pull_date])) if start or pull_date else None
    proxy_url: str | None = os.environ.get("https_proxy") or os.environ.get("http_proxy")
    if proxy_url:
        logging.info(f"Using proxy for Discord: {proxy_url}")

    intents = Intents.default()
    intents.message_content = True
    async with Client(intents=intents, proxy=proxy_url) as cli:
        client_task = asyncio.create_task(cli.start(token))
        try:
            await cli.wait_until_ready()

            filtered_channels: list[TextChannel] = await _fetch_filtered_channels(
                discord_client=cli,
                server_ids=server_ids,
                channel_names=channel_names,
            )

            for channel in filtered_channels:
                async for message in _fetch_documents_from_channel(
                    channel=channel,
                    start_time=start_time,
                ):
                    yield message
        finally:
            await cli.close()
            client_task.cancel()
            with suppress(asyncio.CancelledError):
                await client_task


def _iterate_async_messages(async_messages: AsyncIterable[DiscordMessage]) -> Iterable[DiscordMessage]:
    """把异步 Discord 抓取桥接成现有同步连接器接口。"""
    item_queue: Queue[DiscordMessage | BaseException | None] = Queue()

    async def consume_messages() -> None:
        async for message in async_messages:
            item_queue.put(message)

    def run_consumer() -> None:
        try:
            asyncio.run(consume_messages())
        except BaseException as exc:
            item_queue.put(exc)
        finally:
            item_queue.put(None)

    consumer_thread = Thread(target=run_consumer, name="discord-connector-retrieval", daemon=True)
    consumer_thread.start()

    while True:
        item = item_queue.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        yield item

    consumer_thread.join()


class DiscordConnector(LoadConnector, PollConnector, SlimConnectorWithPermSync):
    """用于读取 Discord 消息和频道的连接器。"""

    def __init__(
        self,
        server_ids: list[str] | None = None,
        channel_names: list[str] | None = None,
        # YYYY-MM-DD
        start_date: str | None = None,
        batch_size: int = INDEX_BATCH_SIZE,
    ):
        self.batch_size = batch_size
        self.channel_names: list[str] = channel_names if channel_names else []
        self.server_ids: list[int] = [int(server_id) for server_id in server_ids] if server_ids else []
        self._discord_bot_token: str | None = None
        self.requested_start_date_string: str = start_date or ""

    @property
    def discord_bot_token(self) -> str:
        if self._discord_bot_token is None:
            raise ConnectorMissingCredentialError("Discord")
        return self._discord_bot_token

    def _iter_merged_documents(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> GenerateDocumentsOutput:
        """在给定轮询窗口内，把 Discord 消息合并成批量文档。"""
        doc_batch: list[Document] = []

        def _message_created_at(message: DiscordMessage) -> datetime:
            created_at = message.created_at
            if created_at.tzinfo is None:
                return created_at.replace(tzinfo=timezone.utc)
            return created_at.astimezone(timezone.utc)

        def _is_in_window(message: DiscordMessage) -> bool:
            created_at = _message_created_at(message)
            if start is not None and created_at < start:
                return False
            if end is not None and created_at >= end:
                return False
            return True

        def merge_batch():
            nonlocal doc_batch
            id = doc_batch[0].id
            min_updated_at = doc_batch[0].doc_updated_at
            max_updated_at = doc_batch[-1].doc_updated_at
            blob = b""
            size_bytes = 0
            for d in doc_batch:
                min_updated_at = min(min_updated_at, d.doc_updated_at)
                max_updated_at = max(max_updated_at, d.doc_updated_at)
                blob += b"\n\n" + d.blob
                size_bytes += d.size_bytes

            return Document(
                id=id,
                source=DocumentSource.DISCORD,
                semantic_identifier=f"{min_updated_at} -> {max_updated_at}",
                doc_updated_at=max_updated_at,
                blob=blob,
                extension=".txt",
                size_bytes=size_bytes,
            )

        for message in _iterate_async_messages(
            _manage_async_retrieval(
                token=self.discord_bot_token,
                requested_start_date_string=self.requested_start_date_string,
                channel_names=self.channel_names,
                server_ids=self.server_ids,
                start=start,
            )
        ):
            if not _is_in_window(message):
                continue

            sections = [
                TextSection(
                    text=message.content,
                    link=message.jump_url,
                )
            ]
            doc = _convert_message_to_document(message, sections)
            doc_batch.append(doc)
            if len(doc_batch) >= self.batch_size:
                yield [merge_batch()]
                doc_batch = []

        if doc_batch:
            yield [merge_batch()]

    def _manage_doc_batching(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> GenerateDocumentsOutput:
        yield from self._iter_merged_documents(start=start, end=end)

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        self._discord_bot_token = credentials["discord_bot_token"]
        return None

    def validate_connector_settings(self) -> None:
        """校验 Discord 连接器设置。"""
        if not self.discord_bot_token:
            raise ConnectorMissingCredentialError("Discord")

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Any:
        """按时间窗口轮询 Discord 最近消息。"""
        return self._manage_doc_batching(
            datetime.fromtimestamp(start, tz=timezone.utc),
            datetime.fromtimestamp(end, tz=timezone.utc),
        )

    def load_from_state(self) -> Any:
        """全量加载 Discord 消息。"""
        return self._manage_doc_batching(None, None)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        del callback
        slim_doc_batch: list[SlimDocument] = []
        full_scan_batch_size = 0
        full_scan_batch_first_id: str | None = None

        for message in _iterate_async_messages(
            _manage_async_retrieval(
                token=self.discord_bot_token,
                requested_start_date_string=self.requested_start_date_string,
                channel_names=self.channel_names,
                server_ids=self.server_ids,
                start=None,
            )
        ):
            if full_scan_batch_first_id is None:
                full_scan_batch_first_id = f"{_DISCORD_DOC_ID_PREFIX}{message.id}"
            full_scan_batch_size += 1

            if full_scan_batch_size >= self.batch_size:
                slim_doc_batch.append(SlimDocument(id=full_scan_batch_first_id))
                full_scan_batch_size = 0
                full_scan_batch_first_id = None

                if len(slim_doc_batch) >= self.batch_size:
                    yield slim_doc_batch
                    slim_doc_batch = []

        if full_scan_batch_first_id is not None:
            slim_doc_batch.append(SlimDocument(id=full_scan_batch_first_id))

        if slim_doc_batch:
            yield slim_doc_batch


if __name__ == "__main__":
    import os
    import time

    end = time.time()
    # 1 day
    start = end - 24 * 60 * 60 * 1
    # "1,2,3"
    server_ids: str | None = os.environ.get("server_ids", None)
    # "channel1,channel2"
    channel_names: str | None = os.environ.get("channel_names", None)

    connector = DiscordConnector(
        server_ids=server_ids.split(",") if server_ids else [],
        channel_names=channel_names.split(",") if channel_names else [],
        start_date=os.environ.get("start_date", None),
    )
    connector.load_credentials({"discord_bot_token": os.environ.get("discord_bot_token")})

    for doc_batch in connector.poll_source(start, end):
        for doc in doc_batch:
            print(doc)
