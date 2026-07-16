"""Salesforce 数据源连接器。

【这个文件是干什么的？】
- 负责通过 Salesforce REST API 和 SOQL 读取 CRM 对象记录，并把每条记录转换为 RAGFlow 可索引的 `Document`。

【在项目中的角色】
- 它是一个带 checkpoint 的业务系统连接器，按对象类型分别维护增量游标，适合持续同步 CRM 数据。

【几个初学者需要知道的概念】
- Salesforce 数据是按 SObject 组织的，例如 `Account`、`Contact`、`Case`。
- 这里默认支持一组常见对象，也允许通过 `objects` 自定义同步范围。
- 增量同步使用 `SystemModstamp`，它比普通更新时间字段更适合作为服务端增量游标。
- checkpoint 不是全局一个时间点，而是“每个对象一个 cursor”，这样某个对象失败时不会拖累其他对象回退。
- 鉴权依赖 Salesforce Connected App 的 OAuth 2.0 client credentials 流程。

【谁调用它？】
- 一般由带 checkpoint 的同步任务、清理失效文档流程和连接器配置校验流程调用。

补充说明：
- 对接系统：Salesforce CRM。
- 数据类型：SObject 记录字段、对象类型、记录链接等。
- 鉴权方式：OAuth 2.0 client credentials（Connected App）。
- 增量同步：依赖每个对象的 `SystemModstamp` 游标。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Generator
from urllib.parse import urljoin

import requests

from common.data_source.config import INDEX_BATCH_SIZE
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from common.data_source.interfaces import (
    CheckpointedConnectorWithPermSync,
    SecondsSinceUnixEpoch,
    SlimConnectorWithPermSync,
)
from common.data_source.models import ConnectorCheckpoint, SlimDocument

logger = logging.getLogger(__name__)

_DEFAULT_API_VERSION = "v59.0"

# 默认会同步的 CRM 对象。
# 调用方也可以通过 `objects` 覆盖。
# `Knowledge__kav` 之所以默认带上，是因为知识文章场景很常见；
# 但如果租户未启用 Knowledge，它会在运行时被安全跳过。
_DEFAULT_OBJECTS = ["Account", "Contact", "Opportunity", "Case", "Knowledge__kav"]

# Knowledge 文章对象只有在开启 Salesforce Knowledge 时才存在。
# 它是默认对象里唯一一个“缺失时可静默跳过”的对象；
# 其他对象若缺失或不可查询，都视为配置错误。
_OPTIONAL_OBJECTS = frozenset({"Knowledge__kav"})


class SalesforceObjectUnavailable(UnexpectedValidationError):
    """表示某个 SObject 在当前租户/用户下确实不存在，或不可查询。

    典型触发场景：
    - HTTP 404：describe 一个不存在的对象
    - HTTP 400 且 `errorCode == "INVALID_TYPE"`：SOQL 查询了不存在的对象

    它继承自 `UnexpectedValidationError`，这样既能被现有宽泛异常处理捕获，
    又能让清理流程区分：
    - “对象真实不存在” -> 可安全跳过
    - “瞬时失败/权限失败/分页失败” -> 必须中止，避免误删仍然存在的索引文档
    """


def _is_object_unavailable(resp: requests.Response) -> bool:
    """判断响应是否表示“SObject 真的不存在”，而不是暂时错误或权限错误。"""
    if resp.status_code == 404:
        return True
    if resp.status_code == 400:
        try:
            payload = resp.json()
        except ValueError:
            return "INVALID_TYPE" in (resp.text or "")
        entries = payload if isinstance(payload, list) else [payload]
        for entry in entries:
            if isinstance(entry, dict) and entry.get("errorCode") == "INVALID_TYPE":
                return True
    return False


class SalesforceCheckpoint(ConnectorCheckpoint):
    """按对象保存 `SystemModstamp` 游标的 checkpoint。

    游标以 ISO-8601 字符串形式、按 SObject 名称存储。
    这样每个对象都能独立推进：比如 `Case` 同步中途失败，不会把 `Account`
    的进度也一起回退。
    """

    cursors: dict[str, str] | None = None


class SalesforceConnector(CheckpointedConnectorWithPermSync, SlimConnectorWithPermSync):
    """Salesforce CRM 连接器。

    需要一个启用了以下配置的 Connected App：
      - 开启 `Client Credentials Flow`
      - OAuth scope 至少包含 `api`、`refresh_token`
        （虽然这里不使用 refresh token，但 Salesforce 发 token 时通常要求带上）

    执行用户必须对 `objects` 列出的每个对象都有读取权限；
    权限不足会在校验阶段以 `403` 的形式暴露，而不是悄悄返回空页。
    """

    def __init__(
        self,
        batch_size: int = INDEX_BATCH_SIZE,
        objects: list[str] | None = None,
        api_version: str = _DEFAULT_API_VERSION,
    ) -> None:
        self.batch_size = batch_size
        self.api_version = api_version
        self.objects = [obj.strip() for obj in (objects or _DEFAULT_OBJECTS) if obj and obj.strip()]
        self._instance_url: str | None = None
        self._access_token: str | None = None

    # ------------------------------------------------------------------
    # 鉴权
    # ------------------------------------------------------------------

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        instance_url = (credentials.get("instance_url") or "").rstrip("/")
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")

        if not all([instance_url, client_id, client_secret]):
            raise ConnectorMissingCredentialError("Salesforce credentials are incomplete (instance_url, client_id, client_secret required)")

        token_url = urljoin(instance_url + "/", "services/oauth2/token")
        try:
            resp = requests.post(
                token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": client_id,
                    "client_secret": client_secret,
                },
                timeout=60,
            )
        except requests.RequestException as exc:
            raise ConnectorMissingCredentialError(f"Salesforce token request failed: {exc}")

        if not resp.ok:
            # Salesforce 通常会返回 {"error": "...", "error_description": "..."}。
            try:
                body = resp.json()
                detail = body.get("error_description") or body.get("error") or resp.text
            except ValueError:
                detail = resp.text[:200]
            raise ConnectorMissingCredentialError(f"Failed to acquire Salesforce access token (HTTP {resp.status_code}): {detail}")

        data = resp.json()
        token = data.get("access_token")
        # Salesforce 会在 token 响应里回传租户的“规范 instance_url”。
        # 优先使用它，避免租户迁移 pod 后还打到旧地址。
        canonical = (data.get("instance_url") or "").rstrip("/")
        if not token:
            raise ConnectorMissingCredentialError("Salesforce token response did not contain access_token")

        self._access_token = token
        self._instance_url = canonical or instance_url
        return None

    # ------------------------------------------------------------------
    # 配置校验
    # ------------------------------------------------------------------

    def validate_connector_settings(self) -> None:
        if not self._access_token or not self._instance_url:
            raise ConnectorMissingCredentialError("Salesforce")

        # `/sobjects` 是一个低成本探针：
        # 它既能验证连接可达，也能验证用户是否具备基本 API 访问权限。
        resp = self._get(f"{self._base()}/sobjects")
        if resp.status_code == 401:
            raise ConnectorMissingCredentialError("Salesforce access token is invalid or expired.")
        if resp.status_code == 403:
            raise InsufficientPermissionsError("The Salesforce execution user lacks API access; enable the 'API Enabled' profile permission.")
        if not resp.ok:
            raise UnexpectedValidationError(f"Salesforce validation failed (HTTP {resp.status_code}): {resp.text[:200]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ConnectorValidationError(f"Salesforce /sobjects response is not JSON: {exc}")
        if "sobjects" not in payload:
            raise ConnectorValidationError("Unexpected response format from Salesforce /sobjects.")

        # 在校验阶段尽早发现对象名拼写错误或不可查询问题，
        # 避免同步时“静默漏数”。
        queryable = {so["name"]: bool(so.get("queryable", False)) for so in payload.get("sobjects", []) if isinstance(so, dict) and so.get("name")}
        unknown: list[str] = []
        not_queryable: list[str] = []
        for obj in self.objects:
            if obj not in queryable:
                # Knowledge__kav 是可选默认对象，缺失时不视为硬错误。
                if obj in _OPTIONAL_OBJECTS:
                    logger.warning(
                        "Salesforce: optional object %s not present in this org; it will be skipped.",
                        obj,
                    )
                    continue
                unknown.append(obj)
            elif not queryable[obj]:
                not_queryable.append(obj)

        if unknown or not_queryable:
            problems = []
            if unknown:
                problems.append(f"unknown object(s): {', '.join(sorted(unknown))}")
            if not_queryable:
                problems.append(f"non-queryable object(s): {', '.join(sorted(not_queryable))}")
            raise ConnectorValidationError("Salesforce 'objects' configuration is invalid — " + "; ".join(problems) + ". Check for typos and that the execution user has read access to each object.")

    # ------------------------------------------------------------------
    # Checkpoint 辅助方法
    # ------------------------------------------------------------------

    def build_dummy_checkpoint(self) -> SalesforceCheckpoint:
        return SalesforceCheckpoint(has_more=True, cursors={})

    def validate_checkpoint_json(self, checkpoint_json: str) -> SalesforceCheckpoint:
        try:
            return SalesforceCheckpoint.model_validate_json(checkpoint_json)
        except Exception:
            return self.build_dummy_checkpoint()

    # ------------------------------------------------------------------
    # 核心加载逻辑
    # ------------------------------------------------------------------

    def poll_source(self, start: SecondsSinceUnixEpoch, end: SecondsSinceUnixEpoch) -> Any:
        return self._iter_documents(since_epoch=start, until_epoch=end if end else None)

    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        if not isinstance(checkpoint, SalesforceCheckpoint):
            checkpoint = self.build_dummy_checkpoint()
        since = start if start else None
        until = end if end else None
        return self._iter_documents(checkpoint=checkpoint, since_epoch=since, until_epoch=until)

    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConnectorCheckpoint,
    ) -> Any:
        return self.load_from_checkpoint(start, end, checkpoint)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> Generator[list[SlimDocument], None, None]:
        """按批返回瘦文档，用于清理失效索引或权限同步。

        Salesforce 记录 ID 本身只有对象内意义，因此这里使用
        `Account/0015g00000...` 这种带对象名前缀的形式，避免不同对象间 ID 冲突。
        """
        if not self._access_token:
            raise ConnectorMissingCredentialError("Salesforce")

        batch: list[SlimDocument] = []
        for obj in self.objects:
            try:
                for record in self._query_records(obj, fields=["Id"], since_epoch=None):
                    rec_id = record.get("Id")
                    if not rec_id:
                        continue
                    doc_id = f"{obj}/{rec_id}"
                    if callback:
                        callback(doc_id, obj)
                    batch.append(SlimDocument(id=doc_id))
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
            except SalesforceObjectUnavailable:
                # 对象真实不存在（例如未启用 Knowledge 的 Knowledge__kav）时可安全跳过，
                # 因为它本来也不会有记录，不会因此制造“孤儿索引文档”。
                logger.warning("Salesforce prune skipping %s (object unavailable)", obj)
                continue
            # 其他任何失败都必须继续向外抛出，避免清理逻辑基于不完整快照误删数据。
        if batch:
            yield batch

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _base(self) -> str:
        return f"{self._instance_url}/services/data/{self.api_version}"

    def _get(self, url: str) -> requests.Response:
        return requests.get(
            url,
            headers={
                "Authorization": f"Bearer {self._access_token}",
                "Accept": "application/json",
            },
            timeout=60,
        )

    def _get_json(self, url: str, *, context: str) -> dict:
        """请求 `url` 并解析 JSON。

        遇到非 2xx 响应时直接抛错，避免 429/5xx 被误当成“空页”，导致 checkpoint
        错误推进、进而永久漏掉记录。
        """
        resp = self._get(url)
        if not resp.ok:
            body_snippet = resp.text[:200] if resp.text else ""
            logger.error(
                "Salesforce request failed (%s): HTTP %s url=%s body=%s",
                context,
                resp.status_code,
                url,
                body_snippet,
            )
            if _is_object_unavailable(resp):
                raise SalesforceObjectUnavailable(f"Salesforce object unavailable ({context}): HTTP {resp.status_code} {body_snippet}")
            raise UnexpectedValidationError(f"Salesforce request failed ({context}): HTTP {resp.status_code} {body_snippet}")
        try:
            return resp.json()
        except ValueError as exc:
            raise UnexpectedValidationError(f"Salesforce response is not JSON ({context}): {exc}")

    def _describe_fields(self, obj: str) -> list[str]:
        """返回对象 `obj` 的字段 API 名列表。

        会过滤掉 `address`、`location` 这类复合字段，因为 SOQL 对它们通常需要
        使用更细的子字段投影。
        """
        data = self._get_json(
            f"{self._base()}/sobjects/{obj}/describe",
            context=f"describe {obj}",
        )
        fields = []
        for field in data.get("fields", []):
            if field.get("type") in {"address", "location"}:
                continue
            name = field.get("name")
            if name:
                fields.append(name)
        if "Id" not in fields:
            fields.insert(0, "Id")
        return fields

    def _query_records(
        self,
        obj: str,
        fields: list[str],
        since_epoch: float | None,
        until_epoch: float | None = None,
    ) -> Generator[dict, None, None]:
        """按页产出对象 `obj` 的原始记录，按时间从旧到新。

        查询会按 `SystemModstamp` 升序排序，这样即使中途分页被打断，
        下次也能从最近一次持久化的时间点继续向前推进。
        """
        field_list = ",".join(fields)
        filters = []
        if since_epoch:
            since_iso = datetime.fromtimestamp(since_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            filters.append(f"SystemModstamp > {since_iso}")
        if until_epoch:
            until_iso = datetime.fromtimestamp(until_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            filters.append(f"SystemModstamp <= {until_iso}")
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        soql = f"SELECT {field_list} FROM {obj}{where} ORDER BY SystemModstamp ASC"

        url: str | None = f"{self._base()}/query?q={requests.utils.quote(soql)}"
        while url:
            page = self._get_json(url, context=f"query {obj}")
            for record in page.get("records", []):
                yield record
            next_url = page.get("nextRecordsUrl")
            url = f"{self._instance_url}{next_url}" if next_url else None

    @staticmethod
    def _record_to_text(obj: str, record: dict) -> str:
        """把 SOQL 记录拍平成稳定的纯文本内容。

        这里强调“稳定”很重要：字段顺序固定、输出格式固定，
        否则服务端字段顺序一变，内容哈希就会全部变化，导致每轮同步都被误判为全量更新。
        """
        lines = [f"Salesforce {obj}"]
        for key in sorted(record.keys()):
            if key in ("attributes",):
                continue
            value = record[key]
            if value is None or value == "":
                continue
            if isinstance(value, (dict, list)):
                # 关系字段（例如 Contact 上的 Account）直接保留其值表示，
                # 避免在这里无限递归展开。
                lines.append(f"{key}: {value}")
            else:
                lines.append(f"{key}: {value}")
        return "\n".join(lines)

    def _iter_documents(
        self,
        checkpoint: SalesforceCheckpoint | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
    ):
        from common.data_source.models import Document

        cursors: dict[str, str] = {}
        if checkpoint and checkpoint.cursors:
            cursors = dict(checkpoint.cursors)

        batch: list[Document] = []

        for obj in self.objects:
            try:
                fields = self._describe_fields(obj)
            except SalesforceObjectUnavailable:
                # 对象真实不存在时安全跳过；但临时性失败不能吞掉，
                # 否则这一轮同步会悄悄漏掉整类对象的数据。
                logger.warning(
                    "Salesforce skipping %s (object not present in this org)",
                    obj,
                )
                continue

            # 每个对象自己的 cursor 优先级高于调用方传入的全局时间窗。
            # 因为 cursor 记录的是该对象“最后一个成功处理的记录时间”，
            # 不能因为外部给了更早的 since_epoch 就把它倒退回去。
            obj_since = since_epoch
            cursor_iso = cursors.get(obj)
            if cursor_iso:
                try:
                    cur_dt = datetime.fromisoformat(cursor_iso.replace("Z", "+00:00"))
                    cur_ts = cur_dt.timestamp()
                    obj_since = max(obj_since or 0, cur_ts)
                except ValueError:
                    pass

            latest_iso: str | None = cursor_iso
            try:
                for record in self._query_records(obj, fields, obj_since, until_epoch):
                    rec_id = record.get("Id")
                    if not rec_id:
                        continue

                    modified_str: str = record.get("SystemModstamp", "")
                    modified_dt: datetime | None = None
                    if modified_str:
                        try:
                            modified_dt = datetime.fromisoformat(modified_str.replace("Z", "+00:00"))
                        except ValueError:
                            modified_dt = None

                    doc_updated_at = modified_dt or datetime.now(timezone.utc)

                    # 展示名称优先选 `Name`；再退回 `Subject`（Case）或
                    # `Title`（Knowledge）；最后才用 `<Object>/<Id>` 兜底。
                    name = record.get("Name") or record.get("Subject") or record.get("Title") or f"{obj}/{rec_id}"

                    body = self._record_to_text(obj, record)
                    blob = body.encode("utf-8")

                    doc = Document(
                        id=f"{obj}/{rec_id}",
                        source="salesforce",
                        semantic_identifier=str(name),
                        extension=".txt",
                        blob=blob,
                        doc_updated_at=doc_updated_at,
                        size_bytes=len(blob),
                        metadata={
                            "object": obj,
                            "record_id": rec_id,
                            "web_url": f"{self._instance_url}/{rec_id}",
                        },
                    )
                    batch.append(doc)
                    if modified_str:
                        latest_iso = modified_str
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
            except UnexpectedValidationError as exc:
                # 这里不能跳过继续下一个对象，否则任务可能整体成功结束，
                # 全局轮询窗口就会越过当前对象缺失的记录，造成永久漏数。
                logger.warning("Salesforce %s query failed: %s", obj, exc)
                raise

            if latest_iso:
                cursors[obj] = latest_iso

        if batch:
            yield batch

        if checkpoint is not None:
            checkpoint.cursors = cursors
            checkpoint.has_more = False
