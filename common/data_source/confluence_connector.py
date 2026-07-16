"""
================================================================================
Confluence 连接器。
================================================================================

【这个文件是干什么的？】
  - 对接 Confluence Cloud / Server，抓取页面、评论和附件，并转换成内部文档。

【在项目中的角色】
  - 它是 Atlassian Confluence 数据源的核心实现，包含鉴权、分页、限流、CQL 查询、附件处理和 checkpoint 逻辑。

【几个初学者需要知道的概念】
  - CQL：Confluence Query Language，用于筛选页面、评论、附件。
- Cloud / Server：Confluence 云版与私有部署版接口细节不同。
- Checkpoint：记录下一页 URL，支持任务中断后续跑。
- ExternalAccess：文档的外部访问控制信息。

【谁调用它？】
  - 索引任务、权限同步流程、连接器运行器，以及上层数据源配置流程。
================================================================================
"""

import copy
import json
import logging
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, cast, Iterator, Callable, Generator

import requests
from typing_extensions import override
from urllib.parse import quote

import bs4
from atlassian.errors import ApiError
from atlassian import Confluence
from requests.exceptions import HTTPError

from common.data_source.config import (
    INDEX_BATCH_SIZE,
    DocumentSource,
    CONTINUE_ON_CONNECTOR_FAILURE,
    CONFLUENCE_CONNECTOR_LABELS_TO_SKIP,
    CONFLUENCE_TIMEZONE_OFFSET,
    CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE,
    CONFLUENCE_SYNC_TIME_BUFFER_SECONDS,
    OAUTH_CONFLUENCE_CLOUD_CLIENT_ID,
    OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET,
    _DEFAULT_PAGINATION_LIMIT,
    _PROBLEMATIC_EXPANSIONS,
    _REPLACEMENT_EXPANSIONS,
    _USER_NOT_FOUND,
    _COMMENT_EXPANSION_FIELDS,
    _ATTACHMENT_EXPANSION_FIELDS,
    _PAGE_EXPANSION_FIELDS,
    ONE_DAY,
    ONE_HOUR,
    _RESTRICTIONS_EXPANSION_FIELDS,
    _SLIM_DOC_BATCH_SIZE,
    CONFLUENCE_CONNECTOR_ATTACHMENT_SIZE_THRESHOLD,
)
from common.data_source.exceptions import ConnectorMissingCredentialError, ConnectorValidationError, InsufficientPermissionsError, UnexpectedValidationError, CredentialExpiredError
from common.data_source.html_utils import format_document_soup
from common.data_source.interfaces import (
    ConnectorCheckpoint,
    CredentialsConnector,
    SecondsSinceUnixEpoch,
    SlimConnectorWithPermSync,
    StaticCredentialsProvider,
    CheckpointedConnector,
    SlimConnector,
    CredentialsProviderInterface,
    ConfluenceUser,
    IndexingHeartbeatInterface,
    AttachmentProcessingResult,
    CheckpointOutput,
)
from common.data_source.models import ConnectorFailure, Document, TextSection, ImageSection, BasicExpertInfo, DocumentFailure, GenerateSlimDocumentOutput, SlimDocument, ExternalAccess
from common.data_source.utils import (
    load_all_docs_from_checkpoint_connector,
    scoped_url,
    process_confluence_user_profiles_override,
    confluence_refresh_tokens,
    run_with_timeout,
    _handle_http_error,
    update_param_in_path,
    get_start_param_from_url,
    build_confluence_document_id,
    datetime_from_string,
    is_atlassian_date_error,
    validate_attachment_filetype,
)
from rag.utils.redis_conn import RedisDB, REDIS_CONN

_USER_ID_TO_DISPLAY_NAME_CACHE: dict[str, str | None] = {}
_USER_EMAIL_CACHE: dict[str, str | None] = {}


class ConfluenceCheckpoint(ConnectorCheckpoint):
    next_page_url: str | None


class ConfluenceRateLimitError(Exception):
    pass


class OnyxConfluence:
    """对第三方 `Confluence` 客户端做的一层定制封装。

    主要目的：
    A. 扩展默认客户端，补齐自定义 CQL 调用能力。
    B. 统一处理限流、重试和凭证续期。

    这样做的原因是第三方客户端对 CQL expansion 的支持并不完整。
    同时，本类对外暴露的方法会自动套上一层限流与重试处理。
    """

    CREDENTIAL_PREFIX = "connector:confluence:credential"
    CREDENTIAL_TTL = 300  # 5 min
    PROBE_TIMEOUT = 5  # 5 seconds

    def __init__(
        self,
        is_cloud: bool,
        url: str,
        credentials_provider: CredentialsProviderInterface,
        timeout: int | None = None,
        scoped_token: bool = False,
        # 一般不建议显式传入；这里保留可覆盖能力，主要是为了便于测试
        confluence_user_profiles_override: list[dict[str, str]] | None = (CONFLUENCE_CONNECTOR_USER_PROFILES_OVERRIDE),
    ) -> None:
        self.base_url = url  #'/'.join(url.rstrip("/").split("/")[:-1])
        url = scoped_url(url, "confluence") if scoped_token else url

        self._is_cloud = is_cloud
        self._url = url.rstrip("/")
        self._credentials_provider = credentials_provider
        self.scoped_token = scoped_token
        self.redis_client: RedisDB | None = None
        self.static_credentials: dict[str, Any] | None = None
        if self._credentials_provider.is_dynamic():
            self.redis_client = REDIS_CONN
        else:
            self.static_credentials = self._credentials_provider.get_credentials()

        self._confluence = Confluence(url)
        self.credential_key: str = self.CREDENTIAL_PREFIX + f":credential_{self._credentials_provider.get_provider_key()}"

        self._kwargs: Any = None

        self.shared_base_kwargs: dict[str, str | int | bool] = {
            "api_version": "cloud" if is_cloud else "latest",
            "backoff_and_retry": True,
            "cloud": is_cloud,
        }
        if timeout:
            self.shared_base_kwargs["timeout"] = timeout

        self._confluence_user_profiles_override = process_confluence_user_profiles_override(confluence_user_profiles_override) if confluence_user_profiles_override else None

    def _renew_credentials(self) -> tuple[dict[str, Any], bool]:
        """刷新并返回当前可用的凭证。

        返回二元组：
        1. 最新可用的凭证字典。
        2. 一个布尔值，表示本次是否真的发生了凭证更新。

        这个方法设计上应该在分布式锁保护下调用：
        先加锁，再刷新凭证、持久化更新，最后释放锁。
        """
        # 静态凭证会预先加载，因此不需要走加锁或 Redis 缓存
        if self.static_credentials:
            return self.static_credentials, False

        if not self.redis_client:
            raise RuntimeError("self.redis_client is None")

        # 动态凭证需要配合锁，避免并发刷新冲突
        # 先查 Redis 缓存，查不到再回落到数据库提供方
        credential_raw = self.redis_client.get(self.credential_key)
        if credential_raw is not None:
            credential_bytes = cast(bytes, credential_raw)
            credential_str = credential_bytes.decode("utf-8")
            credential_json: dict[str, Any] = json.loads(credential_str)
        else:
            credential_json = self._credentials_provider.get_credentials()

        if "confluence_refresh_token" not in credential_json:
            # 如果是静态凭证，直接缓存并返回即可
            self.static_credentials = credential_json
            return credential_json, False

        if not OAUTH_CONFLUENCE_CLOUD_CLIENT_ID:
            raise RuntimeError("OAUTH_CONFLUENCE_CLOUD_CLIENT_ID must be set!")

        if not OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET:
            raise RuntimeError("OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET must be set!")

        # 判断是否需要刷新 token；这里选择“过半即刷新”策略
        # 
        now = datetime.now(timezone.utc)
        created_at = datetime.fromisoformat(credential_json["created_at"])
        expires_in: int = credential_json["expires_in"]
        renew_at = created_at + timedelta(seconds=expires_in // 2)
        if now <= renew_at:
            # 当前缓存凭证还比较新，可以继续用
            return credential_json, False

        # 走到这里就说明需要刷新 token 了
        logging.info("Renewing Confluence Cloud credentials...")
        new_credentials = confluence_refresh_tokens(
            OAUTH_CONFLUENCE_CLOUD_CLIENT_ID,
            OAUTH_CONFLUENCE_CLOUD_CLIENT_SECRET,
            credential_json["cloud_id"],
            credential_json["confluence_refresh_token"],
        )

        # 刷新后同时写回 Redis 和凭证提供方（通常是数据库）
        # Redis 这里用 5 分钟 TTL，因为上游提供了约 10 分钟的宽限期
        # 与其做强同步，不如让缓存更频繁过期，逻辑更简单
        # 
        # 
        new_credential_str = json.dumps(new_credentials)
        self.redis_client.set(self.credential_key, new_credential_str, exp=self.CREDENTIAL_TTL)
        self._credentials_provider.set_credentials(new_credentials)

        return new_credentials, True

    @staticmethod
    def _make_oauth2_dict(credentials: dict[str, Any]) -> dict[str, Any]:
        oauth2_dict: dict[str, Any] = {}
        if "confluence_refresh_token" in credentials:
            oauth2_dict["client_id"] = OAUTH_CONFLUENCE_CLOUD_CLIENT_ID
            oauth2_dict["token"] = {}
            oauth2_dict["token"]["access_token"] = credentials["confluence_access_token"]
        return oauth2_dict

    def _probe_connection(
        self,
        **kwargs: Any,
    ) -> None:
        merged_kwargs = {**self.shared_base_kwargs, **kwargs}
        # 这里单独加一个较短超时，避免探测请求无限卡住
        merged_kwargs["timeout"] = self.PROBE_TIMEOUT

        with self._credentials_provider:
            credentials, _ = self._renew_credentials()
            if self.scoped_token:
                # scoped token 在 v2 端点上不总是可用，因此这里改用 v1 探测
                token = credentials["confluence_access_token"]
                probe_url = f"{self.base_url}/rest/api/space?limit=1"
                import requests

                logging.info(f"First and Last 5 of token: {token[:5]}...{token[-5:]}")

                try:
                    r = requests.get(
                        probe_url,
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=10,
                    )
                    r.raise_for_status()
                except HTTPError as e:
                    if e.response.status_code == 403:
                        logging.warning("scoped token authenticated but not valid for probe endpoint (spaces)")
                    else:
                        if "WWW-Authenticate" in e.response.headers:
                            logging.warning(f"WWW-Authenticate: {e.response.headers['WWW-Authenticate']}")
                            logging.warning(f"Full error: {e.response.text}")
                        raise e
                return

            # 用一个最小化重试的直接客户端做探测，避免初始化阶段过度重试
            if "confluence_refresh_token" in credentials:
                logging.info("Probing Confluence with OAuth Access Token.")

                oauth2_dict: dict[str, Any] = OnyxConfluence._make_oauth2_dict(credentials)
                url = f"https://api.atlassian.com/ex/confluence/{credentials['cloud_id']}"
                confluence_client_with_minimal_retries = Confluence(url=url, oauth2=oauth2_dict, **merged_kwargs)
            else:
                logging.info("Probing Confluence with Personal Access Token.")
                url = self._url
                if self._is_cloud:
                    logging.info("running with cloud client")
                    confluence_client_with_minimal_retries = Confluence(
                        url=url,
                        username=credentials["confluence_username"],
                        password=credentials["confluence_access_token"],
                        **merged_kwargs,
                    )
                else:
                    confluence_client_with_minimal_retries = Confluence(
                        url=url,
                        token=credentials["confluence_access_token"],
                        **merged_kwargs,
                    )

            # 这个调用偶尔会无限挂起，所以外面再包一层超时保护
            spaces = run_with_timeout(
                timeout=10,
                func=confluence_client_with_minimal_retries.get_all_spaces,
                limit=1,
            )

            # 如需调试，可取消下面的注释
            # 下面这段尝试读取用户时区
            # 但遗憾的是，不管用户实际时区是什么，返回数据都会是 UTC
            # 即便 CQL 在解析输入时间时会按用户时区处理
            # space_key = spaces["results"][0]["key"]
            # space_details = confluence_client_with_minimal_retries.cql(f"space.key={space_key}+AND+type=space")

            if not spaces:
                raise RuntimeError(f"No spaces found at {url}! Check your credentials and wiki_base and make sure is_cloud is set correctly.")

            logging.info("Confluence probe succeeded.")

    def _initialize_connection(
        self,
        **kwargs: Any,
    ) -> None:
        """对外暴露的连接初始化入口，需要在线程安全前提下调用。"""
        merged_kwargs = {**self.shared_base_kwargs, **kwargs}
        with self._credentials_provider:
            credentials, _ = self._renew_credentials()
            self._confluence = self._initialize_connection_helper(credentials, **merged_kwargs)
            self._kwargs = merged_kwargs

    def _initialize_connection_helper(
        self,
        credentials: dict[str, Any],
        **kwargs: Any,
    ) -> Confluence:
        """内部连接初始化方法。

        这个函数本身不负责分布式锁；如果担心多线程或多实例同时修改凭证，
        需要在外层调用方处理好锁。
        """

        confluence = None

        # 用一个最小化重试的直接客户端做探测，避免初始化阶段过度重试
        if "confluence_refresh_token" in credentials:
            logging.info("Connecting to Confluence Cloud with OAuth Access Token.")

            oauth2_dict: dict[str, Any] = OnyxConfluence._make_oauth2_dict(credentials)
            url = f"https://api.atlassian.com/ex/confluence/{credentials['cloud_id']}"
            confluence = Confluence(url=url, oauth2=oauth2_dict, **kwargs)
        else:
            logging.info(f"Connecting to Confluence with Personal Access Token as user: {credentials['confluence_username']}")
            if self._is_cloud:
                confluence = Confluence(
                    url=self._url,
                    username=credentials["confluence_username"],
                    password=credentials["confluence_access_token"],
                    **kwargs,
                )
            else:
                confluence = Confluence(
                    url=self._url,
                    token=credentials["confluence_access_token"],
                    **kwargs,
                )

        return confluence

    # 参考 Atlassian 关于 Confluence Cloud 限流的官方说明：
    # 这里优先使用第三方客户端自带的限流能力
    # 再叠加一层更直接的错误处理与重试
    def _make_rate_limited_confluence_method(self, name: str, credential_provider: CredentialsProviderInterface | None) -> Callable[..., Any]:
        def wrapped_call(*args: list[Any], **kwargs: Any) -> Any:
            MAX_RETRIES = 5

            TIMEOUT = 600
            timeout_at = time.monotonic() + TIMEOUT

            for attempt in range(MAX_RETRIES):
                if time.monotonic() > timeout_at:
                    raise TimeoutError(f"Confluence call attempts took longer than {TIMEOUT} seconds.")

                # 这里主要依赖底层客户端自己做限流
                # 我们只在少数明确场景下追加额外重试
                try:
                    if credential_provider:
                        with credential_provider:
                            credentials, renewed = self._renew_credentials()
                            if renewed:
                                self._confluence = self._initialize_connection_helper(credentials, **self._kwargs)
                            attr = getattr(self._confluence, name, None)
                            if attr is None:
                                # 底层 Confluence 客户端没有这个属性或方法
                                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

                            return attr(*args, **kwargs)
                    else:
                        attr = getattr(self._confluence, name, None)
                        if attr is None:
                            # 底层 Confluence 客户端没有这个属性或方法
                            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

                        return attr(*args, **kwargs)

                except HTTPError as e:
                    delay_until = _handle_http_error(e, attempt)
                    logging.warning(f"HTTPError in confluence call. Retrying in {delay_until} seconds...")
                    while time.monotonic() < delay_until:
                        # 后续可以在这里检查停止信号，以便提前退出
                        time.sleep(1)
                except AttributeError as e:
                    # 第三方库内部偶发抛出 AttributeError，原因不总是明确
                    # 用户反馈它往往是偶发性的，因此这里简单重试
                    if attempt == MAX_RETRIES - 1:
                        raise e

                    logging.exception("Confluence Client raised an AttributeError. Retrying...")
                    time.sleep(5)

        return wrapped_call

    def __getattr__(self, name: str) -> Any:
        """动态拦截属性/方法访问，并在需要时包上重试逻辑。"""
        attr = getattr(self._confluence, name, None)
        if attr is None:
            # 底层 Confluence 客户端没有这个属性或方法
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        # 如果访问的不是方法，就直接返回属性值
        if not callable(attr):
            return attr

        # 以 `_` 开头的方法视为内部方法，不额外包裹
        if name.startswith("_"):
            return attr

        # 对公开方法统一包上一层限流/重试处理
        rate_limited_method: Callable[..., Any] = self._make_rate_limited_confluence_method(name, self._credentials_provider)

        return rate_limited_method

    def _try_one_by_one_for_paginated_url(
        self,
        url_suffix: str,
        initial_start: int,
        limit: int,
    ) -> Generator[dict[str, Any], None, str | None]:
        """按单条方式兜底遍历一段分页结果。

        它会从 `initial_start` 开始，逐条请求 `limit` 个对象（相当于每次 `limit=1`）。
        如果中间某一条失败，就跳过该条继续往后走，尽量返回能成功取到的结果。

        返回值是“理论上的下一页 url_suffix”；如果认为已经到底，则返回 `None`。

        TODO: 未来可以把失败对象也显式产出。
        TODO: 未来也许可以扩展到 Confluence Cloud。
        """
        if self._is_cloud:
            raise RuntimeError("This method is not implemented for Confluence Cloud.")

        found_empty_page = False
        temp_url_suffix = url_suffix

        for ind in range(limit):
            try:
                temp_url_suffix = update_param_in_path(url_suffix, "start", str(initial_start + ind))
                temp_url_suffix = update_param_in_path(temp_url_suffix, "limit", "1")
                logging.info(f"Making recovery confluence call to {temp_url_suffix}")
                raw_response = self.get(path=temp_url_suffix, advanced_mode=True)
                raw_response.raise_for_status()

                latest_results = raw_response.json().get("results", [])
                yield from latest_results

                if not latest_results:
                    # 没有更多结果了，直接退出循环
                    logging.info(f"No results found for call '{temp_url_suffix}'Stopping pagination.")
                    found_empty_page = True
                    break
            except Exception:
                logging.exception(f"Error in confluence call to {temp_url_suffix}. Continuing.")

        if found_empty_page:
            return None

        # 走到这里说明我们已经成功按单条方式尝试完 `limit` 个对象
        return update_param_in_path(url_suffix, "start", str(initial_start + limit))

    def _paginate_url(
        self,
        url_suffix: str,
        limit: int | None = None,
        # 上层可通过该回调拿到下一页要使用的 URL
        next_page_callback: Callable[[str], None] | None = None,
        force_offset_pagination: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """对顶层查询结果做分页遍历。"""
        if not limit:
            limit = _DEFAULT_PAGINATION_LIMIT

        url_suffix = update_param_in_path(url_suffix, "limit", str(limit))

        while url_suffix:
            logging.debug(f"Making confluence call to {url_suffix}")
            try:
                raw_response = self.get(
                    path=url_suffix,
                    advanced_mode=True,
                    params={
                        "body-format": "atlas_doc_format",
                        "expand": "body.atlas_doc_format",
                    },
                )
            except Exception as e:
                logging.exception(f"Error in confluence call to {url_suffix}")
                raise e

            try:
                raw_response.raise_for_status()
            except Exception as e:
                logging.warning(f"Error in confluence call to {url_suffix}")

                # 如果 URL 中带有已知有问题的 expansion，
                # 就替换成兼容的 expansion 后再试一次
                # 若仍失败，则继续向上抛错
                if _PROBLEMATIC_EXPANSIONS in url_suffix:
                    logging.warning(f"Replacing {_PROBLEMATIC_EXPANSIONS} with {_REPLACEMENT_EXPANSIONS} and trying again.")
                    url_suffix = url_suffix.replace(
                        _PROBLEMATIC_EXPANSIONS,
                        _REPLACEMENT_EXPANSIONS,
                    )
                    continue

                # 如果因为 500 失败，就退化成单条重试模式
                # 注意：这种迭代兜底只适用于 Server，Cloud 走的是游标分页
                if raw_response.status_code == 500 and not self._is_cloud:
                    initial_start = get_start_param_from_url(url_suffix)
                    if initial_start is None:
                        # 如果不是 offset 分页，这里就没法兜底处理
                        raise

                    # 这里只会产出该批次里成功取到的对象
                    new_url_suffix = yield from self._try_one_by_one_for_paginated_url(
                        url_suffix,
                        initial_start=initial_start,
                        limit=limit,
                    )

                    # 说明这里遇到了空页
                    if new_url_suffix is None:
                        if next_page_callback:
                            next_page_callback("")
                        break

                    url_suffix = new_url_suffix
                    continue

                else:
                    logging.exception(f"Error in confluence call to {url_suffix} \nRaw Response Text: {raw_response.text} \nFull Response: {raw_response.__dict__} \nError: {e} \n")
                    raise

            try:
                next_response = raw_response.json()
            except Exception as e:
                logging.exception(f"Failed to parse response as JSON. Response: {raw_response.__dict__}")
                raise e

            # 逐条产出结果，便于上层及时更新 checkpoint
            results = cast(list[dict[str, Any]], next_response.get("results", []))

            # 说明 1：
            # 要确保 start 的推进幅度不超过本次实际拿到的结果数。
            # Confluence API 有个比较奇怪的行为：如果传入的 limit
            # 超过了服务器配置允许的大小，它会偷偷缩小返回结果数，
            # 但不会同步修正 start 参数。
            # 这样会导致我们跳过一部分结果。
            #
            # 说明 2：
            # 这里特意手写逐条 `yield`（也就是 `for x in xs: yield x`），
            # 而不是直接 `yield from xs`，
            # 因为我们必须在产出最后一个元素前先调用 `next_page_callback`！
            #
            # 如果写成：
            #
            # ```py
            # yield from results
            # if next_page_callback:
            #   next_page_callback(url_suffix)
            # ```
            #
            # 那逻辑就会失效，因为迭代器会先结束，
            # 调用方驱动它的外层循环也会先退出，导致回调来不及被调用。

            old_url_suffix = url_suffix
            updated_start = get_start_param_from_url(old_url_suffix)
            url_suffix = cast(str, next_response.get("_links", {}).get("next", ""))
            for i, result in enumerate(results):
                updated_start += 1
                if url_suffix and next_page_callback and i == len(results) - 1:
                    # 如果当前已经是本页最后一个结果，就更新 URL
                    if not self._is_cloud:
                        # 如果 Confluence 声称后面还有结果，
                        # 就根据本页实际返回数量修正 start，再继续拉取
                        url_suffix = update_param_in_path(url_suffix, "start", str(updated_start))
                    # 通知调用方新的下一页 URL
                    next_page_callback(url_suffix)

                elif force_offset_pagination and i == len(results) - 1:
                    url_suffix = update_param_in_path(old_url_suffix, "start", str(updated_start))

                yield result

            # 我们观察到 Confluence 偶尔会返回 next 链接，
            # 但结果列表却是空的。这是它的一个接口异常，
            # 因此这里要显式兜底并停止分页。
            if url_suffix and not results:
                logging.info(f"No results found for call '{old_url_suffix}' despite next link being present. Stopping pagination.")
                break

    def build_cql_url(self, cql: str, expand: str | None = None) -> str:
        expand_string = f"&expand={expand}" if expand else ""
        return f"rest/api/content/search?cql={cql}{expand_string}"

    def paginated_cql_retrieval(
        self,
        cql: str,
        expand: str | None = None,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """`content/search` 端点可用于抓取页面、附件和评论。"""
        cql_url = self.build_cql_url(cql, expand)
        yield from self._paginate_url(cql_url, limit)

    def paginated_page_retrieval(
        self,
        cql_url: str,
        limit: int,
        # 上层可通过该回调拿到下一页要使用的 URL
        next_page_callback: Callable[[str], None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """对 `_paginate_url` 再包一层错误处理，便于页面抓取流程和测试复用。

        之所以要这样做，是因为当前的页面抓取需要手动处理下一页链接。
        """
        try:
            yield from self._paginate_url(cql_url, limit=limit, next_page_callback=next_page_callback)
        except Exception as e:
            logging.exception(f"Error in paginated_page_retrieval: {e}")
            raise e

    def cql_paginate_all_expansions(
        self,
        cql: str,
        expand: str | None = None,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """先分页遍历顶层查询，再递归把各类 expansion 结果补全。"""

        def _traverse_and_update(data: dict | list) -> None:
            if isinstance(data, dict):
                next_url = data.get("_links", {}).get("next")
                if next_url and "results" in data:
                    data["results"].extend(self._paginate_url(next_url, limit=limit))

                for value in data.values():
                    _traverse_and_update(value)
            elif isinstance(data, list):
                for item in data:
                    _traverse_and_update(item)

        for confluence_object in self.paginated_cql_retrieval(cql, expand, limit):
            _traverse_and_update(confluence_object)
            yield confluence_object

    def paginated_cql_user_retrieval(
        self,
        expand: str | None = None,
        limit: int | None = None,
    ) -> Iterator[ConfluenceUser]:
        """`search/user` 端点专门用于抓取用户。

        它与 `content/search` 是不同端点，但分页风格很相似。
        """

        # 这是一个临时兼容方案，因为 Confluence Server/Data Center 当前存在接口缺陷
        # API 有时不会返回全部用户，所以这里允许用覆写列表补齐
        # 等上游修复后再看是否能移除
        if self._confluence_user_profiles_override:
            yield from self._confluence_user_profiles_override

        elif self._is_cloud:
            cql = "type=user"
            url = "rest/api/search/user"
            expand_string = f"&expand={expand}" if expand else ""
            url += f"?cql={cql}{expand_string}"
            for user_result in self._paginate_url(url, limit, force_offset_pagination=True):
                user = user_result["user"]
                yield ConfluenceUser(
                    user_id=user["accountId"],
                    username=None,
                    display_name=user["displayName"],
                    email=user.get("email"),
                    type=user["accountType"],
                )
        else:
            for user in self._paginate_url("rest/api/user/list", limit):
                yield ConfluenceUser(
                    user_id=user["userKey"],
                    username=user["username"],
                    display_name=user["displayName"],
                    email=None,
                    type=user.get("type", "user"),
                )

    def paginated_groups_by_user_retrieval(
        self,
        user_id: str,  # Cloud 下是 accountId，Server 下是 userKey
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """这不是 SQL 风格查询，而是 Confluence 自己的群组查询端点。"""
        user_field = "accountId" if self._is_cloud else "key"
        user_value = user_id
        # Server 使用 userKey（但接口参数名叫 key），Cloud 使用 accountId
        user_query = f"{user_field}={quote(user_value)}"

        url = f"rest/api/user/memberof?{user_query}"
        yield from self._paginate_url(url, limit, force_offset_pagination=True)

    def paginated_groups_retrieval(
        self,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """这不是 SQL 风格查询，而是 Confluence 自己的群组查询端点。"""
        yield from self._paginate_url("rest/api/group", limit)

    def paginated_group_members_retrieval(
        self,
        group_name: str,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """
        This is not an SQL like query.
        It's a confluence specific endpoint that can be used to fetch the members of a group.
        THIS DOESN'T WORK FOR SERVER because it breaks when there is a slash in the group name.
        E.g. neither "test/group" nor "test%2Fgroup" works for confluence.
        """
        group_name = quote(group_name)
        yield from self._paginate_url(f"rest/api/group/{group_name}/member", limit)

    def get_all_space_permissions_server(
        self,
        space_key: str,
    ) -> list[dict[str, Any]]:
        """这是 Confluence Server 专用的方法，用来抓取 space 权限。

        相比直接调用 `get_space_permissions`，这里的日志更可控，
        因为底层返回的是 jsonrpc 响应。

        TODO: 对较新的 Confluence 版本，可以考虑改走这些端点：
        - `/rest/api/space/{spaceKey}/permissions`
        - `/rest/api/space/{spaceKey}/permissions/anonymous`
        """
        url = "rpc/json-rpc/confluenceservice-v2"
        data = {
            "jsonrpc": "2.0",
            "method": "getSpacePermissionSets",
            "id": 7,
            "params": [space_key],
        }
        response = self.post(url, data=data)
        logging.debug(f"jsonrpc response: {response}")
        if not response.get("result"):
            logging.warning(f"No jsonrpc response for space permissions for space {space_key}\nResponse: {response}")

        return response.get("result", [])

    def get_current_user(self, expand: str | None = None) -> Any:
        """补一个第三方客户端里没有的接口：获取当前用户信息。

        参数：
            expand: 可选扩展字段，比如 `status`，可得到 `Active` / `Deactivated`。

        返回：
            当前用户详情。
        """

        from atlassian.errors import ApiPermissionError  # type:ignore

        url = "rest/api/user/current"
        params = {}
        if expand:
            params["expand"] = expand
        try:
            response = self.get(url, params=params)
        except HTTPError as e:
            if e.response.status_code == 403:
                raise ApiPermissionError("The calling user does not have permission", reason=e)
            raise
        return response


def get_user_email_from_username__server(confluence_client: OnyxConfluence, user_name: str) -> str | None:
    global _USER_EMAIL_CACHE
    if _USER_EMAIL_CACHE.get(user_name) is None:
        try:
            response = confluence_client.get_mobile_parameters(user_name)
            email = response.get("email")
        except Exception:
            logging.warning(f"failed to get confluence email for {user_name}")
            # 目前先返回 None 并记一条告警。
            # 这意味着后续每次 group sync 都还会继续重试取邮箱。
            email = None
            # 后续也许可以改成返回一个明确表示失败的字符串，
            # 这样就不用反复重试了
            # email = f"FAILED TO GET CONFLUENCE EMAIL FOR {user_name}"
        _USER_EMAIL_CACHE[user_name] = email
    return _USER_EMAIL_CACHE[user_name]


def _get_user(confluence_client: OnyxConfluence, user_id: str) -> str:
    """根据 account-id 或 userkey 获取 Confluence 用户显示名。

    参数：
        user_id: 用户标识（可能是 account-id，也可能是 userkey）。
        confluence_client: Confluence 客户端。

    返回：
        用户显示名；如果用户已停用或查不到，则返回“Unknown User”。
    """
    global _USER_ID_TO_DISPLAY_NAME_CACHE
    if _USER_ID_TO_DISPLAY_NAME_CACHE.get(user_id) is None:
        try:
            result = confluence_client.get_user_details_by_userkey(user_id)
            found_display_name = result.get("displayName")
        except Exception:
            found_display_name = None

        if not found_display_name:
            try:
                result = confluence_client.get_user_details_by_accountid(user_id)
                found_display_name = result.get("displayName")
            except Exception:
                found_display_name = None

        _USER_ID_TO_DISPLAY_NAME_CACHE[user_id] = found_display_name

    return _USER_ID_TO_DISPLAY_NAME_CACHE.get(user_id) or _USER_NOT_FOUND


def sanitize_attachment_title(title: str) -> str:
    """把附件标题清洗成可安全用于 HTML 属性的形式。"""
    return title.replace("<", "_").replace(">", "_").replace(" ", "_").replace(":", "_")


def extract_text_from_confluence_html(
    confluence_client: OnyxConfluence,
    confluence_object: dict[str, Any],
    fetched_titles: set[str],
) -> str:
    """解析 Confluence HTML 页面，并把其中的用户 ID 替换为真实显示名。

    参数：
        confluence_object: Confluence 返回的页面对象字典。
        confluence_client: Confluence 客户端。
        fetched_titles: 已抓取过的页面标题集合，用来避免递归包含时死循环。

    返回：
        处理并格式化后的页面纯文本。
    """
    body = confluence_object["body"]
    object_html = body.get("storage", body.get("view", {})).get("value")

    soup = bs4.BeautifulSoup(object_html, "html.parser")

    _remove_macro_stylings(soup=soup)

    for user in soup.findAll("ri:user"):
        user_id = user.attrs["ri:account-id"] if "ri:account-id" in user.attrs else user.get("ri:userkey")
        if not user_id:
            logging.warning(f"ri:userkey not found in ri:user element. Found attrs: {user.attrs}")
            continue
        # 补上 @ 前缀，更符合提及语义，也更利于 LLM 理解
        user.replaceWith("@" + _get_user(confluence_client, user_id))

    for html_page_reference in soup.findAll("ac:structured-macro"):
        # 这里只处理 page-within-page 这一类宏
        if html_page_reference.attrs.get("ac:name") != "include":
            continue

        page_data = html_page_reference.find("ri:page")
        if not page_data:
            logging.warning(f"Skipping retrieval of {html_page_reference} because because page data is missing")
            continue

        page_title = page_data.attrs.get("ri:content-title")
        if not page_title:
            # 只处理带标题的页面
            logging.warning(f"Skipping retrieval of {html_page_reference} because it has no title")
            continue

        if page_title in fetched_titles:
            # 防止页面递归包含导致死循环
            logging.debug(f"Skipping {page_title} because it has already been fetched")
            continue

        fetched_titles.add(page_title)

        # 这里包一层 try-except，因为有些被引用页面可能已经不存在了
        try:
            page_query = f"type=page and title='{quote(page_title)}'"

            page_contents: dict[str, Any] | None = None
            # Confluence 要求标题唯一，因此这里理论上最多只会取到一条
            for page in confluence_client.paginated_cql_retrieval(
                cql=page_query,
                expand="body.storage.value",
                limit=1,
            ):
                page_contents = page
                break
        except Exception as e:
            logging.warning(f"Error getting page contents for object {confluence_object}: {e}")
            continue

        if not page_contents:
            continue

        text_from_page = extract_text_from_confluence_html(
            confluence_client=confluence_client,
            confluence_object=page_contents,
            fetched_titles=fetched_titles,
        )

        html_page_reference.replaceWith(text_from_page)

    for html_link_body in soup.findAll("ac:link-body"):
        # 提取页面中内联链接的文字内容，
        # 让它在文档文本里以纯文本形式保留下来
        try:
            text_from_link = html_link_body.text
            html_link_body.replaceWith(f"(LINK TEXT: {text_from_link})")
        except Exception as e:
            logging.warning(f"Error processing ac:link-body: {e}")

    for html_attachment in soup.findAll("ri:attachment"):
        # 提取页面中内联附件的占位文本，
        # 让它在文档文本里以纯文本形式保留下来
        try:
            html_attachment.replaceWith(f"<attachment>{sanitize_attachment_title(html_attachment.attrs['ri:filename'])}</attachment>")  # 后续还会再替换
        except Exception as e:
            logging.warning(f"Error processing ac:attachment: {e}")

    return format_document_soup(soup)


def _remove_macro_stylings(soup: bs4.BeautifulSoup) -> None:
    for macro_root in soup.findAll("ac:structured-macro"):
        if not isinstance(macro_root, bs4.Tag):
            continue

        macro_styling = macro_root.find(name="ac:parameter", attrs={"ac:name": "page"})
        if not macro_styling or not isinstance(macro_styling, bs4.Tag):
            continue

        macro_styling.extract()


def get_page_restrictions(
    confluence_client: OnyxConfluence,
    page_id: str,
    page_restrictions: dict[str, Any],
    ancestors: list[dict[str, Any]],
) -> ExternalAccess | None:
    """获取单个 Confluence 页面访问限制。

    这部分能力依赖企业版实现。

    参数：
        confluence_client: `OnyxConfluence` 客户端实例。
        page_id: 页面 ID。
        page_restrictions: 页面限制信息字典。
        ancestors: 祖先页面及其限制信息。

    返回：
        页面对应的 `ExternalAccess`；如果企业版未启用或没有限制信息，则返回 `None`。
    """
    # 预留企业版实现入口
    """
    ee_get_all_page_restrictions = cast(
        Callable[
            [OnyxConfluence, str, dict[str, Any], list[dict[str, Any]]],
            ExternalAccess | None,
        ],
        fetch_versioned_implementation(
            "onyx.external_permissions.confluence.page_access", "get_page_restrictions"
        ),
    )

    return ee_get_all_page_restrictions(
        confluence_client, page_id, page_restrictions, ancestors
    )"""
    return {}


def get_all_space_permissions(
    confluence_client: OnyxConfluence,
    is_cloud: bool,
) -> dict[str, ExternalAccess]:
    """获取 Confluence 中所有 space 的访问权限。

    这部分能力依赖企业版实现。

    参数：
        confluence_client: `OnyxConfluence` 客户端实例。
        is_cloud: 当前是否为 Confluence Cloud。

    返回：
        `space key -> ExternalAccess` 的映射；如果企业版未启用，则返回空字典。
    """
    """
    # 预留企业版实现入口
    ee_get_all_space_permissions = cast(
        Callable[
            [OnyxConfluence, bool],
            dict[str, ExternalAccess],
        ],
        fetch_versioned_implementation(
            "onyx.external_permissions.confluence.space_access",
            "get_all_space_permissions",
        ),
    )

    return ee_get_all_space_permissions(confluence_client, is_cloud)"""
    return {}


def _make_attachment_link(
    confluence_client: "OnyxConfluence",
    attachment: dict[str, Any],
    parent_content_id: str | None = None,
) -> str | None:
    download_link = ""

    from urllib.parse import urlparse

    netloc = urlparse(confluence_client.url).hostname
    if netloc == "api.atlassian.com" or (netloc and netloc.endswith(".api.atlassian.com")):
        # 如果 `api.atlassian.com` 出现在 confluence_client.url 中：
        # https://developer.atlassian.com/cloud/confluence/rest/v1/api-group-content---attachments/#api-wiki-rest-api-content-id-child-attachment-attachmentid-download-get
        if not parent_content_id:
            logging.warning("parent_content_id is required to download attachments from Confluence Cloud!")
            return None

        download_link = confluence_client.url + f"/rest/api/content/{parent_content_id}/child/attachment/{attachment['id']}/download"
    else:
        download_link = confluence_client.url + attachment["_links"]["download"]

    return download_link


def _process_image_attachment(
    confluence_client: "OnyxConfluence",
    attachment: dict[str, Any],
    raw_bytes: bytes,
    media_type: str,
) -> AttachmentProcessingResult:
    """处理图片附件：仅保存原始内容，不生成摘要。"""
    return AttachmentProcessingResult(text="", file_blob=raw_bytes, file_name=attachment.get("title", "unknown_title"), error=None)


def process_attachment(
    confluence_client: "OnyxConfluence",
    attachment: dict[str, Any],
    parent_content_id: str | None,
    allow_images: bool,
) -> AttachmentProcessingResult:
    """处理一个 Confluence 附件。

    如果是文档，则提取其内容；如果是图片，则保留原始文件供后续分析。
    返回结构化处理结果。
    """
    try:
        # 先从附件元数据里读出媒体类型
        media_type: str = attachment.get("metadata", {}).get("mediaType", "")
        # 校验该附件类型是否允许处理
        if not validate_attachment_filetype(attachment):
            return AttachmentProcessingResult(
                text=None,
                file_blob=None,
                file_name=None,
                error=f"Unsupported file type: {media_type}",
            )

        attachment_link = _make_attachment_link(confluence_client, attachment, parent_content_id)
        if not attachment_link:
            return AttachmentProcessingResult(text=None, file_blob=None, file_name=None, error="Failed to make attachment link")

        attachment_size = attachment["extensions"]["fileSize"]

        if media_type.startswith("image/"):
            if not allow_images:
                return AttachmentProcessingResult(
                    text=None,
                    file_blob=None,
                    file_name=None,
                    error="Image downloading is not enabled",
                )
        else:
            if attachment_size > CONFLUENCE_CONNECTOR_ATTACHMENT_SIZE_THRESHOLD:
                logging.warning(f"Skipping {attachment_link} due to size. size={attachment_size} threshold={CONFLUENCE_CONNECTOR_ATTACHMENT_SIZE_THRESHOLD}")
                return AttachmentProcessingResult(
                    text=None,
                    file_blob=None,
                    file_name=None,
                    error=f"Attachment text too long: {attachment_size} chars",
                )

        logging.info(f"Downloading attachment: title={attachment['title']} length={attachment_size} link={attachment_link}")

        # 下载附件本体
        resp: requests.Response = confluence_client._session.get(attachment_link)
        if resp.status_code != 200:
            logging.warning(f"Failed to fetch {attachment_link} with status code {resp.status_code}")
            return AttachmentProcessingResult(
                text=None,
                file_blob=None,
                file_name=None,
                error=f"Attachment download status code is {resp.status_code}",
            )

        raw_bytes = resp.content
        if not raw_bytes:
            return AttachmentProcessingResult(text=None, file_blob=None, file_name=None, error="attachment.content is None")

        # 处理图片附件
        if media_type.startswith("image/"):
            return _process_image_attachment(confluence_client, attachment, raw_bytes, media_type)

        # 处理文档类附件
        try:
            return AttachmentProcessingResult(text="", file_blob=raw_bytes, file_name=attachment.get("title", "unknown_title"), error=None)
        except Exception as e:
            logging.exception(e)
            return AttachmentProcessingResult(text=None, file_blob=None, file_name=None, error=f"Failed to extract text: {e}")

    except Exception as e:
        return AttachmentProcessingResult(text=None, file_blob=None, file_name=None, error=f"Failed to process attachment: {e}")


def convert_attachment_to_content(
    confluence_client: "OnyxConfluence",
    attachment: dict[str, Any],
    page_id: str,
    allow_images: bool,
) -> tuple[str | None, bytes | bytearray | None] | None:
    """附件处理外观函数。

    它会依次完成：
      1. 校验附件类型；
      2. 提取内容，或把图片保存起来供后续处理；
      3. 返回 `(file_name, file_blob)`；如果应跳过，则返回 `None`。
    """
    media_type = attachment.get("metadata", {}).get("mediaType", "")
    # 先快速过滤掉明确不支持的类型
    if media_type.startswith("video/") or media_type == "application/gliffy+json":
        logging.warning(f"Skipping unsupported attachment type: '{media_type}' for {attachment['title']}")
        return None

    result = process_attachment(confluence_client, attachment, page_id, allow_images)
    if result.error is not None:
        logging.warning(f"Attachment {attachment['title']} encountered error: {result.error}")
        return None

    return result.file_name, result.file_blob


class ConfluenceConnector(
    CheckpointedConnector[ConfluenceCheckpoint],
    SlimConnector,
    SlimConnectorWithPermSync,
    CredentialsConnector,
):
    def __init__(
        self,
        wiki_base: str,
        is_cloud: bool,
        space: str = "",
        page_id: str = "",
        index_recursively: bool = False,
        cql_query: str | None = None,
        batch_size: int = INDEX_BATCH_SIZE,
        continue_on_failure: bool = CONTINUE_ON_CONNECTOR_FAILURE,
        # 如果页面带有该列表中的任一 label，就直接跳过。
        # 这通常用于避免索引特别敏感的页面。
        labels_to_skip: list[str] = CONFLUENCE_CONNECTOR_LABELS_TO_SKIP,
        timezone_offset: float = CONFLUENCE_TIMEZONE_OFFSET,
        time_buffer_seconds: int = CONFLUENCE_SYNC_TIME_BUFFER_SECONDS,
        scoped_token: bool = False,
    ) -> None:
        self.wiki_base = wiki_base
        self.is_cloud = is_cloud
        self.space = space
        self.page_id = page_id
        self.index_recursively = index_recursively
        self.cql_query = cql_query
        self.batch_size = batch_size
        self.labels_to_skip = labels_to_skip
        self.timezone_offset = timezone_offset
        self.time_buffer_seconds = max(0, time_buffer_seconds)
        self.scoped_token = scoped_token
        self._confluence_client: OnyxConfluence | None = None
        self._low_timeout_confluence_client: OnyxConfluence | None = None
        self._fetched_titles: set[str] = set()
        self.allow_images = True
        # 记录文档名，用于检测重名
        self._document_name_counts: dict[str, int] = {}
        self._document_name_paths: dict[str, list[str]] = {}

        # 去掉 wiki_base 末尾多余的斜杠
        self.wiki_base = wiki_base.rstrip("/")
        """
        If nothing is provided, we default to fetching all pages
        Only one or none of the following options should be specified so
            the order shouldn't matter
        However, we use elif to ensure that only of the following is enforced
        """
        base_cql_page_query = "type=page"
        if cql_query:
            base_cql_page_query = cql_query
        elif page_id:
            if index_recursively:
                base_cql_page_query += f" and (ancestor='{page_id}' or id='{page_id}')"
            else:
                base_cql_page_query += f" and id='{page_id}'"
        elif space:
            uri_safe_space = quote(space)
            base_cql_page_query += f" and space='{uri_safe_space}'"

        self.base_cql_page_query = base_cql_page_query

        self.cql_label_filter = ""
        if labels_to_skip:
            labels_to_skip = list(set(labels_to_skip))
            comma_separated_labels = ",".join(f"'{quote(label)}'" for label in labels_to_skip)
            self.cql_label_filter = f" and label not in ({comma_separated_labels})"

        self.timezone: timezone = timezone(offset=timedelta(hours=timezone_offset))
        self.credentials_provider: CredentialsProviderInterface | None = None

        self.probe_kwargs = {
            "max_backoff_retries": 6,
            "max_backoff_seconds": 10,
        }

        self.final_kwargs = {
            "max_backoff_retries": 10,
            "max_backoff_seconds": 60,
        }

        # 兼容保留字段
        self.continue_on_failure = continue_on_failure

    def set_allow_images(self, value: bool) -> None:
        logging.info(f"Setting allow_images to {value}.")
        self.allow_images = value

    def _adjust_start_for_query(self, start: SecondsSinceUnixEpoch | None) -> SecondsSinceUnixEpoch | None:
        if not start or start <= 0:
            return start
        if self.time_buffer_seconds <= 0:
            return start
        return max(0.0, start - self.time_buffer_seconds)

    def _is_newer_than_start(self, doc_time: datetime | None, start: SecondsSinceUnixEpoch | None) -> bool:
        if not start or start <= 0:
            return True
        if doc_time is None:
            return True
        return doc_time.timestamp() > start

    @property
    def confluence_client(self) -> OnyxConfluence:
        if self._confluence_client is None:
            raise ConnectorMissingCredentialError("Confluence")
        return self._confluence_client

    @property
    def low_timeout_confluence_client(self) -> OnyxConfluence:
        if self._low_timeout_confluence_client is None:
            raise ConnectorMissingCredentialError("Confluence")
        return self._low_timeout_confluence_client

    def set_credentials_provider(self, credentials_provider: CredentialsProviderInterface) -> None:
        self.credentials_provider = credentials_provider

        # 如有问题会直接抛异常
        confluence_client = OnyxConfluence(
            is_cloud=self.is_cloud,
            url=self.wiki_base,
            credentials_provider=credentials_provider,
            scoped_token=self.scoped_token,
        )
        confluence_client._probe_connection(**self.probe_kwargs)
        confluence_client._initialize_connection(**self.final_kwargs)

        self._confluence_client = confluence_client

        # 为同步流程额外准备一个低超时的 Confluence 客户端
        low_timeout_confluence_client = OnyxConfluence(
            is_cloud=self.is_cloud,
            url=self.wiki_base,
            credentials_provider=credentials_provider,
            timeout=3,
            scoped_token=self.scoped_token,
        )
        low_timeout_confluence_client._probe_connection(**self.probe_kwargs)
        low_timeout_confluence_client._initialize_connection(**self.final_kwargs)

        self._low_timeout_confluence_client = low_timeout_confluence_client

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError("Use set_credentials_provider with this connector.")

    def _construct_page_cql_query(
        self,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> str:
        """构造用于 Confluence API 的 CQL 查询语句。

        这里返回的只是 CQL 本身，不是最终请求 URL。
        如果要得到完整 URL，请使用 `_build_page_retrieval_url`。
        """
        page_query = self.base_cql_page_query + self.cql_label_filter
        # 追加时间过滤条件
        query_start = self._adjust_start_for_query(start)
        if query_start:
            formatted_start_time = datetime.fromtimestamp(query_start, tz=self.timezone).strftime("%Y-%m-%d %H:%M")
            page_query += f" and lastmodified >= '{formatted_start_time}'"
        if end:
            formatted_end_time = datetime.fromtimestamp(end, tz=self.timezone).strftime("%Y-%m-%d %H:%M")
            page_query += f" and lastmodified <= '{formatted_end_time}'"

        page_query += " order by lastmodified asc"
        return page_query

    def _construct_attachment_query(
        self,
        confluence_page_id: str,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> str:
        attachment_query = f"type=attachment and container='{confluence_page_id}'"
        attachment_query += self.cql_label_filter

        # 追加时间过滤条件，避免刷新时重复处理未变更附件
        query_start = self._adjust_start_for_query(start)
        if query_start:
            formatted_start_time = datetime.fromtimestamp(query_start, tz=self.timezone).strftime("%Y-%m-%d %H:%M")
            attachment_query += f" and lastmodified >= '{formatted_start_time}'"
        if end:
            formatted_end_time = datetime.fromtimestamp(end, tz=self.timezone).strftime("%Y-%m-%d %H:%M")
            attachment_query += f" and lastmodified <= '{formatted_end_time}'"

        attachment_query += " order by lastmodified asc"
        return attachment_query

    def _get_comment_string_for_page_id(self, page_id: str) -> str:
        comment_string = ""
        comment_cql = f"type=comment and container='{page_id}'"
        comment_cql += self.cql_label_filter
        expand = ",".join(_COMMENT_EXPANSION_FIELDS)

        for comment in self.confluence_client.paginated_cql_retrieval(
            cql=comment_cql,
            expand=expand,
        ):
            comment_string += "\nComment:\n"
            comment_string += extract_text_from_confluence_html(
                confluence_client=self.confluence_client,
                confluence_object=comment,
                fetched_titles=set(),
            )
        return comment_string

    def _convert_page_to_document(self, page: dict[str, Any]) -> Document | ConnectorFailure:
        """把 Confluence 页面转换成内部 `Document`。

        页面正文与评论会并入主文档；附件则单独转成附件文档。
        """
        page_id = page_url = ""
        try:
            # 提取页面基础信息
            page_id = page["id"]
            page_title = page["title"]
            logging.info(f"Converting page {page_title} to document")
            page_url = build_confluence_document_id(self.wiki_base, page["_links"]["webui"], self.is_cloud)

            # 为 semantic identifier 构造层级路径
            space_name = page.get("space", {}).get("name", "")

            # 基于祖先页面拼路径
            path_parts = []
            if space_name:
                path_parts.append(space_name)

            # 如果有祖先页面，就追加到路径中
            if "ancestors" in page and page["ancestors"]:
                for ancestor in page["ancestors"]:
                    ancestor_title = ancestor.get("title", "")
                    if ancestor_title:
                        path_parts.append(ancestor_title)

            # 追加当前页面标题
            path_parts.append(page_title)

            # 记录页面名称，便于做重名检测
            full_path = " / ".join(path_parts) if len(path_parts) > 1 else page_title

            # 统计当前页面标题出现次数
            if page_title not in self._document_name_counts:
                self._document_name_counts[page_title] = 0
                self._document_name_paths[page_title] = []
            self._document_name_counts[page_title] += 1
            self._document_name_paths[page_title].append(full_path)

            # 不重名时用简单标题；重名时退化为完整路径
            if self._document_name_counts[page_title] == 1:
                semantic_identifier = page_title
            else:
                semantic_identifier = full_path

            # 提取页面内容
            page_content = extract_text_from_confluence_html(self.confluence_client, page, self._fetched_titles)

            # 为页面正文创建主分段
            sections: list[TextSection | ImageSection] = [TextSection(text=page_content, link=page_url)]

            # 如有评论，则一并处理
            comment_text = self._get_comment_string_for_page_id(page_id)
            if comment_text:
                sections.append(TextSection(text=comment_text, link=f"{page_url}#comments"))
            # 注意：附件不再并入页面主文档，
            # 而是由后续流程作为独立文档索引。

            # 提取 metadata
            metadata = {}
            if "space" in page:
                metadata["space"] = page["space"].get("name", "")

            # 提取 labels
            labels = []
            if "metadata" in page and "labels" in page["metadata"]:
                for label in page["metadata"]["labels"].get("results", []):
                    labels.append(label.get("name", ""))
            if labels:
                metadata["labels"] = labels

            # 提取 owners
            primary_owners = []
            if "version" in page and "by" in page["version"]:
                author = page["version"]["by"]
                display_name = author.get("displayName", "Unknown")
                email = author.get("email", "unknown@domain.invalid")
                primary_owners.append(BasicExpertInfo(display_name=display_name, email=email))

            # 构造最终文档对象
            return Document(
                id=page_url,
                source=DocumentSource.CONFLUENCE,
                semantic_identifier=semantic_identifier,
                extension=".txt",  # Confluence 页面原始格式是 HTML
                blob=page_content.encode("utf-8"),  # 把页面内容编码成字节
                doc_updated_at=datetime_from_string(page["version"]["when"]),
                size_bytes=len(page_content.encode("utf-8")),  # 计算字节大小
                primary_owners=primary_owners if primary_owners else None,
                metadata=metadata if metadata else None,
            )
        except Exception as e:
            logging.error(f"Error converting page {page.get('id', 'unknown')}: {e}")
            if is_atlassian_date_error(e):  # 向上抛出，由外层统一捕获并重试
                raise
            return ConnectorFailure(
                failed_document=DocumentFailure(
                    document_id=page_id,
                    document_link=page_url,
                ),
                failure_message=f"Error converting page {page.get('id', 'unknown')}: {e}",
                exception=e,
            )

    def _fetch_page_attachments(
        self,
        page: dict[str, Any],
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> tuple[list[Document], list[ConnectorFailure]]:
        """抓取页面附件。

        内联附件会在这里被解析；函数返回的文档和失败对象主要对应
        非内联附件，或需要单独索引的页面尾部附件。
        """
        attachment_query = self._construct_attachment_query(page["id"], start, end)
        attachment_failures: list[ConnectorFailure] = []
        attachment_docs: list[Document] = []
        page_url = ""

        for attachment in self.confluence_client.paginated_cql_retrieval(
            cql=attachment_query,
            expand=",".join(_ATTACHMENT_EXPANSION_FIELDS),
        ):
            media_type: str = attachment.get("metadata", {}).get("mediaType", "")
            # TODO(rkuo)：这个判断与 `validate_attachment_filetype`
            # 以及 `convert_attachment_to_content/process_attachment` 中的检查
            # 存在部分重复，但放在这里能避免一次不必要的下载，后续可再收敛重构。
            if not self.allow_images:
                if media_type.startswith("image/"):
                    logging.info(f"Skipping attachment because allow images is False: {attachment['title']}")
                    continue

            if not validate_attachment_filetype(
                attachment,
            ):
                logging.info(f"Skipping attachment because it is not an accepted file type: {attachment['title']}")
                continue

            logging.info(f"Processing attachment: {attachment['title']} attached to page {page['title']}")
            # 附件文档 ID 使用下载 URL，保证身份稳定
            try:
                object_url = build_confluence_document_id(self.wiki_base, attachment["_links"]["download"], self.is_cloud)
            except Exception as e:
                logging.warning(f"Invalid attachment url for id {attachment['id']}, skipping")
                logging.debug(f"Error building attachment url: {e}")
                continue
            try:
                response = convert_attachment_to_content(
                    confluence_client=self.confluence_client,
                    attachment=attachment,
                    page_id=page["id"],
                    allow_images=self.allow_images,
                )
                if response is None:
                    continue

                file_storage_name, file_blob = response

                if not file_blob:
                    logging.info("Skipping attachment because it is no blob fetched")
                    continue

                # 构造附件专属 metadata
                attachment_metadata: dict[str, str | list[str]] = {}
                if "space" in attachment:
                    attachment_metadata["space"] = attachment["space"].get("name", "")
                labels: list[str] = []
                if "metadata" in attachment and "labels" in attachment["metadata"]:
                    for label in attachment["metadata"]["labels"].get("results", []):
                        labels.append(label.get("name", ""))
                if labels:
                    attachment_metadata["labels"] = labels
                page_url = page_url or build_confluence_document_id(self.wiki_base, page["_links"]["webui"], self.is_cloud)
                attachment_metadata["parent_page_id"] = page_url
                attachment_id = build_confluence_document_id(self.wiki_base, attachment["_links"]["webui"], self.is_cloud)

                # 结合 space 和页面上下文构造 semantic identifier
                attachment_title = attachment.get("title", object_url)
                space_name = page.get("space", {}).get("name", "")
                page_title = page.get("title", "")

                # 构造层级名称：Space / Page / Attachment
                attachment_path_parts = []
                if space_name:
                    attachment_path_parts.append(space_name)
                if page_title:
                    attachment_path_parts.append(page_title)
                attachment_path_parts.append(attachment_title)

                full_attachment_path = " / ".join(attachment_path_parts) if len(attachment_path_parts) > 1 else attachment_title

                # 记录附件名，便于做重名检测
                if attachment_title not in self._document_name_counts:
                    self._document_name_counts[attachment_title] = 0
                    self._document_name_paths[attachment_title] = []
                self._document_name_counts[attachment_title] += 1
                self._document_name_paths[attachment_title].append(full_attachment_path)

                # 不重名时用简单名称；重名时退化为完整路径
                if self._document_name_counts[attachment_title] == 1:
                    attachment_semantic_identifier = attachment_title
                else:
                    attachment_semantic_identifier = full_attachment_path

                primary_owners: list[BasicExpertInfo] | None = None
                if "version" in attachment and "by" in attachment["version"]:
                    author = attachment["version"]["by"]
                    display_name = author.get("displayName", "Unknown")
                    email = author.get("email", "unknown@domain.invalid")
                    primary_owners = [BasicExpertInfo(display_name=display_name, email=email)]

                extension = Path(attachment.get("title", "")).suffix or ".unknown"

                attachment_doc = Document(
                    id=attachment_id,
                    # sections=sections,
                    source=DocumentSource.CONFLUENCE,
                    semantic_identifier=attachment_semantic_identifier,
                    extension=extension,
                    blob=file_blob,
                    size_bytes=len(file_blob),
                    metadata=attachment_metadata,
                    doc_updated_at=(datetime_from_string(attachment["version"]["when"]) if attachment.get("version") and attachment["version"].get("when") else None),
                    primary_owners=primary_owners,
                )
                if self._is_newer_than_start(attachment_doc.doc_updated_at, start):
                    attachment_docs.append(attachment_doc)
            except Exception as e:
                logging.error(
                    f"Failed to extract/summarize attachment {attachment['title']}",
                    exc_info=e,
                )
                if is_atlassian_date_error(e):
                    # 向上抛出，由外层统一捕获并重试
                    raise
                attachment_failures.append(
                    ConnectorFailure(
                        failed_document=DocumentFailure(
                            document_id=object_url,
                            document_link=object_url,
                        ),
                        failure_message=f"Failed to extract/summarize attachment {attachment['title']} for doc {object_url}",
                        exception=e,
                    )
                )

        return attachment_docs, attachment_failures

    def _fetch_document_batches(
        self,
        checkpoint: ConfluenceCheckpoint,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> CheckpointOutput[ConfluenceCheckpoint]:
        """按批次产出文档。

        对每个页面：
         - 先把页面正文/评论转成主文档；
         - 再抓附件；
         - 每个附件会尝试转换成可索引内容，成功后产出独立附件文档。
        """
        checkpoint = copy.deepcopy(checkpoint)

        # 当 last_updated 为 0，或当前是 Confluence Server 时，使用 `start`
        start_ts = start
        page_query_url = checkpoint.next_page_url or self._build_page_retrieval_url(start_ts, end, self.batch_size)
        logging.debug(f"page_query_url: {page_query_url}")

        # Server 记录下一页 start；Cloud 记录下一页 cursor/URL
        def store_next_page_url(next_page_url: str) -> None:
            checkpoint.next_page_url = next_page_url

        for page in self.confluence_client.paginated_page_retrieval(
            cql_url=page_query_url,
            limit=self.batch_size,
            next_page_callback=store_next_page_url,
        ):
            # 根据页面构造文档
            doc_or_failure = self._convert_page_to_document(page)

            if isinstance(doc_or_failure, ConnectorFailure):
                yield doc_or_failure
                continue

            # 产出已完成的页面文档（或失败对象）
            if self._is_newer_than_start(doc_or_failure.doc_updated_at, start):
                yield doc_or_failure

            # 再抓取该页面下的附件
            attachment_docs, attachment_failures = self._fetch_page_attachments(page, start, end)
            # 产出附件文档
            yield from attachment_docs
            # yield from attachment_failures

            # 一旦完成整页处理，就返回 checkpoint 供下轮续跑
            if checkpoint.next_page_url and checkpoint.next_page_url != page_query_url:
                return checkpoint

        checkpoint.has_more = False
        return checkpoint

    def _build_page_retrieval_url(
        self,
        start: SecondsSinceUnixEpoch | None,
        end: SecondsSinceUnixEpoch | None,
        limit: int,
    ) -> str:
        """构造抓取页面时使用的完整 Confluence URL。

        这个 URL 可直接传给 `_paginate_url` 或 `paginated_page_retrieval`。
        """
        page_query = self._construct_page_cql_query(start, end)
        cql_url = self.confluence_client.build_cql_url(page_query, expand=",".join(_PAGE_EXPANSION_FIELDS))
        logging.info(f"[Confluence Connector] Building CQL URL {cql_url}")
        return update_param_in_path(cql_url, "limit", str(limit))

    @override
    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: ConfluenceCheckpoint,
    ) -> CheckpointOutput[ConfluenceCheckpoint]:
        end += ONE_DAY  # 兼容时区边界带来的异常情况
        try:
            return self._fetch_document_batches(checkpoint, start, end)
        except Exception as e:
            if is_atlassian_date_error(e) and start is not None:
                logging.warning(
                    "Confluence says we provided an invalid 'updated' field. This may indicate"
                    "a real issue, but can also appear during edge cases like daylight"
                    f"savings time changes. Retrying with a 1 hour offset. Error: {e}"
                )
                return self._fetch_document_batches(checkpoint, start - ONE_HOUR, end)
            raise

    @override
    def build_dummy_checkpoint(self) -> ConfluenceCheckpoint:
        return ConfluenceCheckpoint(has_more=True, next_page_url=None)

    @override
    def validate_checkpoint_json(self, checkpoint_json: str) -> ConfluenceCheckpoint:
        return ConfluenceCheckpoint.model_validate_json(checkpoint_json)

    @override
    def retrieve_all_slim_docs(
        self,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
        callback: IndexingHeartbeatInterface | None = None,
    ) -> GenerateSlimDocumentOutput:
        return self._retrieve_all_slim_docs(
            start=start,
            end=end,
            callback=callback,
            include_permissions=False,
        )

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: IndexingHeartbeatInterface | None = None,
    ) -> GenerateSlimDocumentOutput:
        """返回轻量文档（ID + 最少权限信息）。

        这里不会抓正文内容，主要用于增量权限同步。
        """
        return self._retrieve_all_slim_docs(
            callback=callback,
            include_permissions=True,
        )

    def _retrieve_all_slim_docs(
        self,
        callback: IndexingHeartbeatInterface | None = None,
        include_permissions: bool = True,
    ) -> GenerateSlimDocumentOutput:
        doc_metadata_list: list[SlimDocument] = []
        restrictions_expand = ",".join(_RESTRICTIONS_EXPANSION_FIELDS)

        space_level_access_info: dict[str, ExternalAccess] = {}
        if include_permissions:
            space_level_access_info = get_all_space_permissions(self.confluence_client, self.is_cloud)

        def get_external_access(doc_id: str, restrictions: dict[str, Any], ancestors: list[dict[str, Any]]) -> ExternalAccess | None:
            return get_page_restrictions(self.confluence_client, doc_id, restrictions, ancestors) or space_level_access_info.get(page_space_key)

        # 查询页面
        page_query = self.base_cql_page_query + self.cql_label_filter
        for page in self.confluence_client.cql_paginate_all_expansions(
            cql=page_query,
            expand=restrictions_expand,
            limit=_SLIM_DOC_BATCH_SIZE,
        ):
            page_id = page["id"]
            page_restrictions = page.get("restrictions") or {}
            page_space_key = page.get("space", {}).get("key")
            page_ancestors = page.get("ancestors", [])

            page_id = build_confluence_document_id(self.wiki_base, page["_links"]["webui"], self.is_cloud)
            doc_metadata_list.append(
                SlimDocument(
                    id=page_id,
                    external_access=(get_external_access(page_id, page_restrictions, page_ancestors) if include_permissions else None),
                )
            )

            # 查询每个页面下的附件
            attachment_query = self._construct_attachment_query(page["id"])
            for attachment in self.confluence_client.cql_paginate_all_expansions(
                cql=attachment_query,
                expand=restrictions_expand,
                limit=_SLIM_DOC_BATCH_SIZE,
            ):
                # 如果跳过图片，这里权限同步阶段也会一起跳过图片
                attachment["metadata"].get("mediaType", "")
                if not validate_attachment_filetype(
                    attachment,
                ):
                    continue

                attachment_restrictions = attachment.get("restrictions", {})
                if not attachment_restrictions:
                    attachment_restrictions = page_restrictions or {}

                attachment_space_key = attachment.get("space", {}).get("key")
                if not attachment_space_key:
                    attachment_space_key = page_space_key

                attachment_id = build_confluence_document_id(
                    self.wiki_base,
                    attachment["_links"]["webui"],
                    self.is_cloud,
                )
                doc_metadata_list.append(
                    SlimDocument(
                        id=attachment_id,
                        external_access=(get_external_access(attachment_id, attachment_restrictions, []) if include_permissions else None),
                    )
                )

            if len(doc_metadata_list) > _SLIM_DOC_BATCH_SIZE:
                yield doc_metadata_list[:_SLIM_DOC_BATCH_SIZE]
                doc_metadata_list = doc_metadata_list[_SLIM_DOC_BATCH_SIZE:]

                if callback and callback.should_stop():
                    raise RuntimeError("retrieve_all_slim_docs_perm_sync: Stop signal detected")
                if callback:
                    callback.progress("retrieve_all_slim_docs_perm_sync", 1)

        yield doc_metadata_list

    def validate_connector_settings(self) -> None:
        try:
            spaces = self.low_timeout_confluence_client.get_all_spaces(limit=1)
        except HTTPError as e:
            status_code = e.response.status_code if e.response else None
            if status_code == 401:
                raise CredentialExpiredError("Invalid or expired Confluence credentials (HTTP 401).")
            elif status_code == 403:
                raise InsufficientPermissionsError("Insufficient permissions to access Confluence resources (HTTP 403).")
            raise UnexpectedValidationError(f"Unexpected Confluence error (status={status_code}): {e}")
        except Exception as e:
            raise UnexpectedValidationError(f"Unexpected error while validating Confluence settings: {e}")

        if self.space:
            try:
                self.low_timeout_confluence_client.get_space(self.space)
            except ApiError as e:
                raise ConnectorValidationError("Invalid Confluence space key provided") from e

        if not spaces or not spaces.get("results"):
            raise ConnectorValidationError("No Confluence spaces found. Either your credentials lack permissions, or there truly are no spaces in this Confluence instance.")


if __name__ == "__main__":
    import os

    # 基础 URL
    wiki_base = os.environ["CONFLUENCE_URL"]

    # 鉴权信息
    username = os.environ["CONFLUENCE_USERNAME"]
    access_token = os.environ["CONFLUENCE_ACCESS_TOKEN"]
    is_cloud = os.environ["CONFLUENCE_IS_CLOUD"].lower() == "true"

    # space / page 参数
    space = os.environ["CONFLUENCE_SPACE_KEY"]
    # page_id = os.environ["CONFLUENCE_PAGE_ID"]

    confluence_connector = ConfluenceConnector(
        wiki_base=wiki_base,
        space=space,
        is_cloud=is_cloud,
        # page_id=page_id,
    )

    credentials_provider = StaticCredentialsProvider(
        None,
        DocumentSource.CONFLUENCE,
        {
            "confluence_username": username,
            "confluence_access_token": access_token,
        },
    )
    confluence_connector.set_credentials_provider(credentials_provider)

    start = 0.0
    end = datetime.now().timestamp()

    # 拉取所有 `SlimDocuments`
    for slim_doc in confluence_connector.retrieve_all_slim_docs_perm_sync():
        print(slim_doc)

    # 拉取所有 `Documents`
    for doc in load_all_docs_from_checkpoint_connector(
        connector=confluence_connector,
        start=start,
        end=end,
    ):
        print(doc)
