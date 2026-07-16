"""
================================================================================
Bitbucket Cloud 拉取请求连接器。
================================================================================

【这个文件是干什么的？】
  - 定义 Bitbucket Cloud 连接器，把仓库中的 Pull Request 抓取并转换成内部 `Document`。

【在项目中的角色】
  - 它属于 `common.data_source` 接入层，负责把外部代码托管系统的数据整理成统一索引输入。

【几个初学者需要知道的概念】
  - Connector：把外部系统数据转成项目内部文档模型的适配器。
  - Checkpoint：断点续传状态，记录已经处理到哪个仓库、哪一页。
  - Incremental Sync：按 `updated_on` 时间窗口只抓增量 PR。
  - SlimDocument：只保留文档 ID 的轻量对象，常用于权限同步或清理。

【谁调用它？】
  - 通常由连接器运行器、索引任务或数据源同步流程调用。
================================================================================
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from collections.abc import Iterator
from datetime import datetime
from datetime import timezone
from typing import Any
from typing import TYPE_CHECKING

from typing_extensions import override

from common.data_source.config import INDEX_BATCH_SIZE
from common.data_source.config import DocumentSource
from common.data_source.config import REQUEST_TIMEOUT_SECONDS
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    CredentialExpiredError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from common.data_source.interfaces import CheckpointedConnector
from common.data_source.interfaces import CheckpointOutput
from common.data_source.interfaces import IndexingHeartbeatInterface
from common.data_source.interfaces import SecondsSinceUnixEpoch
from common.data_source.interfaces import SlimConnectorWithPermSync
from common.data_source.models import ConnectorCheckpoint
from common.data_source.models import ConnectorFailure
from common.data_source.models import DocumentFailure
from common.data_source.models import SlimDocument
from common.data_source.bitbucket.utils import (
    build_auth_client,
    list_repositories,
    map_pr_to_document,
    paginate,
    PR_LIST_RESPONSE_FIELDS,
    SLIM_PR_LIST_RESPONSE_FIELDS,
)

if TYPE_CHECKING:
    import httpx


class BitbucketConnectorCheckpoint(ConnectorCheckpoint):
    """Bitbucket PR 断点状态。

    字段说明：
        repos_queue: 已经展开好的仓库 slug 列表。
        current_repo_index: 当前正在处理的仓库下标。
        next_url: 当前仓库内继续翻页时要使用的 Bitbucket `next` 链接。
    """

    repos_queue: list[str] = []
    current_repo_index: int = 0
    next_url: str | None = None


class BitbucketConnector(
    CheckpointedConnector[BitbucketConnectorCheckpoint],
    SlimConnectorWithPermSync,
):
    """Bitbucket Cloud 连接器，用来索引 Pull Request。

    对接系统：
    - Bitbucket Cloud。

    拉取的数据：
    - 仓库中的 PR，包含标题、正文、状态、作者、时间等元数据。

    鉴权方式：
    - 使用邮箱 + API Token。

    增量 / checkpoint：
    - 通过 `updated_on` 时间窗口做增量。
    - 通过仓库队列、当前仓库位置和分页 `next_url` 记录断点。

    参数：
        workspace: Bitbucket workspace 标识。
        repositories: 逗号分隔的仓库 slug 列表。
        projects: 逗号分隔的项目 key 列表，会展开为项目下所有仓库。
        batch_size: 每批最多产出的文档数量。
    """

    def __init__(
        self,
        workspace: str,
        repositories: str | None = None,
        projects: str | None = None,
        batch_size: int = INDEX_BATCH_SIZE,
    ) -> None:
        self.workspace = workspace
        self._repositories = [s.strip() for s in repositories.split(",") if s.strip()] if repositories else None
        self._projects: list[str] | None = [s.strip() for s in projects.split(",") if s.strip()] if projects else None
        self.batch_size = batch_size
        self.email: str | None = None
        self.api_token: str | None = None

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        """加载基于 API Token 的凭证。

        期望传入的字典包含：`bitbucket_email`、`bitbucket_api_token`。
        """
        self.email = credentials.get("bitbucket_email")
        self.api_token = credentials.get("bitbucket_api_token")
        if not self.email or not self.api_token:
            raise ConnectorMissingCredentialError("Bitbucket")
        return None

    def _client(self) -> httpx.Client:
        """构造带鉴权信息的 HTTP 客户端；如果缺少凭证则抛错。"""
        if not self.email or not self.api_token:
            raise ConnectorMissingCredentialError("Bitbucket")
        return build_auth_client(self.email, self.api_token)

    def _iter_pull_requests_for_repo(
        self,
        client: httpx.Client,
        repo_slug: str,
        params: dict[str, Any] | None = None,
        start_url: str | None = None,
        on_page: Callable[[str | None], None] | None = None,
    ) -> Iterator[dict[str, Any]]:
        base = f"https://api.bitbucket.org/2.0/repositories/{self.workspace}/{repo_slug}/pullrequests"
        yield from paginate(
            client,
            base,
            params,
            start_url=start_url,
            on_page=on_page,
        )

    def _build_params(
        self,
        fields: str = PR_LIST_RESPONSE_FIELDS,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
    ) -> dict[str, Any]:
        """构造 Bitbucket 拉取参数。

        总是包含 OPEN、MERGED、DECLINED 三种状态。
        如果同时提供 `start` 和 `end`，则增加一个 `updated_on` 时间窗口过滤。
        """

        def _iso(ts: SecondsSinceUnixEpoch) -> str:
            return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()

        def _tc_epoch(
            lower_epoch: SecondsSinceUnixEpoch | None,
            upper_epoch: SecondsSinceUnixEpoch | None,
        ) -> str | None:
            if lower_epoch is not None and upper_epoch is not None:
                lower_iso = _iso(lower_epoch)
                upper_iso = _iso(upper_epoch)
                return f'(updated_on > "{lower_iso}" AND updated_on <= "{upper_iso}")'
            return None

        params: dict[str, Any] = {"fields": fields, "pagelen": 50}
        time_clause = _tc_epoch(start, end)
        q = '(state = "OPEN" OR state = "MERGED" OR state = "DECLINED")'
        if time_clause:
            q = f"{q} AND {time_clause}"
        params["q"] = q
        return params

    def _iter_target_repositories(self, client: httpx.Client) -> Iterator[str]:
        """按配置产出要处理的仓库 slug。

        优先级：
        - 显式 `repositories` 列表
        - `projects` 列表（展开项目下全部仓库）
        - 整个 workspace 的全部仓库
        """
        if self._repositories:
            for slug in self._repositories:
                yield slug
            return
        if self._projects:
            for project_key in self._projects:
                for repo in list_repositories(client, self.workspace, project_key):
                    slug_val = repo.get("slug")
                    if isinstance(slug_val, str) and slug_val:
                        yield slug_val
            return
        for repo in list_repositories(client, self.workspace, None):
            slug_val = repo.get("slug")
            if isinstance(slug_val, str) and slug_val:
                yield slug_val

    @override
    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: BitbucketConnectorCheckpoint,
    ) -> CheckpointOutput[BitbucketConnectorCheckpoint]:
        """在给定时间窗口内，按仓库和分页可断点地抓取 PR。

        这个生成器会产出 `Document`；如果某条 PR 转换失败，则产出 `ConnectorFailure`。
        最终返回更新后的 checkpoint，用来记录当前仓库位置和下一页 URL。
        """
        new_checkpoint = copy.deepcopy(checkpoint)

        with self._client() as client:
            # 首次运行时先把目标仓库列表展开并缓存下来
            if not new_checkpoint.repos_queue:
                # 保留显式配置时的结果；同时通过去重排序保证顺序稳定
                repos_list = list(self._iter_target_repositories(client))
                new_checkpoint.repos_queue = sorted(set(repos_list))
                new_checkpoint.current_repo_index = 0
                new_checkpoint.next_url = None

            repos = new_checkpoint.repos_queue
            if not repos or new_checkpoint.current_repo_index >= len(repos):
                new_checkpoint.has_more = False
                return new_checkpoint

            repo_slug = repos[new_checkpoint.current_repo_index]

            first_page_params = self._build_params(
                fields=PR_LIST_RESPONSE_FIELDS,
                start=start,
                end=end,
            )

            def _on_page(next_url: str | None) -> None:
                new_checkpoint.next_url = next_url

            for pr in self._iter_pull_requests_for_repo(
                client,
                repo_slug,
                params=first_page_params,
                start_url=new_checkpoint.next_url,
                on_page=_on_page,
            ):
                try:
                    document = map_pr_to_document(pr, self.workspace, repo_slug)
                    yield document
                except Exception as e:
                    pr_id = pr.get("id")
                    pr_link = f"https://bitbucket.org/{self.workspace}/{repo_slug}/pull-requests/{pr_id}" if pr_id is not None else None
                    yield ConnectorFailure(
                        failed_document=DocumentFailure(
                            document_id=(
                                f"{DocumentSource.BITBUCKET.value}:{self.workspace}:{repo_slug}:pr:{pr_id}"
                                if pr_id is not None
                                else f"{DocumentSource.BITBUCKET.value}:{self.workspace}:{repo_slug}:pr:unknown"
                            ),
                            document_link=pr_link,
                        ),
                        failure_message=f"Failed to process Bitbucket PR: {e}",
                        exception=e,
                    )

            # 当前仓库处理完后推进到下一个仓库，并更新 has_more
            new_checkpoint.current_repo_index += 1
            new_checkpoint.next_url = None
            new_checkpoint.has_more = new_checkpoint.current_repo_index < len(repos)

        return new_checkpoint

    @override
    def build_dummy_checkpoint(self) -> BitbucketConnectorCheckpoint:
        """创建初始 checkpoint，表示后续还有数据要处理。"""
        return BitbucketConnectorCheckpoint(has_more=True)

    @override
    def validate_checkpoint_json(self, checkpoint_json: str) -> BitbucketConnectorCheckpoint:
        """校验并从 JSON 反序列化 checkpoint。"""
        return BitbucketConnectorCheckpoint.model_validate_json(checkpoint_json)

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: IndexingHeartbeatInterface | None = None,
    ) -> Iterator[list[SlimDocument]]:
        """只返回当前所有 PR 的文档 ID。"""
        batch: list[SlimDocument] = []
        params = self._build_params(fields=SLIM_PR_LIST_RESPONSE_FIELDS)
        with self._client() as client:
            for slug in self._iter_target_repositories(client):
                for pr in self._iter_pull_requests_for_repo(client, slug, params=params):
                    pr_id = pr["id"]
                    doc_id = f"{DocumentSource.BITBUCKET.value}:{self.workspace}:{slug}:pr:{pr_id}"
                    batch.append(SlimDocument(id=doc_id))
                    if len(batch) >= self.batch_size:
                        yield batch
                        batch = []
                        if callback:
                            if callback.should_stop():
                                # 注意：这里目前并不是真正做权限同步，而是用于裁剪失效文档
                                raise RuntimeError("bitbucket_pr_sync: Stop signal detected")
                            callback.progress("bitbucket_pr_sync", len(batch))
        if batch:
            yield batch

    def validate_connector_settings(self) -> None:
        """通过轻量级接口探测 Bitbucket 凭证和 workspace 访问能力。

        可能抛出：
            CredentialExpiredError: 返回 HTTP 401 时。
            InsufficientPermissionsError: 返回 HTTP 403 时。
            UnexpectedValidationError: 其他异常情况。
        """
        try:
            with self._client() as client:
                url = f"https://api.bitbucket.org/2.0/repositories/{self.workspace}"
                resp = client.get(
                    url,
                    params={"pagelen": 1, "fields": "pagelen"},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                if resp.status_code == 401:
                    raise CredentialExpiredError("Invalid or expired Bitbucket credentials (HTTP 401).")
                if resp.status_code == 403:
                    raise InsufficientPermissionsError("Insufficient permissions to access Bitbucket workspace (HTTP 403).")
                if resp.status_code < 200 or resp.status_code >= 300:
                    raise UnexpectedValidationError(f"Unexpected Bitbucket error (status={resp.status_code}).")
        except Exception as e:
            # 网络错误或其他未预期错误统一收敛到验证异常
            if isinstance(
                e,
                (
                    CredentialExpiredError,
                    InsufficientPermissionsError,
                    UnexpectedValidationError,
                    ConnectorMissingCredentialError,
                ),
            ):
                raise
            raise UnexpectedValidationError(f"Unexpected error while validating Bitbucket settings: {e}")


if __name__ == "__main__":
    bitbucket = BitbucketConnector(workspace="<YOUR_WORKSPACE>")

    bitbucket.load_credentials(
        {
            "bitbucket_email": "<YOUR_EMAIL>",
            "bitbucket_api_token": "<YOUR_API_TOKEN>",
        }
    )

    bitbucket.validate_connector_settings()
    print("Credentials validated successfully.")

    start_time = datetime.fromtimestamp(0, tz=timezone.utc)
    end_time = datetime.now(timezone.utc)

    for doc_batch in bitbucket.retrieve_all_slim_docs_perm_sync():
        for doc in doc_batch:
            print(doc)

    bitbucket_checkpoint = bitbucket.build_dummy_checkpoint()

    while bitbucket_checkpoint.has_more:
        gen = bitbucket.load_from_checkpoint(
            start=start_time.timestamp(),
            end=end_time.timestamp(),
            checkpoint=bitbucket_checkpoint,
        )

        while True:
            try:
                doc = next(gen)
                print(doc)
            except StopIteration as e:
                bitbucket_checkpoint = e.value
                break
