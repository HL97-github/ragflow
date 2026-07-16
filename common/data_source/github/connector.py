"""
================================================================================
GitHub 连接器。
================================================================================

【这个文件是干什么的？】
  - 对接 GitHub API，抓取仓库里的 Pull Request 和 Issue，并转换成内部 `Document`。

【在项目中的角色】
  - 它是 GitHub 数据源的核心实现，负责鉴权、分页、限流重试、增量抓取和断点续传。

【几个初学者需要知道的概念】
  - PR / Issue：GitHub 中常见的协作对象，这里都会被当作文档索引。
- Offset Pagination：传统按页码翻页。
- Cursor Pagination：某些大数据集场景下 GitHub 会要求改用游标翻页。
- Checkpoint：记录当前仓库、阶段、页码、游标等状态，便于任务中断后继续。

【谁调用它？】
  - 一般由连接器运行器、索引任务、权限同步流程调用。
================================================================================
"""

import copy
import logging
from collections.abc import Callable
from collections.abc import Generator
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from enum import Enum
from typing import Any
from typing import cast

from github import Github, Auth
from github import RateLimitExceededException
from github import Repository
from github.GithubException import GithubException
from github.Issue import Issue
from github.NamedUser import NamedUser
from github.PaginatedList import PaginatedList
from github.PullRequest import PullRequest
from pydantic import BaseModel
from typing_extensions import override
from common.data_source.utils import sanitize_filename
from common.data_source.config import DocumentSource, GITHUB_CONNECTOR_BASE_URL
from common.data_source.exceptions import (
    ConnectorMissingCredentialError,
    ConnectorValidationError,
    CredentialExpiredError,
    InsufficientPermissionsError,
    UnexpectedValidationError,
)
from common.data_source.interfaces import (
    CheckpointedConnectorWithPermSyncGH,
    CheckpointOutput,
    CheckpointOutputWrapper,
)
from common.data_source.models import (
    ConnectorCheckpoint,
    ConnectorFailure,
    Document,
    DocumentFailure,
    ExternalAccess,
    GenerateSlimDocumentOutput,
    SecondsSinceUnixEpoch,
    SlimDocument,
)
from common.data_source.connector_runner import ConnectorRunner
from .models import SerializedRepository
from .rate_limit_utils import sleep_after_rate_limit_exception
from .utils import deserialize_repository
from .utils import get_external_access_permission

ITEMS_PER_PAGE = 100
CURSOR_LOG_FREQUENCY = 50

_MAX_NUM_RATE_LIMIT_RETRIES = 5

ONE_DAY = timedelta(days=1)
SLIM_BATCH_SIZE = 100
# 以下注释记录的是分页/重试场景的覆盖思路
# X（从起点开始）标准运行，不回退到基于 cursor 的分页
# X（从起点开始）标准运行报错，回退到基于 cursor 的分页
#  X 在一页中间报错
#  X 无报错，跑到完成
# X（从 checkpoint 开始）标准运行，不回退到基于 cursor 的分页
# X（从 checkpoint 开始）从基于 cursor 的分页继续
#  - 重试
#  - 不重试

# 调试这段逻辑时，重点关注：
# 返回时的 checkpoint 状态
# checkpoint 是否持续推进（避免死循环）


class DocMetadata(BaseModel):
    repo: str


def get_nextUrl_key(pag_list: PaginatedList[PullRequest | Issue]) -> str:
    if "_PaginatedList__nextUrl" in pag_list.__dict__:
        return "_PaginatedList__nextUrl"
    for key in pag_list.__dict__:
        if "__nextUrl" in key:
            return key
    for key in pag_list.__dict__:
        if "nextUrl" in key:
            return key
    return ""


def get_nextUrl(pag_list: PaginatedList[PullRequest | Issue], nextUrl_key: str) -> str | None:
    return getattr(pag_list, nextUrl_key) if nextUrl_key else None


def set_nextUrl(pag_list: PaginatedList[PullRequest | Issue], nextUrl_key: str, nextUrl: str) -> None:
    if nextUrl_key:
        setattr(pag_list, nextUrl_key, nextUrl)
    elif nextUrl:
        raise ValueError("Next URL key not found: " + str(pag_list.__dict__))


def _paginate_until_error(
    git_objs: Callable[[], PaginatedList[PullRequest | Issue]],
    cursor_url: str | None,
    prev_num_objs: int,
    cursor_url_callback: Callable[[str | None, int], None],
    retrying: bool = False,
) -> Generator[PullRequest | Issue, None, None]:
    num_objs = prev_num_objs
    pag_list = git_objs()
    nextUrl_key = get_nextUrl_key(pag_list)
    if cursor_url:
        set_nextUrl(pag_list, nextUrl_key, cursor_url)
    elif retrying:
        # 如果是在重试，我们希望跳过之前调用里已经拿到的对象。
        # 但遗憾的是，这会重新取回恢复点之前的所有页面，
        # 因此这种路径最好不要频繁触发。
        logging.warning("Retrying from a previous cursor-based pagination call. This will retrieve all pages before the one we are resuming from, which may take a while and consume many API calls.")
        pag_list = cast(PaginatedList[PullRequest | Issue], pag_list[prev_num_objs:])
        num_objs = 0

    try:
        # 这个 for 循环负责处理基于 cursor 的分页
        for issue_or_pr in pag_list:
            num_objs += 1
            yield issue_or_pr
            # 用于把当前 cursor URL 写入 checkpoint；
            # 该值会在遍历 pag_list 的过程中持续更新。
            cursor_url_callback(get_nextUrl(pag_list, nextUrl_key), num_objs)

            if num_objs % CURSOR_LOG_FREQUENCY == 0:
                logging.info(f"Retrieved {num_objs} objects with current cursor url: {get_nextUrl(pag_list, nextUrl_key)}")

    except Exception as e:
        logging.exception(f"Error during cursor-based pagination: {e}")
        if num_objs - prev_num_objs > 0:
            raise

        if get_nextUrl(pag_list, nextUrl_key) is not None and not retrying:
            logging.info("Assuming that this error is due to cursor expiration because no objects were retrieved. Retrying from the first page.")
            yield from _paginate_until_error(git_objs, None, prev_num_objs, cursor_url_callback, retrying=True)
            return

        # 如果没有 cursor URL，或这是重试后仍失败，就直接抛错
        raise


def _get_batch_rate_limited(
    # 这里传入 callable，是为了让 git_objs 每次都生成一个全新的
    # PaginatedList，避免在 offset 分页执行到一半后，
    # 回退到 cursor 分页时继续复用同一个对象。
    git_objs: Callable[[], PaginatedList],
    page_num: int,
    cursor_url: str | None,
    prev_num_objs: int,
    cursor_url_callback: Callable[[str | None, int], None],
    github_client: Github,
    attempt_num: int = 0,
) -> Generator[PullRequest | Issue, None, None]:
    if attempt_num > _MAX_NUM_RATE_LIMIT_RETRIES:
        raise RuntimeError("Re-tried fetching batch too many times. Something is going wrong with fetching objects from Github")
    try:
        if cursor_url:
            # 只要这里有值，说明当前是在恢复之前的 cursor 分页调用
            yield from _paginate_until_error(git_objs, cursor_url, prev_num_objs, cursor_url_callback)
            return
        objs = list(git_objs().get_page(page_num))
        # 在这里先把数据全部取出来，避免后续懒加载
        # 这样如果触发限流异常，也能在这里被统一捕获
        for obj in objs:
            if hasattr(obj, "raw_data"):
                getattr(obj, "raw_data")
        yield from objs
    except RateLimitExceededException:
        sleep_after_rate_limit_exception(github_client)
        yield from _get_batch_rate_limited(
            git_objs,
            page_num,
            cursor_url,
            prev_num_objs,
            cursor_url_callback,
            github_client,
            attempt_num + 1,
        )
    except GithubException as e:
        if not (e.status == 422 and ("cursor" in (e.message or "") or "cursor" in (e.data or {}).get("message", ""))):
            raise
        # 回退到基于 cursor 的分页策略
        # 这通常发生在“大数据集”场景，但公开文档里几乎没有明确说明。
        # 典型报错如下：
        # "Pagination with the page parameter is not supported for large datasets,
        # please use cursor based pagination (after/before)"
        yield from _paginate_until_error(git_objs, cursor_url, prev_num_objs, cursor_url_callback)


def _get_userinfo(user: NamedUser) -> dict[str, str]:
    def _safe_get(attr_name: str) -> str | None:
        try:
            return cast(str | None, getattr(user, attr_name))
        except GithubException:
            logging.debug(f"Error getting {attr_name} for user")
            return None

    return {
        k: v
        for k, v in {
            "login": _safe_get("login"),
            "name": _safe_get("name"),
            "email": _safe_get("email"),
        }.items()
        if v is not None
    }


def _convert_pr_to_document(pull_request: PullRequest, repo_external_access: ExternalAccess | None) -> Document:
    repo_name = pull_request.base.repo.full_name if pull_request.base else ""
    doc_metadata = DocMetadata(repo=repo_name)
    file_content_byte = pull_request.body.encode("utf-8") if pull_request.body else b""
    name = sanitize_filename(pull_request.title, "md")

    return Document(
        id=pull_request.html_url,
        blob=file_content_byte,
        source=DocumentSource.GITHUB,
        external_access=repo_external_access,
        semantic_identifier=f"{pull_request.number}:{name}",
        # updated_at 虽然表示 UTC 时间，但对象本身不带时区信息；
        # 这里显式补上 UTC，避免索引逻辑因本地时区差异误判时间戳。
        doc_updated_at=(pull_request.updated_at.replace(tzinfo=timezone.utc) if pull_request.updated_at else None),
        extension=".md",
        # 这些 metadata 会被权限同步流程复用
        size_bytes=len(file_content_byte) if file_content_byte else 0,
        primary_owners=[],
        doc_metadata=doc_metadata.model_dump(),
        metadata={
            k: [str(vi) for vi in v] if isinstance(v, list) else str(v)
            for k, v in {
                "object_type": "PullRequest",
                "id": pull_request.number,
                "merged": pull_request.merged,
                "state": pull_request.state,
                "user": _get_userinfo(pull_request.user) if pull_request.user else None,
                "assignees": [_get_userinfo(assignee) for assignee in pull_request.assignees],
                "repo": (pull_request.base.repo.full_name if pull_request.base else None),
                "num_commits": str(pull_request.commits),
                "num_files_changed": str(pull_request.changed_files),
                "labels": [label.name for label in pull_request.labels],
                "created_at": (pull_request.created_at.replace(tzinfo=timezone.utc) if pull_request.created_at else None),
                "updated_at": (pull_request.updated_at.replace(tzinfo=timezone.utc) if pull_request.updated_at else None),
                "closed_at": (pull_request.closed_at.replace(tzinfo=timezone.utc) if pull_request.closed_at else None),
                "merged_at": (pull_request.merged_at.replace(tzinfo=timezone.utc) if pull_request.merged_at else None),
                "merged_by": (_get_userinfo(pull_request.merged_by) if pull_request.merged_by else None),
            }.items()
            if v is not None
        },
    )


def _fetch_issue_comments(issue: Issue) -> str:
    comments = issue.get_comments()
    return "\nComment: ".join(comment.body for comment in comments)


def _convert_issue_to_document(issue: Issue, repo_external_access: ExternalAccess | None) -> Document:
    repo_name = issue.repository.full_name if issue.repository else ""
    doc_metadata = DocMetadata(repo=repo_name)
    file_content_byte = issue.body.encode("utf-8") if issue.body else b""
    name = sanitize_filename(issue.title, "md")

    return Document(
        id=issue.html_url,
        blob=file_content_byte,
        source=DocumentSource.GITHUB,
        extension=".md",
        external_access=repo_external_access,
        semantic_identifier=f"{issue.number}:{name}",
        # updated_at 表示 UTC 时间，但原对象不带时区信息
        doc_updated_at=issue.updated_at.replace(tzinfo=timezone.utc),
        # 这些 metadata 会被权限同步流程复用
        doc_metadata=doc_metadata.model_dump(),
        size_bytes=len(file_content_byte) if file_content_byte else 0,
        primary_owners=[_get_userinfo(issue.user) if issue.user else None],
        metadata={
            k: [str(vi) for vi in v] if isinstance(v, list) else str(v)
            for k, v in {
                "object_type": "Issue",
                "id": issue.number,
                "state": issue.state,
                "user": _get_userinfo(issue.user) if issue.user else None,
                "assignees": [_get_userinfo(assignee) for assignee in issue.assignees],
                "repo": issue.repository.full_name if issue.repository else None,
                "labels": [label.name for label in issue.labels],
                "created_at": (issue.created_at.replace(tzinfo=timezone.utc) if issue.created_at else None),
                "updated_at": (issue.updated_at.replace(tzinfo=timezone.utc) if issue.updated_at else None),
                "closed_at": (issue.closed_at.replace(tzinfo=timezone.utc) if issue.closed_at else None),
                "closed_by": (_get_userinfo(issue.closed_by) if issue.closed_by else None),
            }.items()
            if v is not None
        },
    )


class GithubConnectorStage(Enum):
    START = "start"
    PRS = "prs"
    ISSUES = "issues"


class GithubConnectorCheckpoint(ConnectorCheckpoint):
    stage: GithubConnectorStage
    curr_page: int

    cached_repo_ids: list[int] | None = None
    cached_repo: SerializedRepository | None = None

    # 用于回退到 cursor 分页策略时保存状态
    num_retrieved: int
    cursor_url: str | None = None

    def reset(self) -> None:
        """把当前页、已取数量和游标 URL 重置为初始状态。"""
        self.curr_page = 0
        self.num_retrieved = 0
        self.cursor_url = None


def make_cursor_url_callback(
    checkpoint: GithubConnectorCheckpoint,
) -> Callable[[str | None, int], None]:
    def cursor_url_callback(cursor_url: str | None, num_objs: int) -> None:
        # 这里保留旧的 cursor URL，方便后续逻辑判断当前是否走了游标分页回退路径
        # 并据此决定后续如何推进 checkpoint
        if cursor_url:
            checkpoint.cursor_url = cursor_url
        checkpoint.num_retrieved = num_objs

    return cursor_url_callback


class GithubConnector(CheckpointedConnectorWithPermSyncGH[GithubConnectorCheckpoint]):
    def __init__(
        self,
        repo_owner: str,
        repositories: str | None = None,
        state_filter: str = "all",
        include_prs: bool = True,
        include_issues: bool = False,
    ) -> None:
        self.repo_owner = repo_owner
        self.repositories = repositories
        self.state_filter = state_filter
        self.include_prs = include_prs
        self.include_issues = include_issues
        self.github_client: Github | None = None

    def load_credentials(self, credentials: dict[str, Any]) -> dict[str, Any] | None:
        # GitHub 默认每页 30 条，这里显式提升到最多 100 条
        token = credentials["github_access_token"]
        auth = Auth.Token(token)

        if GITHUB_CONNECTOR_BASE_URL:
            self.github_client = Github(
                auth=auth,
                base_url=GITHUB_CONNECTOR_BASE_URL,
                per_page=ITEMS_PER_PAGE,
            )
        else:
            self.github_client = Github(
                auth=auth,
                per_page=ITEMS_PER_PAGE,
            )

        return None

    def get_github_repo(self, github_client: Github, attempt_num: int = 0) -> Repository.Repository:
        if attempt_num > _MAX_NUM_RATE_LIMIT_RETRIES:
            raise RuntimeError("Re-tried fetching repo too many times. Something is going wrong with fetching objects from Github")

        try:
            return github_client.get_repo(f"{self.repo_owner}/{self.repositories}")
        except RateLimitExceededException:
            sleep_after_rate_limit_exception(github_client)
            return self.get_github_repo(github_client, attempt_num + 1)

    def get_github_repos(self, github_client: Github, attempt_num: int = 0) -> list[Repository.Repository]:
        """根据逗号分隔的仓库名字符串获取指定仓库。"""
        if attempt_num > _MAX_NUM_RATE_LIMIT_RETRIES:
            raise RuntimeError("Re-tried fetching repos too many times. Something is going wrong with fetching objects from Github")

        try:
            repos = []
            # 按逗号拆分仓库名，并去掉两侧空白
            repo_names = [name.strip() for name in (cast(str, self.repositories)).split(",")]

            for repo_name in repo_names:
                if repo_name:  # 跳过空字符串
                    try:
                        repo = github_client.get_repo(f"{self.repo_owner}/{repo_name}")
                        repos.append(repo)
                    except GithubException as e:
                        logging.warning(f"Could not fetch repo {self.repo_owner}/{repo_name}: {e}")

            return repos
        except RateLimitExceededException:
            sleep_after_rate_limit_exception(github_client)
            return self.get_github_repos(github_client, attempt_num + 1)

    def get_all_repos(self, github_client: Github, attempt_num: int = 0) -> list[Repository.Repository]:
        if attempt_num > _MAX_NUM_RATE_LIMIT_RETRIES:
            raise RuntimeError("Re-tried fetching repos too many times. Something is going wrong with fetching objects from Github")

        try:
            # 优先按组织来解析 owner
            try:
                org = github_client.get_organization(self.repo_owner)
                return list(org.get_repos())

            except GithubException:
                # 如果不是组织，再按普通用户处理
                user = github_client.get_user(self.repo_owner)
                return list(user.get_repos())
        except RateLimitExceededException:
            sleep_after_rate_limit_exception(github_client)
            return self.get_all_repos(github_client, attempt_num + 1)

    def _pull_requests_func(self, repo: Repository.Repository) -> Callable[[], PaginatedList[PullRequest]]:
        return lambda: repo.get_pulls(state=self.state_filter, sort="updated", direction="desc")

    def _issues_func(self, repo: Repository.Repository) -> Callable[[], PaginatedList[Issue]]:
        return lambda: repo.get_issues(state=self.state_filter, sort="updated", direction="desc")

    def _fetch_from_github(
        self,
        checkpoint: GithubConnectorCheckpoint,
        start: datetime | None = None,
        end: datetime | None = None,
        include_permissions: bool = False,
    ) -> Generator[Document | ConnectorFailure, None, GithubConnectorCheckpoint]:
        if self.github_client is None:
            raise ConnectorMissingCredentialError("GitHub")

        checkpoint = copy.deepcopy(checkpoint)

        # 连接器首次运行时，先拉取仓库列表并写入 checkpoint
        if checkpoint.cached_repo_ids is None:
            repos = []
            if self.repositories:
                if "," in self.repositories:
                    # 显式指定了多个仓库
                    repos = self.get_github_repos(self.github_client)
                else:
                    # 只指定了一个仓库
                    repos = [self.get_github_repo(self.github_client)]
            else:
                # 未指定仓库时，遍历 owner 下全部仓库
                repos = self.get_all_repos(self.github_client)
            if not repos:
                checkpoint.has_more = False
                return checkpoint

            curr_repo = repos.pop()
            checkpoint.cached_repo_ids = [repo.id for repo in repos]
            checkpoint.cached_repo = SerializedRepository(
                id=curr_repo.id,
                headers=curr_repo.raw_headers,
                raw_data=curr_repo.raw_data,
            )
            checkpoint.stage = GithubConnectorStage.PRS
            checkpoint.curr_page = 0
            # 先把仓库 ID 列表写入 checkpoint
            return checkpoint

        if checkpoint.cached_repo is None:
            raise ValueError("No repo saved in checkpoint")

        # 从 checkpoint 里反序列化出当前仓库对象
        repo = deserialize_repository(checkpoint.cached_repo, self.github_client)

        cursor_url_callback = make_cursor_url_callback(checkpoint)
        repo_external_access: ExternalAccess | None = None
        if include_permissions:
            repo_external_access = get_external_access_permission(repo, self.github_client)
        if self.include_prs and checkpoint.stage == GithubConnectorStage.PRS:
            logging.info(f"Fetching PRs for repo: {repo.name}")

            pr_batch = _get_batch_rate_limited(
                self._pull_requests_func(repo),
                checkpoint.curr_page,
                checkpoint.cursor_url,
                checkpoint.num_retrieved,
                cursor_url_callback,
                self.github_client,
            )
            checkpoint.curr_page += 1  # 注意：cursor 回退路径下不会真正使用它
            done_with_prs = False
            num_prs = 0
            pr = None
            for pr in pr_batch:
                num_prs += 1
                # 因为结果按更新时间倒序，所以一旦早于起点，就可以停止处理 issue
                if start is not None and pr.updated_at and pr.updated_at.replace(tzinfo=timezone.utc) <= start:
                    done_with_prs = True
                    break
                # 跳过晚于结束时间的 issue
                if end is not None and pr.updated_at and pr.updated_at.replace(tzinfo=timezone.utc) > end:
                    continue
                try:
                    yield _convert_pr_to_document(cast(PullRequest, pr), repo_external_access)
                except Exception as e:
                    error_msg = f"Error converting PR to document: {e}"
                    logging.exception(error_msg)
                    yield ConnectorFailure(
                        failed_document=DocumentFailure(document_id=str(pr.id), document_link=pr.html_url),
                        failure_message=error_msg,
                        exception=e,
                    )
                    continue

            # 如果这里 checkpoint 里带有 cursor_url，说明前面走过游标分页回退路径
            # 该回退路径会尽量把这类大数据集完整拿完
            # 因此保留 cursor_url 也意味着当前 PR 阶段已经处理完成
            # 但必须在重置 checkpoint 之后再返回，否则可能进入死循环

            # 当前页如果拿到了 PR，且看起来后面还有数据，则先返回 checkpoint 以便下次续跑
            # 在普通页码分页模式下，如果没有时间约束，空页通常意味着已经取完
            # 因此这里用是否空页作为结束信号之一
            used_cursor = checkpoint.cursor_url is not None
            if num_prs > 0 and not done_with_prs and not used_cursor:
                return checkpoint

            # 如果已经越过起始时间，或者 issue 取完，就切到下一个仓库
            # 
            checkpoint.stage = GithubConnectorStage.ISSUES
            checkpoint.reset()

            if used_cursor:
                # 先把切换阶段后的 checkpoint 保存下来，下次从 issue 阶段继续
                return checkpoint

        checkpoint.stage = GithubConnectorStage.ISSUES

        if self.include_issues and checkpoint.stage == GithubConnectorStage.ISSUES:
            logging.info(f"Fetching issues for repo: {repo.name}")

            issue_batch = list(
                _get_batch_rate_limited(
                    self._issues_func(repo),
                    checkpoint.curr_page,
                    checkpoint.cursor_url,
                    checkpoint.num_retrieved,
                    cursor_url_callback,
                    self.github_client,
                )
            )
            checkpoint.curr_page += 1
            done_with_issues = False
            num_issues = 0
            for issue in issue_batch:
                num_issues += 1
                issue = cast(Issue, issue)
                # 因为结果按更新时间倒序，所以一旦早于起点，就可以停止处理 issue
                if start is not None and issue.updated_at.replace(tzinfo=timezone.utc) <= start:
                    done_with_issues = True
                    break
                # 跳过晚于结束时间的 issue
                if end is not None and issue.updated_at.replace(tzinfo=timezone.utc) > end:
                    continue

                if issue.pull_request is not None:
                    # 这里跳过作为 PR 镜像出现的 issue，避免重复处理
                    continue

                try:
                    yield _convert_issue_to_document(issue, repo_external_access)
                except Exception as e:
                    error_msg = f"Error converting issue to document: {e}"
                    logging.exception(error_msg)
                    yield ConnectorFailure(
                        failed_document=DocumentFailure(
                            document_id=str(issue.id),
                            document_link=issue.html_url,
                        ),
                        failure_message=error_msg,
                        exception=e,
                    )
                    continue

            # 当前页如果拿到了 issue 且还没取完，就先返回 checkpoint
            # 如果走的是游标分页回退路径，则不要在这里返回，以免循环不前
            if num_issues > 0 and not done_with_issues and not checkpoint.cursor_url:
                return checkpoint

            # 如果已经越过起始时间，或者 issue 取完，就切到下一个仓库
            # 
            checkpoint.stage = GithubConnectorStage.PRS
            checkpoint.reset()

        checkpoint.has_more = len(checkpoint.cached_repo_ids) > 0
        if checkpoint.cached_repo_ids:
            next_id = checkpoint.cached_repo_ids.pop()
            next_repo = self.github_client.get_repo(next_id)
            checkpoint.cached_repo = SerializedRepository(
                id=next_id,
                headers=next_repo.raw_headers,
                raw_data=next_repo.raw_data,
            )
            checkpoint.stage = GithubConnectorStage.PRS
            checkpoint.reset()

        if checkpoint.cached_repo_ids:
            logging.info(f"{len(checkpoint.cached_repo_ids)} checkpoint repos remaining (IDs: {checkpoint.cached_repo_ids})")
        else:
            logging.info("There are no more checkpoint repos left.")

        return checkpoint

    def _load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: GithubConnectorCheckpoint,
        include_permissions: bool = False,
    ) -> CheckpointOutput[GithubConnectorCheckpoint]:
        start_datetime = datetime.fromtimestamp(start, tz=timezone.utc)
        # 为了时区边界更稳妥，这里把结束时间向后放一天
        end_datetime = datetime.fromtimestamp(end, tz=timezone.utc) + ONE_DAY

        # 这里曾考虑把起始时间回拨 3 小时，避免 GitHub 侧延迟导致漏数
        # 可能与 GitHub 后台处理延迟有关
        # 如果不做缓冲，部分未再次更新的对象可能在轮询中被跳过
        # adjusted_start_datetime = start_datetime - timedelta(hours=3)

        adjusted_start_datetime = start_datetime

        epoch = datetime.fromtimestamp(0, tz=timezone.utc)
        if adjusted_start_datetime < epoch:
            adjusted_start_datetime = epoch

        return self._fetch_from_github(
            checkpoint,
            start=adjusted_start_datetime,
            end=end_datetime,
            include_permissions=include_permissions,
        )

    @override
    def load_from_checkpoint(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: GithubConnectorCheckpoint,
    ) -> CheckpointOutput[GithubConnectorCheckpoint]:
        return self._load_from_checkpoint(start, end, checkpoint, include_permissions=False)

    @override
    def load_from_checkpoint_with_perm_sync(
        self,
        start: SecondsSinceUnixEpoch,
        end: SecondsSinceUnixEpoch,
        checkpoint: GithubConnectorCheckpoint,
    ) -> CheckpointOutput[GithubConnectorCheckpoint]:
        return self._load_from_checkpoint(start, end, checkpoint, include_permissions=True)

    def validate_connector_settings(self) -> None:
        if self.github_client is None:
            raise ConnectorMissingCredentialError("GitHub credentials not loaded.")

        if not self.repo_owner:
            raise ConnectorValidationError("Invalid connector settings: 'repo_owner' must be provided.")

        try:
            if self.repositories:
                if "," in self.repositories:
                    # 显式指定了多个仓库
                    repo_names = [name.strip() for name in self.repositories.split(",")]
                    if not repo_names:
                        raise ConnectorValidationError("Invalid connector settings: No valid repository names provided.")

                    # 至少确认有一个仓库存在且可访问
                    valid_repos = False
                    validation_errors = []

                    for repo_name in repo_names:
                        if not repo_name:
                            continue

                        try:
                            test_repo = self.github_client.get_repo(f"{self.repo_owner}/{repo_name}")
                            logging.info(f"Successfully accessed repository: {self.repo_owner}/{repo_name}")
                            test_repo.get_contents("")
                            valid_repos = True
                            # 只要有一个仓库可用，就可以继续
                            break
                        except GithubException as e:
                            validation_errors.append(f"Repository '{repo_name}': {e.data.get('message', str(e))}")

                    if not valid_repos:
                        error_msg = "None of the specified repositories could be accessed: "
                        error_msg += ", ".join(validation_errors)
                        raise ConnectorValidationError(error_msg)
                else:
                    # 只指定了一个仓库
                    test_repo = self.github_client.get_repo(f"{self.repo_owner}/{self.repositories}")
                    test_repo.get_contents("")
            else:
                # 优先按组织来解析 owner
                try:
                    org = self.github_client.get_organization(self.repo_owner)
                    total_count = org.get_repos().totalCount
                    if total_count == 0:
                        raise ConnectorValidationError(f"Found no repos for organization: {self.repo_owner}. Does the credential have the right scopes?")
                except GithubException as e:
                    # 检查是否缺少 SSO 授权
                    MISSING_SSO_ERROR_MESSAGE = "You must grant your Personal Access token access to this organization".lower()
                    if MISSING_SSO_ERROR_MESSAGE in str(e).lower():
                        SSO_GUIDE_LINK = (
                            "https://docs.github.com/en/enterprise-cloud@latest/authentication/"
                            "authenticating-with-saml-single-sign-on/"
                            "authorizing-a-personal-access-token-for-use-with-saml-single-sign-on"
                        )
                        raise ConnectorValidationError(
                            f"Your GitHub token is missing authorization to access the `{self.repo_owner}` organization. Please follow the guide to authorize your token: {SSO_GUIDE_LINK}"
                        )
                    # 如果不是组织，再按普通用户处理
                    user = self.github_client.get_user(self.repo_owner)

                    # 检查是否至少能访问到一个仓库
                    total_count = user.get_repos().totalCount
                    if total_count == 0:
                        raise ConnectorValidationError(f"Found no repos for user: {self.repo_owner}. Does the credential have the right scopes?")

        except RateLimitExceededException:
            raise UnexpectedValidationError("Validation failed due to GitHub rate-limits being exceeded. Please try again later.")

        except GithubException as e:
            if e.status == 401:
                raise CredentialExpiredError("GitHub credential appears to be invalid or expired (HTTP 401).")
            elif e.status == 403:
                raise InsufficientPermissionsError("Your GitHub token does not have sufficient permissions for this repository (HTTP 403).")
            elif e.status == 404:
                if self.repositories:
                    if "," in self.repositories:
                        raise ConnectorValidationError(f"None of the specified GitHub repositories could be found for owner: {self.repo_owner}")
                    else:
                        raise ConnectorValidationError(f"GitHub repository not found with name: {self.repo_owner}/{self.repositories}")
                else:
                    raise ConnectorValidationError(f"GitHub user or organization not found: {self.repo_owner}")
            else:
                raise ConnectorValidationError(f"Unexpected GitHub error (status={e.status}): {e.data}")

        except Exception as exc:
            raise Exception(f"Unexpected error during GitHub settings validation: {exc}")

    def validate_checkpoint_json(self, checkpoint_json: str) -> GithubConnectorCheckpoint:
        return GithubConnectorCheckpoint.model_validate_json(checkpoint_json)

    def retrieve_slim_document(
        self,
        start: SecondsSinceUnixEpoch | None = None,
        end: SecondsSinceUnixEpoch | None = None,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        start_value = 0.0 if start is None else start
        end_value = datetime.now(timezone.utc).timestamp() if end is None else end
        checkpoint = self.build_dummy_checkpoint()
        slim_batch: list[SlimDocument] = []

        while checkpoint.has_more:
            wrapper = CheckpointOutputWrapper[GithubConnectorCheckpoint]()
            for document, failure, next_checkpoint in wrapper(self.load_from_checkpoint(start_value, end_value, checkpoint)):
                if failure is not None:
                    logging.warning(
                        "GitHub connector failure during slim retrieval: %s",
                        getattr(failure, "failure_message", failure),
                    )
                    continue

                if document is not None:
                    slim_batch.append(SlimDocument(id=document.id))
                    if len(slim_batch) >= SLIM_BATCH_SIZE:
                        yield slim_batch
                        slim_batch = []
                        if callback:
                            callback.progress("github_slim_document", 1)

                if next_checkpoint is not None:
                    checkpoint = next_checkpoint

        if slim_batch:
            yield slim_batch

    def retrieve_all_slim_docs_perm_sync(
        self,
        callback: Any = None,
    ) -> GenerateSlimDocumentOutput:
        yield from self.retrieve_slim_document(callback=callback)

    def build_dummy_checkpoint(self) -> GithubConnectorCheckpoint:
        return GithubConnectorCheckpoint(stage=GithubConnectorStage.PRS, curr_page=0, has_more=True, num_retrieved=0)


if __name__ == "__main__":
    # 初始化连接器
    connector = GithubConnector(
        repo_owner="EvoAgentX",
        repositories="EvoAgentX",
        include_issues=True,
        include_prs=False,
    )
    connector.load_credentials({"github_access_token": "<Your_GitHub_Access_Token>"})

    if connector.github_client:
        get_external_access_permission(
            connector.get_github_repos(connector.github_client).pop(),
            connector.github_client,
        )

    # 构造从 epoch 到当前时间的范围
    end_time = datetime.now(timezone.utc)
    start_time = datetime.fromtimestamp(0, tz=timezone.utc)
    time_range = (start_time, end_time)

    # 用 batch size=10 初始化 runner
    runner: ConnectorRunner[GithubConnectorCheckpoint] = ConnectorRunner(connector, batch_size=10, include_permissions=False, time_range=time_range)

    # 获取初始 checkpoint
    checkpoint = connector.build_dummy_checkpoint()

    # 运行连接器
    while checkpoint.has_more:
        for doc_batch, failure, next_checkpoint in runner.run(checkpoint):
            if doc_batch:
                print(f"Retrieved batch of {len(doc_batch)} documents")
                for doc in doc_batch:
                    print(f"Document: {doc.semantic_identifier}")
            if failure:
                print(f"Failure: {failure.failure_message}")
            if next_checkpoint:
                checkpoint = next_checkpoint
