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
文件提交历史接口
================================================================================

【这个文件是干什么的？】
  这个模块为工作区文件、数据集页面等对象提供提交历史查询与提交创建接口，
  包括提交列表、差异、文件内容、提交树和未提交变更等能力。

【在项目中的角色】
  - 统一注册多种实体前缀下的 commit 路由。
  - 负责把实体 ID 解析为底层 `folder_id`。
  - 让文件提交服务可以被工作区、数据集等不同场景复用。

【几个初学者需要知道的概念】
  - `folder_id`：底层提交记录归属的目录或逻辑容器 ID。
  - artifact commit：数据集页面编辑生成的提交记录。
  - resolver：把上层实体 ID 映射成底层 `folder_id` 的函数。

【谁调用它？】
  - 前端的工作区文件历史界面。
  - 数据集页面编辑器和版本历史查看功能。
================================================================================
"""


import logging
from functools import wraps
from quart import request
from api.apps import login_required, current_user
from api.utils.api_utils import get_json_result, get_data_error_result, get_request_json, server_error_response, validate_request
from api.db.services.file_commit_service import FileCommitService
from api.db.services.knowledgebase_service import KnowledgebaseService

logger = logging.getLogger(__name__)

_ENTITY_RESOLVERS = {}

# 计数器：给动态生成的路由函数附加唯一后缀，避免 Quart Blueprint 端点名冲突。
_route_suffix = [0]


def _register_resolver(entity_type):
    """注册某类实体到 `folder_id` 的解析器。

    被装饰函数接收 `entity_id`，需要返回对应的 `folder_id`；如果该实体没有
    对应目录，则返回 `None`。
    """

    def decorator(func):
        """构造装饰器函数。"""
        _ENTITY_RESOLVERS[entity_type] = func

        @wraps(func)
        def wrapper(entity_id):
            """执行包装后的函数调用。"""
            return func(entity_id)

        return wrapper

    return decorator


def _resolve_folder_id(entity_type, entity_id):
    """把实体（如数据集、记忆、技能）解析成底层 `folder_id`。"""
    resolver = _ENTITY_RESOLVERS.get(entity_type)
    if resolver is None:
        return None
    return resolver(entity_id)


@_register_resolver("datasets")
def _resolve_dataset_folder(dataset_id):
    """把数据集作用域解析到 artifact 页面提交所在的逻辑目录。

    现在 `/datasets/<dataset_id>/commits` 提供的是 artifact 页面历史，而不是
    工作区文件提交。artifact 提交通过
    `FileCommitService.record_page_edit` 写入，并约定 `folder_id = kb_id`，
    所以这里直接返回数据集 ID 即可。

    同一个知识库的工作区文件提交仍然通过 `/workspace/*` 或 `/folders/*`
    查询。两类提交共存在 `file_commit` 体系里，但不会混到同一个 `folder_id`
    下面。

    这里还会做一次轻量存在性检查；如果数据集不存在，返回 `None`，让上层
    `_resolve` 在真正查询前就拒绝请求。
    """
    success, _kb = KnowledgebaseService.get_by_id(dataset_id)
    if not success:
        return None
    return dataset_id


# 路由注册辅助函数。


def _register_commit_routes(prefix, param_name, resolver_type=None):
    """为指定 URL 前缀批量注册一组提交历史接口。

    Args:
        prefix: 路由前缀，例如 `/folders/<folder_id>`。
        param_name: URL 参数名，例如 `folder_id`、`dataset_id`。
        resolver_type: 如果提供，会先把 `param_name` 解析成 `folder_id`。
    """
    # 为本次注册生成唯一后缀，防止 Blueprint 端点名冲突。
    _route_suffix[0] += 1
    _n = _route_suffix[0]

    def _resolve(entity_id):
        """解析相关数据。"""
        if resolver_type is None:
            return entity_id  # 这里本身就是 folder_id
        folder_id = _resolve_folder_id(resolver_type, entity_id)
        if folder_id is None:
            raise ValueError(f"Could not resolve {resolver_type} '{entity_id}' to a folder")
        return folder_id

    # 创建提交。
    @manager.route(f"{prefix}/commits", methods=["POST"], endpoint=f"create_commit_{_n}")  # noqa: F821
    @login_required
    @validate_request("message", "files")
    async def create_commit(entity_id):
        """创建commit。"""
        folder_id = _resolve(entity_id)
        req = await get_request_json()
        try:
            commit = FileCommitService.create_commit(
                folder_id=folder_id,
                author_id=current_user.id,
                message=req["message"],
                file_changes=req["files"],
            )
            return get_json_result(
                data={
                    "id": commit.id,
                    "folder_id": commit.folder_id,
                    "parent_id": commit.parent_id,
                    "message": commit.message,
                    "author_id": commit.author_id,
                    "file_count": commit.file_count,
                    "tree_state": commit.tree_state,
                    "create_time": commit.create_time,
                }
            )
        except Exception as e:
            return server_error_response(e)

    # 列出提交。
    # 支持可选的 `?slug=<page_type>/<name>` 过滤，用于查看单个 artifact 页面历史。
    # 传了 slug 时走 `list_page_commits`；否则返回整个 folder 的提交列表。
    @manager.route(f"{prefix}/commits", methods=["GET"], endpoint=f"list_commits_{_n}")  # noqa: F821
    @login_required
    async def list_commits(entity_id):
        """列出commits。"""
        folder_id = _resolve(entity_id)
        try:
            page = int(request.args.get("page", 1))
            page_size = int(request.args.get("page_size", 15))
            order_by = request.args.get("order_by", "create_time")
            desc = request.args.get("desc", "true").lower() != "false"
            slug = request.args.get("slug") or ""

            if slug:
                total, items = FileCommitService.list_page_commits(
                    tenant_id="",  # scoped implicitly via folder_id == kb_id
                    kb_id=folder_id,
                    slug=slug,
                    page=page,
                    page_size=page_size,
                )
                return get_json_result(
                    data={
                        "total": total,
                        "page": page,
                        "page_size": page_size,
                        "commits": items,
                    }
                )

            commits, total = FileCommitService.list_commits(folder_id, page, page_size, order_by, desc)
            return get_json_result(
                data={
                    "total": total,
                    "page": page,
                    "page_size": page_size,
                    "commits": [
                        {
                            "id": c.id,
                            "folder_id": c.folder_id,
                            "parent_id": c.parent_id,
                            "message": c.message,
                            "author_id": c.author_id,
                            "file_count": c.file_count,
                            "create_time": c.create_time,
                            # Artifact-commit extension — null for workspace commits.
                            "title": getattr(c, "title", None),
                            "comments": getattr(c, "comments", None),
                        }
                        for c in commits
                    ],
                }
            )
        except Exception as e:
            return server_error_response(e)

    # 获取单个提交详情。
    # 对 artifact 提交（folder_id == kb_id），额外走 `get_page_commit_detail`
    # 以便从 blob 存储中解析 `content_after`，并返回旧 artifacts 接口使用的扁平结构。
    @manager.route(f"{prefix}/commits/<commit_id>", methods=["GET"], endpoint=f"get_commit_{_n}")  # noqa: F821
    @login_required
    async def get_commit(entity_id, commit_id):
        """获取commit。"""
        folder_id = _resolve(entity_id)
        try:
            commit = FileCommitService.get_commit(commit_id)
            if not commit:
                return get_data_error_result("Commit not found")
            if commit.folder_id != folder_id:
                return get_data_error_result("Commit not found in workspace")

            # artifact 提交会带非空 `title`，用它来判断是否返回增强详情结构。
            if getattr(commit, "title", None):
                detail = FileCommitService.get_page_commit_detail(
                    tenant_id="",
                    kb_id=folder_id,
                    commit_id=commit_id,
                )
                if detail is None:
                    return get_data_error_result("Commit not found")
                return get_json_result(data=detail)

            items = FileCommitService.list_commit_files(commit_id)
            return get_json_result(
                data={
                    "id": commit.id,
                    "folder_id": commit.folder_id,
                    "parent_id": commit.parent_id,
                    "message": commit.message,
                    "author_id": commit.author_id,
                    "file_count": commit.file_count,
                    "create_time": commit.create_time,
                    "files": [
                        {
                            "file_id": item.file_id,
                            "operation": item.operation,
                            "old_hash": item.old_hash,
                            "new_hash": item.new_hash,
                            "old_name": item.old_name,
                            "new_name": item.new_name,
                        }
                        for item in items
                    ],
                }
            )
        except Exception as e:
            return server_error_response(e)

    # 列出某个提交里的文件项。
    @manager.route(f"{prefix}/commits/<commit_id>/files", methods=["GET"], endpoint=f"list_commit_files_{_n}")  # noqa: F821
    @login_required
    async def list_commit_files(entity_id, commit_id):
        """列出commit文件列表。"""
        folder_id = _resolve(entity_id)
        try:
            commit = FileCommitService.get_commit(commit_id)
            if not commit:
                return get_data_error_result("Commit not found")
            if commit.folder_id != folder_id:
                return get_data_error_result("Commit not found in workspace")
            items = FileCommitService.list_commit_files(commit_id)
            return get_json_result(
                data=[
                    {
                        "id": item.id,
                        "file_id": item.file_id,
                        "operation": item.operation,
                        "old_hash": item.old_hash,
                        "new_hash": item.new_hash,
                        "old_location": item.old_location,
                        "new_location": item.new_location,
                        "old_name": item.old_name,
                        "new_name": item.new_name,
                    }
                    for item in items
                ]
            )
        except Exception as e:
            return server_error_response(e)

    # 比较两个提交之间的差异。
    @manager.route(f"{prefix}/commits/diff", methods=["GET"], endpoint=f"diff_commits_{_n}")  # noqa: F821
    @login_required
    async def diff_commits(entity_id):
        """处理diffcommits。"""
        folder_id = _resolve(entity_id)
        from_id = request.args.get("from")
        to_id = request.args.get("to")
        if not from_id or not to_id:
            return get_data_error_result("'from' and 'to' parameters are required")
        try:
            from_commit = FileCommitService.get_commit(from_id)
            to_commit = FileCommitService.get_commit(to_id)
            if not from_commit or not to_commit:
                return get_data_error_result("Commit not found")
            if from_commit.folder_id != folder_id or to_commit.folder_id != folder_id:
                return get_data_error_result("Commit not found in workspace")
            diff = FileCommitService.diff_commits(from_id, to_id)
            return get_json_result(data=diff)
        except Exception as e:
            return server_error_response(e)

    # 获取当前未提交变更。
    @manager.route(f"{prefix}/changes", methods=["GET"], endpoint=f"get_uncommitted_changes_{_n}")  # noqa: F821
    @login_required
    async def get_uncommitted_changes(entity_id):
        """获取uncommittedchanges。"""
        folder_id = _resolve(entity_id)
        try:
            changes = FileCommitService.get_uncommitted_changes(folder_id)
            return get_json_result(data=changes)
        except Exception as e:
            return server_error_response(e)

    # 获取某个提交的目录树。
    @manager.route(f"{prefix}/commits/<commit_id>/tree", methods=["GET"], endpoint=f"get_commit_tree_{_n}")  # noqa: F821
    @login_required
    async def get_commit_tree(entity_id, commit_id):
        """获取committree。"""
        folder_id = _resolve(entity_id)
        try:
            commit = FileCommitService.get_commit(commit_id)
            if not commit:
                return get_data_error_result("Commit not found")
            if commit.folder_id != folder_id:
                return get_data_error_result("Commit not found in workspace")
            tree = FileCommitService.get_commit_tree(commit_id)
            return get_json_result(data=tree)
        except Exception as e:
            return server_error_response(e)

    # 获取某次提交里某个文件的内容。
    @manager.route(f"{prefix}/commits/<commit_id>/files/<file_id>/content", methods=["GET"], endpoint=f"get_commit_file_content_{_n}")  # noqa: F821
    @login_required
    async def get_commit_file_content(entity_id, commit_id, file_id):
        """获取commit文件content。"""
        folder_id = _resolve(entity_id)
        try:
            commit = FileCommitService.get_commit(commit_id)
            if not commit:
                return get_data_error_result("Commit not found")
            if commit.folder_id != folder_id:
                return get_data_error_result("Commit not found in workspace")
            content = FileCommitService.get_commit_file_content(folder_id, commit_id, file_id)
            if content is None:
                return get_data_error_result("File not found in this commit")
            return get_json_result(data={"content": content.decode("utf-8", errors="replace")})
        except Exception as e:
            return server_error_response(e)

    # 把动态生成的处理函数挂到模块级，便于直接做单元测试。
    _g = globals()
    _g["create_commit"] = create_commit
    _g["list_commits"] = list_commits
    _g["get_commit"] = get_commit
    _g["list_commit_files"] = list_commit_files
    _g["diff_commits"] = diff_commits
    _g["get_uncommitted_changes"] = get_uncommitted_changes
    _g["get_commit_tree"] = get_commit_tree
    _g["get_commit_file_content"] = get_commit_file_content


# 为不同实体类型注册路由。
# 所有 URL 模式统一使用 <entity_id> 作为参数名。
# 对 `/folders/` 来说，entity_id 就是底层 folder_id；
# 其他类型则要先通过 `_resolve_folder_id()` 做一次映射。
# 这里先注册 datasets，再注册 workspace，最后注册 folders，
# 最后一次会覆盖模块级测试入口函数名。
_register_commit_routes("/datasets/<entity_id>", "entity_id", resolver_type="datasets")
_register_commit_routes("/workspace/<entity_id>", "entity_id")  # alias — workspace_id == folder_id
_register_commit_routes("/folders/<entity_id>", "entity_id")  # direct — entity_id == folder_id (wins)
# `/memories` 和 `/skills` 的路由暂时还没挂载，等对应 resolver 实现后再启用。


# 文件版本历史接口（所有实体类型共用）。
@manager.route("/files/<file_id>/versions", methods=["GET"])  # noqa: F821
@login_required
async def get_file_version_history(file_id):
    """返回某个文件的版本历史列表。"""
    try:
        versions = FileCommitService.get_file_version_history(file_id)
        return get_json_result(data=versions)
    except Exception as e:
        return server_error_response(e)
