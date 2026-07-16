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
文件提交历史服务
================================================================================

【这个文件是干什么的？】
这个模块维护工作区文件和数据集页面的提交历史，
负责创建提交、比较提交差异、读取历史版本内容，以及记录 artifact 页面编辑。

【在项目中的角色】
它是一个轻量级的版本记录层，把工作区编辑和 artifact 页面编辑统一沉淀成
`FileCommit` / `FileCommitItem` 数据，供历史查询、diff 展示和版本追溯使用。

【几个初学者需要知道的概念】
1. `FileCommit` 表示一次提交，`FileCommitItem` 表示提交中的单个文件改动。
2. 工作区文件内容按哈希存入对象存储，属于内容寻址的思路。
3. artifact 页面没有真实的 `File` 行，所以这里会人为生成稳定的 `file_id` 来聚合历史。

【谁调用它？】
通常由工作区文件编辑流程、提交历史接口、artifact 页面保存逻辑和差异比较接口调用。
================================================================================
"""

import datetime
import difflib
import hashlib
import json
import logging
from typing import Optional

from api.db.db_models import DB, FileCommit, FileCommitItem, File, User
from api.db.services.common_service import CommonService
from api.db.services.file_service import FileService
from common import settings
from common.misc_utils import get_uuid
from common.time_utils import current_timestamp, datetime_format

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# 工件页面提交扩展
# ---------------------------------------------------------------------
# 过去 artifact 页面保存记录会落到已经退役的 ``ArtifactCommit`` 表。
# 现在统一走 :class:`FileCommitService.record_page_edit`，每次保存都会写入
# 一条 FileCommit 和一条 FileCommitItem，并把 artifact 相关字段填进去
# （FileCommit 上放标题和备注；FileCommitItem 上放差异文本、
# 保存后正文位置字段、slug 以及页面类型）。
#
# 这类提交的 ``file_id`` 由 ``(kb_id, slug)`` 计算出的稳定哈希构成，
# 这样即使没有真实的 File 行，也能按页面聚合历史记录。
# 这里不会创建伪 File 或虚拟目录，因此工作区界面不会出现“幽灵文件”。
#
# ``folder_id`` 直接写成 ``kb_id``。数据集历史接口
# （``/datasets/<kb_id>/commits``）会把这个实体 ID 直接当成作用域使用；
# 工作区文件提交浏览则仍然走真实目录 ID 的 ``/folders/*`` 或 ``/workspace/*``。
#
# ``content_after`` 的持久化位置由模块级常量控制，
# 这样运维可以在 MinIO 和文档存储索引之间迁移，而无需修改表结构。
ARTIFACT_CONTENT_STORAGE = "minio"  # 可选值：{"minio", "es"}
_ARTIFACT_COMMIT_BUCKET_PREFIX = ".artifact_commits"
_ARTIFACT_ES_KWD = "artifact_commit_content"


def _artifact_file_id(kb_id: str, slug: str) -> str:
    """为 artifact 页面生成稳定的 32 位“文件标识”。

    它不对应真实的 File 表行，只是一个用于聚合同一页面全部提交的索引键。
    这里使用哈希，是为了让超长 slug 也能稳定塞进固定长度 ID。
    """
    return hashlib.md5(f"{kb_id}:{slug}".encode("utf-8")).hexdigest()


def _unified_diff(before: str, after: str, slug: str) -> str:
    """返回两段 Markdown 文本的 unified diff；内容相同则返回空串。"""
    if (before or "") == (after or ""):
        return ""
    return "".join(
        difflib.unified_diff(
            (before or "").splitlines(keepends=True),
            (after or "").splitlines(keepends=True),
            fromfile=f"a/{slug}",
            tofile=f"b/{slug}",
            n=3,
        )
    )


def _store_content_after(kb_id: str, content: str) -> tuple[str, str]:
    """按 :data:`ARTIFACT_CONTENT_STORAGE` 的配置持久化 ``content``。

    返回值是 ``(storage_kind, location)``，用于写入数据库的持久化字段。
    内容按 SHA-256 做内容寻址，因此重复保存相同正文时会复用同一个 blob。
    """
    content_bytes = (content or "").encode("utf-8")
    content_hash = hashlib.sha256(content_bytes).hexdigest()

    if ARTIFACT_CONTENT_STORAGE == "minio":
        location = f"{_ARTIFACT_COMMIT_BUCKET_PREFIX}/{content_hash}"
        try:
            storage = settings.STORAGE_IMPL
            if storage is not None:
                storage.put(kb_id, location, content_bytes)
        except Exception:
            logging.exception(
                "record_page_edit: MinIO put failed for kb=%s hash=%s",
                kb_id,
                content_hash,
            )
        return "minio", location

    if ARTIFACT_CONTENT_STORAGE == "es":
        # 以单条文档存储记录的方式保存，这样读取时可以复用同一个连接器。
        # 该记录不会参与正常检索（available_int=0）。
        from rag.nlp import search as _rag_search

        index = _rag_search.index_name(kb_id)  # 知识库作用域下的索引命名空间
        payload = {
            "id": content_hash,
            "kb_id": kb_id,
            "doc_id": kb_id,
            "compile_kwd": _ARTIFACT_ES_KWD,
            "content_with_weight": content or "",
            "available_int": 0,
        }
        try:
            settings.docStoreConn.insert([payload], index, kb_id)
        except Exception:
            logging.exception(
                "record_page_edit: ES insert failed for kb=%s hash=%s",
                kb_id,
                content_hash,
            )
        return "es", content_hash

    # 未知存储类型时回落为空位置；
    # 详情接口会把它视为“正文不可恢复”。
    logging.warning(
        "record_page_edit: unknown ARTIFACT_CONTENT_STORAGE=%r; content not persisted",
        ARTIFACT_CONTENT_STORAGE,
    )
    return "", ""


def _read_content_after(kb_id: str, storage_kind: str, location: str) -> str:
    """读取之前保存的 artifact ``content_after`` 内容。

    当位置为空（例如普通工作区提交）或 blob 已不存在时，返回空字符串。
    """
    if not location:
        return ""
    try:
        if storage_kind == "minio":
            storage = settings.STORAGE_IMPL
            if storage is None:
                return ""
            raw = storage.get(kb_id, location)
            if isinstance(raw, (bytes, bytearray)):
                return raw.decode("utf-8", errors="replace")
            return str(raw or "")
        if storage_kind == "es":
            from rag.nlp import search as _rag_search

            index = _rag_search.index_name(kb_id)
            row = settings.docStoreConn.get(location, index, [kb_id])
            if isinstance(row, dict):
                return row.get("content_with_weight") or ""
            return ""
    except Exception:
        logging.exception(
            "get_page_commit: content read failed kb=%s storage=%s loc=%s",
            kb_id,
            storage_kind,
            location,
        )
    return ""


def _get_file_parent_id(file_id):
    """从 `File` 表中查出文件的父目录 ID。"""
    try:
        row = File.get_or_none(File.id == file_id)
        if row:
            return row.parent_id
    except Exception:
        pass
    return None


def _collect_all_files_under(folder_id):
    """递归收集某个目录下的所有非目录文件（包含子目录）。

    返回格式为 ``{file_id: File 模型实例}``。
    """
    results = {}
    try:
        # 先收集当前目录下的直接文件子项（排除 folder 自身）。
        for f in File.select().where(
            File.parent_id == folder_id,
            File.id != folder_id,
            File.type != "folder",
        ):
            results[f.id] = f
        # 再递归进入子目录继续收集。
        for sub in File.select().where(
            File.parent_id == folder_id,
            File.type == "folder",
        ):
            results.update(_collect_all_files_under(sub.id))
    except Exception:
        pass
    return results


class FileCommitService(CommonService):
    """工作区文件与 artifact 页面提交历史服务。"""

    model = FileCommit

    @classmethod
    def create_commit(cls, folder_id, author_id, message, file_changes):
        """为工作区目录创建一次新的提交记录。

        参数说明：
        - `folder_id`：工作区目录 ID
        - `author_id`：提交人 ID
        - `message`：提交说明
        - `file_changes`：文件改动列表，每一项描述 add / modify / delete / rename 等操作

        返回值：
        - 新创建的 `FileCommit` 实例
        """
        commit_id = get_uuid()
        now_ts = current_timestamp()
        now_dt = datetime_format(date_time=datetime.datetime.now())

        with DB.atomic():
            # 1. 取出当前目录提交链上的最新提交（链头）。
            latest_commit = cls._get_latest_commit(folder_id)

            # 2. 组装新的提交记录。
            commit_data = {
                "id": commit_id,
                "folder_id": folder_id,
                "parent_id": latest_commit.id if latest_commit else None,
                "message": message,
                "author_id": author_id,
                "file_count": len(file_changes),
                "create_time": now_ts,
                "create_date": now_dt,
                "update_time": now_ts,
                "update_date": now_dt,
            }

            # 3. 先写入提交主记录。
            FileCommit(**commit_data).save(force_insert=True)

            # 4. 构造新的树快照，并逐个处理文件改动。
            tree_state = {}
            if latest_commit and latest_commit.tree_state:
                try:
                    tree_state = json.loads(latest_commit.tree_state)
                except (json.JSONDecodeError, TypeError):
                    tree_state = {}

            # 4a. 给旧快照中缺失 parent_id 的条目补齐父目录信息。
            for fid, entry in tree_state.items():
                if isinstance(entry, dict) and "parent_id" not in entry:
                    pid = _get_file_parent_id(fid)
                    if pid:
                        entry["parent_id"] = pid

            storage_impl = settings.STORAGE_IMPL

            for change in file_changes:
                op = change.get("operation", "modify")
                file_id = change.get("file_id", "")
                commit_item_id = get_uuid()

                item = {
                    "id": commit_item_id,
                    "commit_id": commit_id,
                    "file_id": file_id,
                    "operation": op,
                    "create_time": now_ts,
                    "create_date": now_dt,
                    "update_time": now_ts,
                    "update_date": now_dt,
                }

                if op == "add":
                    content = change.get("content", "")
                    content_bytes = content.encode("utf-8") if isinstance(content, str) else content
                    content_hash = hashlib.sha256(content_bytes).hexdigest()
                    obj_key = f".objects/{content_hash}"

                    # 通过内容寻址的方式存储文件 blob。
                    if storage_impl:
                        storage_impl.put(folder_id, obj_key, content_bytes)

                    item["new_hash"] = content_hash
                    item["new_location"] = obj_key

                    # 更新 File 表中的定位信息。
                    File.update(
                        {
                            "location": obj_key,
                            "size": len(content_bytes),
                            "update_time": current_timestamp(),
                        }
                    ).where(File.id == file_id).execute()

                    # 更新树快照。
                    file_parent = _get_file_parent_id(file_id)
                    tree_state[file_id] = {
                        "hash": content_hash,
                        "location": obj_key,
                        "name": change.get("file_name", ""),
                        "size": len(content_bytes),
                        "status": "1",
                        "parent_id": file_parent,
                    }

                elif op == "modify":
                    content = change.get("content", "")
                    content_bytes = content.encode("utf-8") if isinstance(content, str) else content
                    content_hash = hashlib.sha256(content_bytes).hexdigest()
                    obj_key = f".objects/{content_hash}"

                    # 先记录旧版本哈希。
                    old_entry = tree_state.get(file_id, {})
                    old_hash = old_entry.get("hash", "")
                    old_location = old_entry.get("location", "")

                    if old_hash:
                        item["old_hash"] = old_hash
                        item["old_location"] = old_location

                    # 存储新版本内容。
                    if storage_impl:
                        storage_impl.put(folder_id, obj_key, content_bytes)

                    item["new_hash"] = content_hash
                    item["new_location"] = obj_key

                    # 更新 File 表中的文件内容位置。
                    File.update(
                        {
                            "location": obj_key,
                            "size": len(content_bytes),
                            "update_time": current_timestamp(),
                        }
                    ).where(File.id == file_id).execute()

                    # 更新树快照。
                    file_parent = _get_file_parent_id(file_id)
                    tree_state[file_id] = {
                        "hash": content_hash,
                        "location": obj_key,
                        "name": change.get("file_name", tree_state.get(file_id, {}).get("name", "")),
                        "size": len(content_bytes),
                        "status": "1",
                        "parent_id": file_parent,
                    }

                elif op == "delete":
                    old_entry = tree_state.get(file_id, {})
                    old_hash = old_entry.get("hash", "")
                    old_location = old_entry.get("location", "")
                    if old_hash:
                        item["old_hash"] = old_hash
                        item["old_location"] = old_location

                    # 软删除 File 表中的文件记录。
                    File.update(status="0", update_time=current_timestamp()).where(File.id == file_id).execute()

                    # 在树快照里标记为已删除。
                    if file_id in tree_state:
                        tree_state[file_id]["status"] = "0"

                elif op == "rename":
                    old_name = change.get("old_name", "")
                    new_name = change.get("new_name", "")
                    item["old_name"] = old_name
                    item["new_name"] = new_name

                    # 更新 File 表里的文件名。
                    File.update(name=new_name, update_time=current_timestamp()).where(File.id == file_id).execute()

                    # 同步更新树快照中的文件名。
                    if file_id in tree_state:
                        tree_state[file_id]["name"] = new_name

                # 写入本次提交的单文件改动记录。
                FileCommitItem(**item).save(force_insert=True)

            # 5. 保存本次提交对应的完整树快照。
            tree_json = json.dumps(tree_state, ensure_ascii=False)
            cls.model.update(tree_state=tree_json).where(cls.model.id == commit_id).execute()

        _, commit = cls.get_by_id(commit_id)
        return commit

    @classmethod
    def _get_latest_commit(cls, folder_id):
        """获取某个目录最新的一次提交（提交链头）。"""
        try:
            return cls.model.select().where(cls.model.folder_id == folder_id).order_by(cls.model.create_time.desc()).first()
        except Exception:
            return None

    @classmethod
    @DB.connection_context()
    def list_commits(cls, folder_id, page=1, page_size=15, order_by="create_time", desc=True):
        """分页列出某个工作区目录下的提交记录。"""
        total = cls.model.select().where(cls.model.folder_id == folder_id).count()

        query = cls.model.select().where(cls.model.folder_id == folder_id)
        if desc:
            query = query.order_by(getattr(cls.model, order_by).desc())
        else:
            query = query.order_by(getattr(cls.model, order_by).asc())

        if page and page_size:
            offset = (page - 1) * page_size
            query = query.offset(offset).limit(page_size)

        return list(query), total

    @classmethod
    @DB.connection_context()
    def get_commit(cls, commit_id):
        """按提交 ID 读取单条提交记录。"""
        success, commit = cls.get_by_id(commit_id)
        return commit if success else None

    @classmethod
    @DB.connection_context()
    def list_commit_files(cls, commit_id):
        """列出某次提交下的全部文件改动项。"""
        items = FileCommitItem.select().where(FileCommitItem.commit_id == commit_id)
        return list(items)

    @classmethod
    @DB.connection_context()
    def diff_commits(cls, from_id, to_id):
        """比较两次提交，并返回差异列表。

        这里主要比较的是 `tree_state` 快照，也就是提交时刻的完整文件清单，
        而不是只看 `FileCommitItem` 这种“本次改了什么”的增量记录。
        同时会把 `FileCommitItem` 作为补充信息来源，用来补全哈希、位置等元数据。

        返回的每一项通常包含：
        `file_id`、`file_name`、`operation`、`old_hash`、`new_hash`、
        `old_location`、`new_location` 等字段。
        """
        _, from_commit = cls.get_by_id(from_id)
        _, to_commit = cls.get_by_id(to_id)

        from_tree = {}
        to_tree = {}
        if from_commit and from_commit.tree_state:
            try:
                from_tree = json.loads(from_commit.tree_state)
            except Exception:
                pass
        if to_commit and to_commit.tree_state:
            try:
                to_tree = json.loads(to_commit.tree_state)
            except Exception:
                pass

        # 用 commit_item 元数据补充 tree_state 无法独立表达的操作，
        # 例如重命名。
        from_items = {}
        try:
            for item in FileCommitItem.select().where(FileCommitItem.commit_id == from_id):
                from_items[item.file_id] = item
        except Exception:
            pass
        to_items = {}
        try:
            for item in FileCommitItem.select().where(FileCommitItem.commit_id == to_id):
                to_items[item.file_id] = item
        except Exception:
            pass

        all_file_ids = set(from_tree.keys()) | set(to_tree.keys())

        diff = []
        for fid in sorted(all_file_ids):
            from_entry = from_tree.get(fid)
            to_entry = to_tree.get(fid)

            from_item = from_items.get(fid)
            to_item = to_items.get(fid)

            from_hash = from_entry.get("hash", "") if isinstance(from_entry, dict) else ""
            to_hash = to_entry.get("hash", "") if isinstance(to_entry, dict) else ""
            from_status = from_entry.get("status", "1") if isinstance(from_entry, dict) else "1"
            to_status = to_entry.get("status", "1") if isinstance(to_entry, dict) else "1"
            from_name = from_entry.get("name", "") if isinstance(from_entry, dict) else ""
            to_name = to_entry.get("name", "") if isinstance(to_entry, dict) else ""

            if from_entry is not None and to_entry is None:
                # 旧提交有、新提交没有，视为删除。
                diff.append(
                    {
                        "file_id": fid,
                        "file_name": from_name,
                        "operation": "delete",
                        "old_hash": from_hash or (from_item.new_hash if from_item else None),
                        "old_location": from_entry.get("location", "") if isinstance(from_entry, dict) else None,
                        "new_hash": None,
                        "new_location": None,
                    }
                )

            elif from_entry is None and to_entry is not None:
                # 新提交有、旧提交没有，视为新增。
                diff.append(
                    {
                        "file_id": fid,
                        "file_name": to_name,
                        "operation": "add",
                        "old_hash": None,
                        "old_location": None,
                        "new_hash": to_hash or (to_item.new_hash if to_item else None),
                        "new_location": to_entry.get("location", "") if isinstance(to_entry, dict) else None,
                    }
                )

            else:
                # 两边都存在，则继续判断有没有变化。
                changed = False
                operation = "modify"

                # 哈希变化，说明内容变了。
                if from_hash != to_hash:
                    changed = True

                # 状态变化，说明同一个条目在“有效/删除”之间发生了切换。
                if from_status != to_status:
                    changed = True
                    operation = "delete" if to_status == "0" else "add"

                # 名称变化，视为重命名。
                if from_name != to_name:
                    changed = True
                    operation = "rename"

                if changed:
                    old_loc = from_entry.get("location", "") if isinstance(from_entry, dict) else None
                    new_loc = to_entry.get("location", "") if isinstance(to_entry, dict) else None
                    diff.append(
                        {
                            "file_id": fid,
                            "file_name": to_name or from_name,
                            "operation": operation,
                            "old_hash": from_hash or (from_item.new_hash if from_item else None),
                            "old_location": old_loc or (from_item.new_location if from_item else None),
                            "new_hash": to_hash or (to_item.new_hash if to_item else None),
                            "new_location": new_loc or (to_item.new_location if to_item else None),
                        }
                    )

        return diff

    @classmethod
    @DB.connection_context()
    def get_uncommitted_changes(cls, folder_id):
        """比较当前文件树和最新提交，找出尚未提交的改动。

        这里会递归扫描 `folder_id` 下的全部子目录。
        返回值中的每一项通常包含 `file_id`、`file_name`、`operation`。
        """
        # 读取最新提交对应的树快照。
        latest = cls._get_latest_commit(folder_id)
        committed_files = {}
        if latest and latest.tree_state:
            try:
                committed_files = json.loads(latest.tree_state)
            except Exception:
                pass

        # 递归读取当前目录下仍然存活的全部文件。
        current_files = _collect_all_files_under(folder_id)

        changes = []
        processed = set()

        # 检查哪些文件被修改或删除了。
        for fid, committed_entry in committed_files.items():
            processed.add(fid)
            if committed_entry.get("status") == "0":
                continue

            if fid in current_files:
                live_file = current_files[fid]
                live_hash = _compute_file_hash(folder_id, fid)
                committed_hash = committed_entry.get("hash", "")
                if live_hash and live_hash != committed_hash:
                    changes.append(
                        {
                            "file_id": fid,
                            "file_name": committed_entry.get("name", ""),
                            "operation": "modify",
                        }
                    )
            else:
                if FileService.get_or_none(id=fid) is None:
                    changes.append(
                        {
                            "file_id": fid,
                            "file_name": committed_entry.get("name", ""),
                            "operation": "delete",
                        }
                    )

        # 检查新增文件。
        for fid, live_file in current_files.items():
            if fid not in processed:
                changes.append(
                    {
                        "file_id": fid,
                        "file_name": live_file.name,
                        "operation": "add",
                    }
                )

        return changes

    @classmethod
    @DB.connection_context()
    def get_commit_tree(cls, commit_id):
        """把某次提交的 `tree_state` 快照还原成层级树结构。"""
        success, commit = cls.get_by_id(commit_id)
        if not success or not commit.tree_state:
            return {}
        try:
            tree_state = json.loads(commit.tree_state)
        except Exception:
            return {}
        return _build_hierarchical_tree(tree_state, commit.folder_id)

    @classmethod
    @DB.connection_context()
    def get_commit_file_content(cls, folder_id, commit_id, file_id):
        """读取某个文件在指定提交时刻的内容。

        这里会优先从该提交的 `tree_state` 里解析文件哈希；
        如果这个提交没有显式记录该文件（例如本次没改它），
        就继续沿着 `parent_id` 往前追溯提交链，直到找到对应的 `FileCommitItem`。
        """
        success, commit = cls.get_by_id(commit_id)
        if not success:
            return None

        # 1. 先尝试直接读取该提交的完整树快照。
        if commit.tree_state:
            try:
                tree = json.loads(commit.tree_state)
                entry = tree.get(file_id)
                if isinstance(entry, dict):
                    h = entry.get("hash")
                    if h:
                        obj_path = f".objects/{h}"
                        storage_impl = settings.STORAGE_IMPL
                        if storage_impl:
                            return storage_impl.get(folder_id, obj_path)
            except Exception:
                pass

        # 2. 如果快照里没有，再沿 parent_id 回溯提交链，
        #    直到找到这个 file_id 对应的 FileCommitItem。
        current_id = commit_id
        visited = set()
        while current_id and current_id not in visited:
            visited.add(current_id)
            item = (
                FileCommitItem.select()
                .where(
                    FileCommitItem.commit_id == current_id,
                    FileCommitItem.file_id == file_id,
                )
                .first()
            )
            if item and item.new_hash:
                obj_path = f".objects/{item.new_hash}"
                storage_impl = settings.STORAGE_IMPL
                if storage_impl:
                    return storage_impl.get(folder_id, obj_path)
            # 继续回到父提交。
            parent_commit = cls.get_commit(current_id)
            if parent_commit and parent_commit.parent_id:
                current_id = parent_commit.parent_id
            else:
                break

        return None

    # ------------------------------------------------------------------
    # 工件页面提交相关接口
    # ------------------------------------------------------------------

    @classmethod
    def record_page_edit(
        cls,
        *,
        tenant_id: str,
        kb_id: str,
        page_type: str,
        slug: str,
        content_before: str,
        content_after: str,
        title: Optional[str] = None,
        comments: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Optional[str]:
        """把一次 artifact 页面编辑保存成一条 FileCommit + FileCommitItem。

        返回新提交 ID；如果前后内容完全没有差异，则返回 ``None``，
        表示这是一次无实际变更的保存，会按照既有接口约定直接跳过。

        这里不会走 :func:`create_commit`，因为 artifact 提交背后没有真实的
        `File` 表记录，也不参与工作区 `tree_state` 快照链。
        """
        diff_text = _unified_diff(content_before or "", content_after or "", slug)
        if not diff_text:
            return None

        title_ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        final_title = f"{(title or '').strip() or f'{title_ts} {slug}'} "
        commit_id = get_uuid()
        item_id = get_uuid()
        file_id = _artifact_file_id(kb_id, slug)
        now_ts = current_timestamp()
        now_dt = datetime_format(date_time=datetime.datetime.now())

        # 按当前配置持久化保存后的 Markdown 正文。
        # 即使这里失败，也只记日志，不阻塞提交记录本身落库；
        # 因为只有 diff 的历史记录依旧有价值。
        storage_kind, location = _store_content_after(kb_id, content_after or "")

        # 把本次提交串到该页面上一条提交之后，
        # 这样即使自动生成和人工编辑并发发生，历史顺序仍然可追踪。
        parent = (
            FileCommit.select(FileCommit.id)
            .join(
                FileCommitItem,
                on=(FileCommitItem.commit_id == FileCommit.id),
            )
            .where((FileCommit.folder_id == kb_id) & (FileCommitItem.file_id == file_id))
            .order_by(FileCommit.create_time.desc())
            .first()
        )
        parent_id = parent.id if parent else None

        try:
            with DB.atomic():
                FileCommit(
                    id=commit_id,
                    folder_id=kb_id,
                    parent_id=parent_id,
                    # `message` 与 `title` 保持同一份文本，
                    # 这样通用的文件提交读取方也能展示出可理解的内容。
                    message=final_title[:512],
                    author_id=user_id or "",
                    file_count=1,
                    tree_state=None,
                    title=final_title[:255],
                    comments=comments or "",
                    create_time=now_ts,
                    create_date=now_dt,
                    update_time=now_ts,
                    update_date=now_dt,
                ).save(force_insert=True)

                FileCommitItem(
                    id=item_id,
                    commit_id=commit_id,
                    file_id=file_id,
                    operation="modify" if content_before else "add",
                    diff=diff_text,
                    content_after_storage=storage_kind or None,
                    content_after_location=location or None,
                    slug_kwd=slug,
                    page_type_kwd=page_type,
                    create_time=now_ts,
                    create_date=now_dt,
                    update_time=now_ts,
                    update_date=now_dt,
                ).save(force_insert=True)
        except Exception:
            logging.exception(
                "record_page_edit: insert failed for kb=%s slug=%s",
                kb_id,
                slug,
            )
            return None

        return commit_id

    @classmethod
    @DB.connection_context()
    def list_page_commits(
        cls,
        tenant_id: str,
        kb_id: str,
        slug: str,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[int, list[dict]]:
        """返回某个 artifact 页面的历史列表，格式为 ``(total, items)``。

        查询会按 ``FileCommitItem.slug_kwd`` 过滤，并联表 `User` 取昵称。
        这里故意不返回重量级字段（如 `diff`、`content_after`），
        详细内容留给详情接口按需懒加载。
        """
        page = max(int(page or 1), 1)
        page_size = max(min(int(page_size or 50), 200), 1)
        file_id = _artifact_file_id(kb_id, slug)

        base = (
            FileCommit.select(
                FileCommit.id,
                FileCommit.title,
                FileCommit.comments,
                FileCommit.author_id,
                FileCommit.create_time,
                FileCommit.create_date,
            )
            .join(FileCommitItem, on=(FileCommitItem.commit_id == FileCommit.id))
            .where((FileCommit.folder_id == kb_id) & (FileCommitItem.file_id == file_id) & (FileCommitItem.slug_kwd == slug))
        )
        total = base.count()
        rows = list(base.order_by(FileCommit.create_time.desc()).paginate(page, page_size).dicts())
        # 保留旧版响应里的字段名，避免调用方重复改键。
        for r in rows:
            r["user_id"] = r.pop("author_id", None)

        user_ids = {r["user_id"] for r in rows if r.get("user_id")}
        nickname_by_id: dict[str, str] = {}
        if user_ids:
            try:
                for u in User.select(User.id, User.nickname).where(User.id.in_(list(user_ids))).dicts():
                    nickname_by_id[u["id"]] = u.get("nickname") or ""
            except Exception:
                logging.exception(
                    "list_page_commits: nickname lookup failed",
                )
        for r in rows:
            r["user_nickname"] = nickname_by_id.get(r.get("user_id") or "", "")
        return total, rows

    @classmethod
    @DB.connection_context()
    def get_page_commit_detail(
        cls,
        tenant_id: str,
        kb_id: str,
        commit_id: str,
    ) -> Optional[dict]:
        """返回单条 artifact 提交详情。

        返回结果会包含 ``diff`` 和从外部存储恢复出的 ``content_after``；
        如果记录不存在，则返回 ``None``。
        这里额外要求 ``folder_id == kb_id``，避免泄露的提交 ID 被跨租户读取。
        """
        commit = FileCommit.get_or_none(
            (FileCommit.id == commit_id) & (FileCommit.folder_id == kb_id),
        )
        if commit is None:
            return None
        item = FileCommitItem.get_or_none(FileCommitItem.commit_id == commit_id)
        if item is None:
            return None

        content_after = _read_content_after(
            kb_id,
            item.content_after_storage or "",
            item.content_after_location or "",
        )

        nickname = ""
        if commit.author_id:
            try:
                u = User.get_or_none(User.id == commit.author_id)
                if u is not None:
                    nickname = u.nickname or ""
            except Exception:
                pass

        return {
            "id": commit.id,
            "tenant_id": tenant_id,
            "kb_id": kb_id,
            "page_type_kwd": item.page_type_kwd,
            "slug": item.slug_kwd,
            "user_id": commit.author_id or None,
            "user_nickname": nickname,
            "title": commit.title,
            "comments": commit.comments,
            "diff": item.diff,
            "content_after": content_after,
            "create_time": commit.create_time,
            "create_date": commit.create_date,
        }

    @classmethod
    @DB.connection_context()
    def get_file_version_history(cls, file_id):
        """查询某个文件跨全部提交的版本历史。

        返回值中的每一项通常包含 `commit_id`、`operation`、`hash`、
        `create_time`、`message` 等字段。
        """
        items = FileCommitItem.select().where(FileCommitItem.file_id == file_id).order_by(FileCommitItem.create_time.desc())

        versions = []
        for item in items:
            commit = cls.get_commit(item.commit_id)
            if commit:
                versions.append(
                    {
                        "commit_id": item.commit_id,
                        "operation": item.operation,
                        "hash": item.new_hash or item.old_hash or "",
                        "create_time": item.create_time,
                        "message": commit.message,
                    }
                )

        return versions


def _lookup_folder_name(folder_id):
    """从 `File` 表中读取目录的展示名称。"""
    try:
        row = File.get_or_none(File.id == folder_id)
        if row:
            return row.name
    except Exception:
        pass
    return folder_id


def _build_hierarchical_tree(tree_state, root_folder_id):
    """把扁平的 `tree_state` 映射还原成递归树结构。

    返回值形如 ``{id, name, type: "folder", children: [...]}``。
    子目录层级关系通过 `File` 表中的 `parent_id` 推导出来。
    """
    # 先从 parent_id 字段里收集所有出现过的目录 ID。
    folder_ids = {root_folder_id}
    for fid, entry in tree_state.items():
        if isinstance(entry, dict):
            pid = entry.get("parent_id") or root_folder_id
            folder_ids.add(pid)

    # 再从 File 表里建立 folder_id -> parent_folder_id 的映射。
    folder_parent_map = {}
    for fid in folder_ids:
        if fid != root_folder_id:
            try:
                row = File.get_or_none(File.id == fid)
                if row:
                    folder_parent_map[fid] = row.parent_id
            except Exception:
                pass

    # 按 parent_id 把文件条目分组。
    files_by_parent = {}
    for fid, entry in tree_state.items():
        if not isinstance(entry, dict):
            continue
        pid = entry.get("parent_id") or root_folder_id
        files_by_parent.setdefault(pid, []).append((fid, entry))

    # 按父目录归类子目录 ID。
    children_by_folder = {}
    for sfid, ppid in folder_parent_map.items():
        children_by_folder.setdefault(ppid, []).append(sfid)

    def _build_node(node_id):
        """构建node。"""
        node = {
            "id": node_id,
            "name": _lookup_folder_name(node_id),
            "type": "folder",
            "children": [],
        }
        # 挂载当前目录下的文件节点。
        for fid, entry in files_by_parent.get(node_id, []):
            fn = {"id": fid, "name": entry.get("name", fid), "type": "file", "hash": entry.get("hash", ""), "size": entry.get("size", 0), "status": entry.get("status", "1")}
            if entry.get("location"):
                fn["location"] = entry["location"]
            node["children"].append(fn)
        # 挂载当前目录下的子目录节点。
        for sfid in children_by_folder.get(node_id, []):
            child = _build_node(sfid)
            if child:
                node["children"].append(child)
        return node

    return _build_node(root_folder_id)


def _compute_file_hash(folder_id, file_id):
    """从存储中读取当前文件内容并计算 SHA-256。"""
    try:
        file_record = FileService.get_by_id(file_id)
        if not file_record[0]:
            return None
        file = file_record[1]
        if not file.location:
            return None

        storage = settings.STORAGE_IMPL
        if not storage:
            return None

        data = storage.get(folder_id, file.location)
        if data:
            return hashlib.sha256(data).hexdigest()
        return None
    except Exception:
        return None
