"""
================================================================================
迁移进度跟踪与断点续传支持模块。
================================================================================

【这个文件是干什么的？】
  迁移进度跟踪与断点续传支持模块。
  该模块定义迁移过程中的状态数据结构，并负责把进度信息持久化到本地文件中。
  文件主要服务于 Elasticsearch 到 OceanBase 的长时间迁移任务，帮助 CLI 在中断后继续执行。
  这里关注的是进度状态的记录、恢复与状态切换，不处理具体的数据迁移逻辑。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MigrationProgress:
    """表示单次迁移任务的进度状态。"""

    # 基础信息
    es_index: str
    ob_table: str
    started_at: str = ""
    updated_at: str = ""

    # 进度计数
    total_documents: int = 0
    migrated_documents: int = 0
    failed_documents: int = 0

    # 断点续传所需状态
    last_sort_values: list[Any] = field(default_factory=list)
    last_batch_ids: list[str] = field(default_factory=list)

    # 当前状态
    status: str = "pending"  # 可选状态：待处理、运行中、已完成、失败、已暂停。
    error_message: str = ""

    # Schema 执行状态
    schema_converted: bool = False
    table_created: bool = False
    indexes_created: bool = False

    def __post_init__(self):
        """在初始化后补齐时间戳字段。"""
        if not self.started_at:
            self.started_at = datetime.utcnow().isoformat()
        self.updated_at = datetime.utcnow().isoformat()


class ProgressManager:
    """管理迁移进度的持久化与恢复。"""

    def __init__(self, progress_dir: str = ".migration_progress"):
        """
        初始化进度管理器。

        Args:
            progress_dir: 进度文件存放目录。
        """
        self.progress_dir = Path(progress_dir)
        self.progress_dir.mkdir(parents=True, exist_ok=True)

    def _get_progress_file(self, es_index: str, ob_table: str) -> Path:
        """获取某次迁移对应的进度文件路径。"""
        filename = f"{es_index}_to_{ob_table}.json"
        return self.progress_dir / filename

    def load_progress(self, es_index: str, ob_table: str) -> MigrationProgress | None:
        """
        从文件中加载迁移进度。

        Args:
            es_index: Elasticsearch 索引名。
            ob_table: OceanBase 表名。

        Returns:
            若存在则返回 `MigrationProgress`，否则返回 `None`。
        """
        progress_file = self._get_progress_file(es_index, ob_table)

        if not progress_file.exists():
            return None

        try:
            with open(progress_file, "r") as f:
                data = json.load(f)
            progress = MigrationProgress(**data)
            logger.info(f"Loaded progress: {progress.migrated_documents}/{progress.total_documents} documents")
            return progress
        except Exception as e:
            logger.warning(f"Failed to load progress: {e}")
            return None

    def save_progress(self, progress: MigrationProgress):
        """
        将迁移进度保存到文件。

        Args:
            progress: 待保存的迁移进度对象。
        """
        progress.updated_at = datetime.utcnow().isoformat()
        progress_file = self._get_progress_file(progress.es_index, progress.ob_table)

        try:
            with open(progress_file, "w") as f:
                json.dump(asdict(progress), f, indent=2, default=str)
            logger.debug(f"Saved progress to {progress_file}")
        except Exception as e:
            logger.error(f"Failed to save progress: {e}")

    def delete_progress(self, es_index: str, ob_table: str):
        """删除指定迁移任务的进度文件。"""
        progress_file = self._get_progress_file(es_index, ob_table)
        if progress_file.exists():
            progress_file.unlink()
            logger.info(f"Deleted progress file: {progress_file}")

    def create_progress(
        self,
        es_index: str,
        ob_table: str,
        total_documents: int,
    ) -> MigrationProgress:
        """
        创建新的迁移进度记录。

        Args:
            es_index: Elasticsearch 索引名。
            ob_table: OceanBase 表名。
            total_documents: 计划迁移的总文档数。

        Returns:
            新建的 `MigrationProgress` 实例。
        """
        progress = MigrationProgress(
            es_index=es_index,
            ob_table=ob_table,
            total_documents=total_documents,
            status="running",
        )
        self.save_progress(progress)
        return progress

    def update_progress(
        self,
        progress: MigrationProgress,
        migrated_count: int,
        last_sort_values: list[Any] | None = None,
        last_batch_ids: list[str] | None = None,
    ):
        """
        在处理完一个批次后更新迁移进度。

        Args:
            progress: 需要更新的迁移进度对象。
            migrated_count: 当前批次成功迁移的文档数。
            last_sort_values: `search_after` 使用的排序值。
            last_batch_ids: 当前批次最后一组文档 ID。
        """
        progress.migrated_documents += migrated_count

        if last_sort_values:
            progress.last_sort_values = last_sort_values
        if last_batch_ids:
            progress.last_batch_ids = last_batch_ids

        self.save_progress(progress)

    def mark_completed(self, progress: MigrationProgress):
        """将迁移状态标记为已完成。"""
        progress.status = "completed"
        progress.updated_at = datetime.utcnow().isoformat()
        self.save_progress(progress)
        logger.info(f"Migration completed: {progress.migrated_documents} documents")

    def mark_failed(self, progress: MigrationProgress, error: str):
        """将迁移状态标记为失败。"""
        progress.status = "failed"
        progress.error_message = error
        progress.updated_at = datetime.utcnow().isoformat()
        self.save_progress(progress)
        logger.error(f"Migration failed: {error}")

    def mark_paused(self, progress: MigrationProgress):
        """将迁移状态标记为暂停，便于后续续传。"""
        progress.status = "paused"
        progress.updated_at = datetime.utcnow().isoformat()
        self.save_progress(progress)
        logger.info(f"Migration paused at {progress.migrated_documents}/{progress.total_documents}")

    def can_resume(self, es_index: str, ob_table: str) -> bool:
        """检查指定迁移任务是否可以继续执行。"""
        progress = self.load_progress(es_index, ob_table)
        if not progress:
            return False
        return progress.status in ("running", "paused", "failed")

    def get_resume_info(self, es_index: str, ob_table: str) -> dict[str, Any] | None:
        """获取恢复迁移所需的关键信息。"""
        progress = self.load_progress(es_index, ob_table)
        if not progress:
            return None

        return {
            "migrated_documents": progress.migrated_documents,
            "total_documents": progress.total_documents,
            "last_sort_values": progress.last_sort_values,
            "last_batch_ids": progress.last_batch_ids,
            "schema_converted": progress.schema_converted,
            "table_created": progress.table_created,
            "indexes_created": progress.indexes_created,
            "status": progress.status,
        }
