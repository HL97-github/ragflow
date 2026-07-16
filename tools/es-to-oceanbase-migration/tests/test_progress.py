"""
================================================================================
迁移进度跟踪与断点续传测试模块。
================================================================================

【这个文件是干什么的？】
  迁移进度跟踪与断点续传测试模块。
  该模块覆盖 `MigrationProgress` 与 `ProgressManager` 的默认值、状态流转、文件持久化和恢复逻辑。
  测试目标是一个把 Elasticsearch 数据与 Schema 迁移到 OceanBase 的命令行工具中的进度子系统。
  文件中的测试仅验证进度相关行为，不涉及真实数据库迁移。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import json
import os
import tempfile
import pytest
from pathlib import Path

from es_ob_migration.progress import MigrationProgress, ProgressManager


class TestMigrationProgress:
    """验证 `MigrationProgress` 数据类的行为。"""

    def test_create_basic_progress(self):
        """验证可以创建基础进度对象。"""
        progress = MigrationProgress(
            es_index="ragflow_test",
            ob_table="ragflow_test",
        )

        assert progress.es_index == "ragflow_test"
        assert progress.ob_table == "ragflow_test"
        assert progress.total_documents == 0
        assert progress.migrated_documents == 0
        assert progress.status == "pending"
        assert progress.started_at != ""
        assert progress.updated_at != ""

    def test_create_progress_with_counts(self):
        """验证创建时可携带文档计数信息。"""
        progress = MigrationProgress(
            es_index="ragflow_test",
            ob_table="ragflow_test",
            total_documents=1000,
            migrated_documents=500,
        )

        assert progress.total_documents == 1000
        assert progress.migrated_documents == 500

    def test_progress_default_values(self):
        """验证默认字段取值。"""
        progress = MigrationProgress(
            es_index="test_index",
            ob_table="test_table",
        )

        assert progress.failed_documents == 0
        assert progress.last_sort_values == []
        assert progress.last_batch_ids == []
        assert progress.error_message == ""
        assert progress.schema_converted is False
        assert progress.table_created is False
        assert progress.indexes_created is False

    def test_progress_status_values(self):
        """验证多种状态值都能被正确保存。"""
        for status in ["pending", "running", "completed", "failed", "paused"]:
            progress = MigrationProgress(
                es_index="test",
                ob_table="test",
                status=status,
            )
            assert progress.status == status


class TestProgressManager:
    """验证 `ProgressManager` 的持久化与恢复行为。"""

    @pytest.fixture
    def temp_dir(self):
        """为测试创建临时目录。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def manager(self, temp_dir):
        """基于临时目录创建 `ProgressManager`。"""
        return ProgressManager(progress_dir=temp_dir)

    def test_create_progress_manager(self, temp_dir):
        """验证可以创建进度管理器。"""
        manager = ProgressManager(progress_dir=temp_dir)
        assert manager.progress_dir.exists()

    def test_create_progress_manager_creates_dir(self, temp_dir):
        """验证进度管理器会自动创建目录。"""
        new_dir = os.path.join(temp_dir, "new_progress")
        ProgressManager(progress_dir=new_dir)
        assert Path(new_dir).exists()

    def test_create_progress(self, manager):
        """验证可以创建新的进度记录。"""
        progress = manager.create_progress(
            es_index="ragflow_abc123",
            ob_table="ragflow_abc123",
            total_documents=1000,
        )

        assert progress.es_index == "ragflow_abc123"
        assert progress.ob_table == "ragflow_abc123"
        assert progress.total_documents == 1000
        assert progress.status == "running"

    def test_save_and_load_progress(self, manager):
        """验证进度可被保存并重新加载。"""
        # 先创建并保存进度。
        progress = manager.create_progress(
            es_index="ragflow_test",
            ob_table="ragflow_test",
            total_documents=500,
        )
        progress.migrated_documents = 250
        progress.last_sort_values = ["doc_250", 1234567890]
        manager.save_progress(progress)

        # 再重新加载进度。
        loaded = manager.load_progress("ragflow_test", "ragflow_test")

        assert loaded is not None
        assert loaded.es_index == "ragflow_test"
        assert loaded.total_documents == 500
        assert loaded.migrated_documents == 250
        assert loaded.last_sort_values == ["doc_250", 1234567890]

    def test_load_nonexistent_progress(self, manager):
        """验证加载不存在的进度时返回空值。"""
        loaded = manager.load_progress("nonexistent", "nonexistent")
        assert loaded is None

    def test_delete_progress(self, manager):
        """验证可以删除进度文件。"""
        # 先创建进度记录。
        manager.create_progress(
            es_index="ragflow_delete_test",
            ob_table="ragflow_delete_test",
            total_documents=100,
        )

        # 先确认文件存在。
        assert manager.load_progress("ragflow_delete_test", "ragflow_delete_test") is not None

        # 执行删除。
        manager.delete_progress("ragflow_delete_test", "ragflow_delete_test")

        # 再确认文件已经消失。
        assert manager.load_progress("ragflow_delete_test", "ragflow_delete_test") is None

    def test_update_progress(self, manager):
        """验证可以更新进度内容。"""
        progress = manager.create_progress(
            es_index="ragflow_update",
            ob_table="ragflow_update",
            total_documents=1000,
        )

        # 更新进度数据。
        manager.update_progress(
            progress,
            migrated_count=100,
            last_sort_values=["doc_100", 9999],
            last_batch_ids=["id1", "id2", "id3"],
        )

        assert progress.migrated_documents == 100
        assert progress.last_sort_values == ["doc_100", 9999]
        assert progress.last_batch_ids == ["id1", "id2", "id3"]

    def test_update_progress_multiple_batches(self, manager):
        """验证多批次更新会累计迁移数量。"""
        progress = manager.create_progress(
            es_index="ragflow_multi",
            ob_table="ragflow_multi",
            total_documents=1000,
        )

        # 连续多次更新。
        for i in range(1, 11):
            manager.update_progress(progress, migrated_count=100)

        assert progress.migrated_documents == 1000

    def test_mark_completed(self, manager):
        """验证可以把迁移标记为完成。"""
        progress = manager.create_progress(
            es_index="ragflow_complete",
            ob_table="ragflow_complete",
            total_documents=100,
        )
        progress.migrated_documents = 100

        manager.mark_completed(progress)

        assert progress.status == "completed"

    def test_mark_failed(self, manager):
        """验证可以把迁移标记为失败。"""
        progress = manager.create_progress(
            es_index="ragflow_fail",
            ob_table="ragflow_fail",
            total_documents=100,
        )

        manager.mark_failed(progress, "Connection timeout")

        assert progress.status == "failed"
        assert progress.error_message == "Connection timeout"

    def test_mark_paused(self, manager):
        """验证可以把迁移标记为暂停。"""
        progress = manager.create_progress(
            es_index="ragflow_pause",
            ob_table="ragflow_pause",
            total_documents=1000,
        )
        progress.migrated_documents = 500

        manager.mark_paused(progress)

        assert progress.status == "paused"

    def test_can_resume_running(self, manager):
        """验证运行中的迁移允许续传。"""
        manager.create_progress(
            es_index="ragflow_resume_running",
            ob_table="ragflow_resume_running",
            total_documents=1000,
        )

        assert manager.can_resume("ragflow_resume_running", "ragflow_resume_running") is True

    def test_can_resume_paused(self, manager):
        """验证暂停的迁移允许续传。"""
        progress = manager.create_progress(
            es_index="ragflow_resume_paused",
            ob_table="ragflow_resume_paused",
            total_documents=1000,
        )
        manager.mark_paused(progress)

        assert manager.can_resume("ragflow_resume_paused", "ragflow_resume_paused") is True

    def test_can_resume_completed(self, manager):
        """验证已完成迁移不允许续传。"""
        progress = manager.create_progress(
            es_index="ragflow_resume_complete",
            ob_table="ragflow_resume_complete",
            total_documents=100,
        )
        progress.migrated_documents = 100
        manager.mark_completed(progress)

        # 已完成的迁移不应允许继续恢复。
        assert manager.can_resume("ragflow_resume_complete", "ragflow_resume_complete") is False

    def test_can_resume_nonexistent(self, manager):
        """验证不存在的迁移不能续传。"""
        assert manager.can_resume("nonexistent", "nonexistent") is False

    def test_get_resume_info(self, manager):
        """验证可以读取恢复迁移所需信息。"""
        progress = manager.create_progress(
            es_index="ragflow_info",
            ob_table="ragflow_info",
            total_documents=1000,
        )
        progress.migrated_documents = 500
        progress.last_sort_values = ["doc_500", 12345]
        progress.schema_converted = True
        progress.table_created = True
        manager.save_progress(progress)

        info = manager.get_resume_info("ragflow_info", "ragflow_info")

        assert info is not None
        assert info["migrated_documents"] == 500
        assert info["total_documents"] == 1000
        assert info["last_sort_values"] == ["doc_500", 12345]
        assert info["schema_converted"] is True
        assert info["table_created"] is True
        assert info["status"] == "running"

    def test_get_resume_info_nonexistent(self, manager):
        """验证不存在迁移时恢复信息为空。"""
        info = manager.get_resume_info("nonexistent", "nonexistent")
        assert info is None

    def test_progress_file_path(self, manager):
        """验证进度文件命名规则。"""
        manager.create_progress(
            es_index="ragflow_abc123",
            ob_table="ragflow_abc123",
            total_documents=100,
        )

        expected_file = manager.progress_dir / "ragflow_abc123_to_ragflow_abc123.json"
        assert expected_file.exists()

    def test_progress_file_content(self, manager):
        """验证进度文件 JSON 内容。"""
        progress = manager.create_progress(
            es_index="ragflow_json",
            ob_table="ragflow_json",
            total_documents=100,
        )
        progress.migrated_documents = 50
        manager.save_progress(progress)

        # 直接读取生成的进度文件。
        progress_file = manager.progress_dir / "ragflow_json_to_ragflow_json.json"
        with open(progress_file) as f:
            data = json.load(f)

        assert data["es_index"] == "ragflow_json"
        assert data["ob_table"] == "ragflow_json"
        assert data["total_documents"] == 100
        assert data["migrated_documents"] == 50
