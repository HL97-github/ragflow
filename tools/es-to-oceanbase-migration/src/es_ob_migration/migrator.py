"""
================================================================================
面向 RAGFlow 的 Elasticsearch 到 OceanBase …
================================================================================

【这个文件是干什么的？】
  面向 RAGFlow 的 Elasticsearch 到 OceanBase 迁移编排器。
  该模块把连接检查、Schema 分析、建表、批量写入、断点续传和迁移后校验串联为一条完整执行流程。
  文件中的核心对象用于驱动 CLI 工具完成从 Elasticsearch 导出数据并写入 OceanBase 的主迁移动作。
  这里关注的是迁移阶段的调度与状态流转，而不是底层数据库访问实现。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import logging
import time
from typing import Any, Callable

from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeRemainingColumn,
)

from .es_client import ESClient
from .ob_client import OBClient
from .schema import RAGFlowSchemaConverter, RAGFlowDataConverter
from .progress import ProgressManager, MigrationProgress
from .verify import MigrationVerifier

logger = logging.getLogger(__name__)
console = Console()


class ESToOceanBaseMigrator:
    """
    编排 RAGFlow 专用迁移流程。

    该迁移器针对 RAGFlow 固定数据结构设计，能够正确处理标准字段、向量列和迁移进度。
    """

    def __init__(
        self,
        es_client: ESClient,
        ob_client: OBClient,
        progress_dir: str = ".migration_progress",
    ):
        """
        初始化迁移器。

        Args:
            es_client: Elasticsearch 客户端。
            ob_client: OceanBase 客户端。
            progress_dir: 进度文件目录。
        """
        self.es_client = es_client
        self.ob_client = ob_client
        self.progress_manager = ProgressManager(progress_dir)
        self.schema_converter = RAGFlowSchemaConverter()

    def migrate(
        self,
        es_index: str,
        ob_table: str,
        batch_size: int = 1000,
        resume: bool = False,
        verify_after: bool = True,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """
        执行完整的 ES 到 OceanBase 迁移流程。

        Args:
            es_index: 源 Elasticsearch 索引名。
            ob_table: 目标 OceanBase 表名。
            batch_size: 每批迁移的文档数。
            resume: 是否从历史进度继续迁移。
            verify_after: 迁移后是否执行校验。
            on_progress: 进度回调，参数为已迁移数与总数。

        Returns:
            迁移结果字典。
        """
        start_time = time.time()
        result = {
            "success": False,
            "es_index": es_index,
            "ob_table": ob_table,
            "total_documents": 0,
            "migrated_documents": 0,
            "failed_documents": 0,
            "duration_seconds": 0,
            "verification": None,
            "error": None,
        }

        progress: MigrationProgress | None = None

        try:
            # 第 1 步：检查连接状态。
            console.print("[bold blue]Step 1: Checking connections...[/]")
            self._check_connections()

            # 第 2 步：分析 ES 索引结构。
            console.print("\n[bold blue]Step 2: Analyzing ES index...[/]")
            analysis = self._analyze_es_index(es_index)

            # 从 ES Mapping 自动识别向量维度。
            vector_size = 768  # 默认兜底维度。
            if analysis["vector_fields"]:
                vector_size = analysis["vector_fields"][0]["dimension"]
                console.print(f"  [green]Auto-detected vector dimension: {vector_size}[/]")
            else:
                console.print(f"  [yellow]No vector fields found, using default: {vector_size}[/]")
            console.print(f"  Known RAGFlow fields: {len(analysis['known_fields'])}")
            if analysis["unknown_fields"]:
                console.print(f"  [yellow]Unknown fields (will be stored in 'extra'): {analysis['unknown_fields']}[/]")

            # 第 3 步：统计总文档数。
            total_docs = self.es_client.count_documents(es_index)
            console.print(f"  Total documents: {total_docs:,}")

            result["total_documents"] = total_docs

            if total_docs == 0:
                console.print("[yellow]No documents to migrate[/]")
                result["success"] = True
                return result

            # 第 4 步：处理续传或全新开始。
            if resume and self.progress_manager.can_resume(es_index, ob_table):
                console.print("\n[bold yellow]Resuming from previous progress...[/]")
                progress = self.progress_manager.load_progress(es_index, ob_table)
                console.print(f"  Previously migrated: {progress.migrated_documents:,} documents")
            else:
                # 全新迁移前先确认目标表是否已经存在。
                if self.ob_client.table_exists(ob_table):
                    raise RuntimeError(f"Table '{ob_table}' already exists in OceanBase. Migration aborted to prevent data conflicts. Please drop the table manually or use a different table name.")

                progress = self.progress_manager.create_progress(es_index, ob_table, total_docs)

            # 第 5 步：如有必要则创建目标表。
            if not progress.table_created:
                console.print("\n[bold blue]Step 3: Creating OceanBase table...[/]")
                if not self.ob_client.table_exists(ob_table):
                    self.ob_client.create_ragflow_table(
                        table_name=ob_table,
                        vector_size=vector_size,
                        create_indexes=True,
                        create_fts_indexes=True,
                    )
                    console.print(f"  Created table '{ob_table}' with RAGFlow schema")
                else:
                    console.print(f"  Table '{ob_table}' already exists")
                    # 如有必要则补充向量列。
                    self.ob_client.add_vector_column(ob_table, vector_size)

                progress.table_created = True
                progress.indexes_created = True
                progress.schema_converted = True
                self.progress_manager.save_progress(progress)

            # 第 6 步：迁移数据。
            console.print("\n[bold blue]Step 4: Migrating data...[/]")
            data_converter = RAGFlowDataConverter()

            migrated = self._migrate_data(
                es_index=es_index,
                ob_table=ob_table,
                data_converter=data_converter,
                progress=progress,
                batch_size=batch_size,
                on_progress=on_progress,
            )

            result["migrated_documents"] = migrated
            result["failed_documents"] = progress.failed_documents

            # 第 7 步：标记迁移完成。
            self.progress_manager.mark_completed(progress)

            # 第 8 步：按需执行校验。
            if verify_after:
                console.print("\n[bold blue]Step 5: Verifying migration...[/]")
                verifier = MigrationVerifier(self.es_client, self.ob_client)
                verification = verifier.verify(es_index, ob_table, primary_key="id")
                result["verification"] = {
                    "passed": verification.passed,
                    "message": verification.message,
                    "es_count": verification.es_count,
                    "ob_count": verification.ob_count,
                    "sample_match_rate": verification.sample_match_rate,
                }
                console.print(verifier.generate_report(verification))

            result["success"] = True
            result["duration_seconds"] = time.time() - start_time

            console.print(
                f"\n[bold green]Migration completed successfully![/]"
                f"\n  Total: {result['total_documents']:,} documents"
                f"\n  Migrated: {result['migrated_documents']:,} documents"
                f"\n  Failed: {result['failed_documents']:,} documents"
                f"\n  Duration: {result['duration_seconds']:.1f} seconds"
            )

        except KeyboardInterrupt:
            console.print("\n[bold yellow]Migration interrupted by user[/]")
            if progress:
                self.progress_manager.mark_paused(progress)
            result["error"] = "Interrupted by user"

        except Exception as e:
            logger.exception("Migration failed")
            if progress:
                self.progress_manager.mark_failed(progress, str(e))
            result["error"] = str(e)
            console.print(f"\n[bold red]Migration failed: {e}[/]")

        return result

    def _check_connections(self):
        """校验 ES 与 OceanBase 的连接是否可用。"""
        # 检查 ES。
        es_health = self.es_client.health_check()
        if es_health.get("status") not in ("green", "yellow"):
            raise RuntimeError(f"ES cluster unhealthy: {es_health}")
        console.print(f"  ES cluster status: {es_health.get('status')}")

        # 检查 OceanBase。
        if not self.ob_client.health_check():
            raise RuntimeError("OceanBase connection failed")

        ob_version = self.ob_client.get_version()
        console.print(f"  OceanBase connection: OK (version: {ob_version})")

    def _analyze_es_index(self, es_index: str) -> dict[str, Any]:
        """分析 ES 索引结构与 RAGFlow Schema 的匹配情况。"""
        es_mapping = self.es_client.get_index_mapping(es_index)
        return self.schema_converter.analyze_es_mapping(es_mapping)

    def _migrate_data(
        self,
        es_index: str,
        ob_table: str,
        data_converter: RAGFlowDataConverter,
        progress: MigrationProgress,
        batch_size: int,
        on_progress: Callable[[int, int], None] | None,
    ) -> int:
        """按批次迁移数据。"""
        total = progress.total_documents
        migrated = progress.migrated_documents

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as pbar:
            task = pbar.add_task(
                "Migrating...",
                total=total,
                completed=migrated,
            )

            batch_count = 0
            for batch in self.es_client.scroll_documents(es_index, batch_size):
                batch_count += 1

                # 先把一批 ES 文档转换为 OceanBase 行格式。
                ob_rows = data_converter.convert_batch(batch)

                # 再批量写入 OceanBase。
                try:
                    inserted = self.ob_client.insert_batch(ob_table, ob_rows)
                    migrated += inserted

                    # 更新迁移进度。
                    last_ids = [doc.get("_id", doc.get("id", "")) for doc in batch]
                    self.progress_manager.update_progress(
                        progress,
                        migrated_count=inserted,
                        last_batch_ids=last_ids,
                    )

                    # 刷新进度条。
                    pbar.update(task, completed=migrated)

                    # 触发外部进度回调。
                    if on_progress:
                        on_progress(migrated, total)

                    # 定期打印日志，避免输出过于频繁。
                    if batch_count % 10 == 0:
                        logger.info(f"Migrated {migrated:,}/{total:,} documents")

                except Exception as e:
                    logger.error(f"Batch insert failed: {e}")
                    progress.failed_documents += len(batch)
                    # 当前批次失败后继续处理下一批。

        return migrated

    def get_schema_preview(self, es_index: str) -> dict[str, Any]:
        """
        在不执行迁移的情况下获取 Schema 预览。

        Args:
            es_index: Elasticsearch 索引名。

        Returns:
            Schema 分析结果。
        """
        es_mapping = self.es_client.get_index_mapping(es_index)
        analysis = self.schema_converter.analyze_es_mapping(es_mapping)
        column_defs = self.schema_converter.get_column_definitions()

        return {
            "es_index": es_index,
            "es_mapping": es_mapping,
            "analysis": analysis,
            "ob_columns": column_defs,
            "vector_fields": self.schema_converter.get_vector_fields(),
            "total_columns": len(column_defs),
        }

    def get_data_preview(
        self,
        es_index: str,
        sample_size: int = 5,
        kb_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        获取用于预览的 ES 示例文档。

        Args:
            es_index: ES 索引名。
            sample_size: 示例数量。
            kb_id: 可选的知识库过滤条件。
        """
        query = None
        if kb_id:
            query = {"term": {"kb_id": kb_id}}
        return self.es_client.get_sample_documents(es_index, sample_size, query=query)

    def list_knowledge_bases(self, es_index: str) -> list[str]:
        """
        列出 ES 索引中的全部知识库 ID。

        Args:
            es_index: ES 索引名。

        Returns:
            `kb_id` 列表。
        """
        try:
            agg_result = self.es_client.aggregate_field(es_index, "kb_id")
            return [bucket["key"] for bucket in agg_result.get("buckets", [])]
        except Exception as e:
            logger.warning(f"Failed to list knowledge bases: {e}")
            return []
