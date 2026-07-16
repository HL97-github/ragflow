#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
提供一个可分阶段执行的 MySQL 数据迁移脚本，用来把历史表中的模型与配置数…
================================================================================

【这个文件是干什么的？】
  提供一个可分阶段执行的 MySQL 数据迁移脚本，用来把历史表中的模型与配置数据迁移到新的表结构，并支持干跑、只建表、正式执行和数据库版本标记。

【在项目中的角色】
  它是发布与升级流程中的离线运维脚本，绕开业务服务层直接连接数据库，负责补齐表结构、搬运历史数据并记录迁移版本。

【几个初学者需要知道的概念】
  dry run：只检查和统计，不真正写入数据库。
  stage：把一次大迁移拆成多个可独立执行的步骤，便于分批验证。
  information_schema：MySQL 自带的元数据库，可用来查询表、列和类型信息。
  幂等：脚本重复执行时，应尽量避免重复插入或重复修改同一批数据。

【谁调用它？】
  通常由开发者、运维人员或发布脚本在命令行里直接执行 `python tools/scripts/mysql_migration.py ...`。
================================================================================
"""


import argparse
import json
import logging
import os
import sys
import time
import uuid

from packaging.version import InvalidVersion, Version
from peewee import (
    CharField,
    IntegerField,
    BigIntegerField,
    DateTimeField,
    MySQLDatabase,
    Model,
    PrimaryKeyField,
    TextField,
)
from playhouse.migrate import MySQLMigrator

# 把项目根目录加入导入路径，方便直接运行脚本时解析仓库内模块。
PROJECT_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_BASE)

# 配置日志输出格式与级别。
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


MIGRATION_DB_VERSION_MARKER = "mysql_migration.database.version"


class MigrationConfig:
    """封装 MySQL 连接参数，并提供从配置文件读取参数的能力。"""

    def __init__(self, host: str = "localhost", port: int = 3306, user: str = "root", password: str = "", database: str = "rag_flow"):
        """初始化 MySQL 连接配置对象。"""
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database

    @classmethod
    def from_config_file(cls, config_path: str) -> "MigrationConfig":
        """从 YAML 配置文件读取数据库连接参数，并在失败时回退到默认值。"""
        try:
            from ruamel.yaml import YAML

            yaml = YAML(typ="safe", pure=True)

            with open(config_path, "r") as f:
                config = yaml.load(f)

            # 优先尝试读取数据库配置块。
            db_config = config.get("database", config.get("mysql", {}))

            return cls(
                host=db_config.get("host", "localhost"),
                port=db_config.get("port", 3306),
                user=db_config.get("user", "root"),
                password=db_config.get("password", ""),
                database=db_config.get("name", db_config.get("database", "rag_flow")),
            )
        except Exception as e:
            logger.warning(f"Failed to load config file: {e}, using defaults")
            return cls()


class MigrationStats:
    """记录整次迁移执行过程中的阶段统计、耗时和处理行数。"""

    def __init__(self):
        """初始化迁移统计容器。"""
        self.tables_operated = []
        self.rows_processed = 0
        self.start_time = None
        self.end_time = None
        self.stage_stats = []

    def start(self):
        """记录迁移开始时间。"""
        self.start_time = time.time()

    def end(self):
        """记录迁移结束时间。"""
        self.end_time = time.time()

    def add_stage_stats(self, stage_name: str, tables: list, rows: int, duration: float):
        """累积单个迁移阶段的表、行数和耗时统计。"""
        self.stage_stats.append({"stage": stage_name, "tables": tables, "rows": rows, "duration": duration})
        self.tables_operated.extend(tables)
        self.rows_processed += rows

    def print_summary(self):
        """把本次迁移的汇总信息输出到日志。"""
        duration = self.end_time - self.start_time if self.end_time and self.start_time else 0
        logger.info("=" * 60)
        logger.info("Migration Summary")
        logger.info("=" * 60)
        logger.info(f"Total Duration: {duration:.2f}s")
        logger.info(f"Total Rows Processed: {self.rows_processed}")
        logger.info(f"Tables Operated: {', '.join(set(self.tables_operated))}")
        logger.info("-" * 60)
        logger.info("Stage Details:")
        for stat in self.stage_stats:
            logger.info(f"  [{stat['stage']}] Tables: {', '.join(stat['tables'])}, Rows: {stat['rows']}, Duration: {stat['duration']:.2f}s")
        logger.info("=" * 60)


class MigrationDatabase:
    """封装迁移过程中用到的 MySQL 连接、元数据查询和版本标记写入能力。"""

    def __init__(self, config: MigrationConfig):
        """根据配置创建数据库连接与 Peewee 迁移器。"""
        self.config = config
        self.db = MySQLDatabase(config.database, host=config.host, port=config.port, user=config.user, password=config.password, charset="utf8mb4")
        self.migrator = MySQLMigrator(self.db)

    def connect(self):
        """建立到目标 MySQL 数据库的连接。"""
        self.db.connect()
        logger.info(f"Connected to MySQL database: {self.config.database}")

    def close(self):
        """关闭数据库连接。"""
        if not self.db.is_closed():
            self.db.close()
            logger.info("Database connection closed")

    def execute_sql(self, sql: str, params=None):
        """执行原始 SQL，并把参数透传给底层数据库连接。"""
        return self.db.execute_sql(sql, params)

    def table_exists(self, table_name: str) -> bool:
        """检查指定表是否已经存在。"""
        cursor = self.execute_sql("SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = %s AND table_name = %s", (self.config.database, table_name))
        return cursor.fetchone()[0] > 0

    def column_exists(self, table_name: str, column_name: str) -> bool:
        """检查指定字段是否已经存在。"""
        cursor = self.execute_sql("SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = %s AND table_name = %s AND column_name = %s", (self.config.database, table_name, column_name))
        return cursor.fetchone()[0] > 0

    def get_column_type(self, table_name: str, column_name: str) -> str | None:
        """读取字段在 information_schema 中登记的 `DATA_TYPE`。"""
        cursor = self.execute_sql("SELECT DATA_TYPE FROM information_schema.columns WHERE table_schema = %s AND table_name = %s AND column_name = %s", (self.config.database, table_name, column_name))
        row = cursor.fetchone()
        return row[0] if row else None

    def get_system_setting_value(self, name: str) -> str | None:
        """从 `system_settings` 表中读取指定系统设置项的值。"""
        if not self.table_exists("system_settings"):
            logger.info("Table 'system_settings' does not exist, migration marker is unavailable")
            return None
        cursor = self.execute_sql(
            "SELECT `value` FROM `system_settings` WHERE `name` = %s",
            (name,),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def upsert_system_setting(self, name: str, value: str, source: str = "migration", data_type: str = "string"):
        """向 `system_settings` 写入或更新一个系统设置项。"""
        if not self.table_exists("system_settings"):
            logger.warning("Table 'system_settings' does not exist, migration marker was not saved")
            return

        current_ts = int(time.time())
        self.execute_sql(
            """
            INSERT INTO `system_settings`
            (`name`, `source`, `data_type`, `value`, `create_time`, `create_date`, `update_time`, `update_date`)
            VALUES (%s, %s, %s, %s, %s, FROM_UNIXTIME(%s), %s, FROM_UNIXTIME(%s))
            ON DUPLICATE KEY UPDATE
              `source` = VALUES(`source`),
              `data_type` = VALUES(`data_type`),
              `value` = VALUES(`value`),
              `update_time` = VALUES(`update_time`),
              `update_date` = VALUES(`update_date`)
            """,
            (
                name,
                source,
                data_type,
                value,
                current_ts * 1000,
                current_ts,
                current_ts * 1000,
                current_ts,
            ),
        )

    def get_database_version(self) -> str | None:
        """读取数据库当前记录的迁移版本标记。"""
        return self.get_system_setting_value(MIGRATION_DB_VERSION_MARKER)

    def set_database_version(self, version: str):
        """写入数据库迁移版本标记。"""
        self.upsert_system_setting(MIGRATION_DB_VERSION_MARKER, version)


def parse_migration_version(version: str | None) -> Version | None:
    """把版本字符串规范化并解析为可比较的 `Version` 对象。"""
    if not version:
        return None
    normalized = version.strip()
    if normalized.startswith(("v", "V")):
        normalized = normalized[1:]
    try:
        return Version(normalized)
    except InvalidVersion:
        logger.warning("Invalid migration version format: %s", version)
        return None


def should_skip_migration(current_db_version: str | None, target_version: str) -> bool:
    """根据当前数据库版本与目标版本判断是否可以跳过迁移。"""
    current = parse_migration_version(current_db_version)
    target = parse_migration_version(target_version)
    if current is None or target is None:
        return False
    return current >= target


# 为迁移过程声明最小模型定义，不直接依赖 `api.db.db_models`。
class BaseModel(Model):
    """为迁移用模型提供公共时间字段定义。"""

    create_time = BigIntegerField(null=True, index=True)
    create_date = DateTimeField(null=True, index=True)
    update_time = BigIntegerField(null=True, index=True)
    update_date = DateTimeField(null=True, index=True)

    class Meta:
        """声明该基类的元信息容器。"""
        database = None  # Will be set dynamically


class TenantLLM(BaseModel):
    """描述旧表 `tenant_llm` 的迁移用模型。"""

    id = PrimaryKeyField()
    tenant_id = CharField(max_length=32, null=False, index=True)
    llm_factory = CharField(max_length=128, null=False, index=True)
    model_type = CharField(max_length=128, null=True, index=True)
    llm_name = CharField(max_length=128, null=True, default="", index=True)
    api_key = TextField(null=True)
    api_base = CharField(max_length=255, null=True)
    max_tokens = IntegerField(default=8192, index=True)
    used_tokens = IntegerField(default=0, index=True)
    status = CharField(max_length=1, null=False, default="1", index=True)

    class Meta:
        """声明 `tenant_llm` 表的元信息。"""
        table_name = "tenant_llm"
        database = None


class TenantModelProvider(BaseModel):
    """描述目标表 `tenant_model_provider` 的迁移用模型。"""

    id = CharField(max_length=32, primary_key=True)
    provider_name = CharField(max_length=128, null=False, index=True)
    tenant_id = CharField(max_length=32, null=False, index=True)

    class Meta:
        """声明 `tenant_model_provider` 表的元信息。"""
        table_name = "tenant_model_provider"
        database = None


class MigrationStage:
    """定义所有迁移阶段共用的接口、状态和默认行为。"""

    name = "base_stage"
    description = "Base migration stage"
    source_tables = []
    target_tables = []

    def __init__(self, db: MigrationDatabase, dry_run: bool = True, create_table_only: bool = False):
        """初始化阶段对象，并记录运行模式开关。"""
        self.db = db
        self.dry_run = dry_run
        self.create_table_only = create_table_only
        self._noop_completes_migration = False

    def check(self) -> bool:
        """检查当前阶段是否需要执行迁移。"""
        raise NotImplementedError

    def execute(self) -> tuple[int, list]:
        """执行当前阶段的迁移，并返回“影响行数、涉及表列表”。"""
        raise NotImplementedError

    def create_target_table(self):
        """创建目标表；默认实现留给子类按需覆写。"""
        pass

    def mark_noop_completes_migration(self):
        """标记“虽然未执行写入，但该阶段已视为完成”。"""
        self._noop_completes_migration = True

    def noop_completes_migration(self) -> bool:
        """返回当前阶段是否被标记为“空操作也算完成”。"""
        return self._noop_completes_migration


class TenantModelProviderStage(MigrationStage):
    """把旧表 `tenant_llm` 中的 provider 信息迁移到 `tenant_model_provider`。"""

    name = "tenant_model_provider"
    description = "Migrate tenant_llm.llm_factory to tenant_model_provider.provider_name"
    source_tables = ["tenant_llm"]
    target_tables = ["tenant_model_provider"]

    def current_timestamp(self) -> int:
        """返回当前 Unix 时间戳（秒）。"""
        return int(time.time())

    def generate_uuid(self) -> str:
        """生成 32 位 UUID 字符串，作为新记录主键。"""
        return uuid.uuid1().hex

    def check(self) -> bool:
        """检查 provider 迁移阶段是否需要执行。"""
        # 先确认源表是否存在。
        if not self.db.table_exists("tenant_llm"):
            logger.warning("Source table 'tenant_llm' does not exist")
            return False

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model_provider' does not exist. Use --execute to create and populate the table.")
                return False
            logger.info("Target table 'tenant_model_provider' does not exist, will create")
            return True

        # 检查当前是否还有待迁移的数据。
        cursor = self.db.execute_sql(
            "SELECT COUNT(*) FROM tenant_llm t1 WHERE NOT EXISTS (  SELECT 1 FROM tenant_model_provider t2   WHERE t2.tenant_id = t1.tenant_id AND t2.provider_name = t1.llm_factory)"
        )
        count = cursor.fetchone()[0]

        if count == 0:
            self.mark_noop_completes_migration()
            logger.info("No new data to migrate from tenant_llm to tenant_model_provider")
            return False

        logger.info(f"Found {count} rows to migrate from tenant_llm to tenant_model_provider")
        return True

    def execute(self) -> tuple[int, list]:
        """执行 provider 表的数据迁移或建表流程。"""
        current_ts = self.current_timestamp()
        rows_inserted = 0

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model_provider' does not exist. Use --execute to create and populate the table.")
                return 0, []
            logger.info("Target table 'tenant_model_provider' does not exist, will create")
            self.create_target_table()

        # 如果只建表，则跳过数据迁移。
        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] Target table created/verified, skipping data migration")
            return 0, self.target_tables

        # 查询目标表中尚不存在的唯一 `tenant_id` / `llm_factory` 组合。
        cursor = self.db.execute_sql(
            "SELECT DISTINCT tenant_id, llm_factory FROM tenant_llm t1 "
            "WHERE NOT EXISTS ("
            "  SELECT 1 FROM tenant_model_provider t2 "
            "  WHERE t2.tenant_id = t1.tenant_id AND t2.provider_name = t1.llm_factory"
            ")"
        )

        records = cursor.fetchall()

        if not records:
            logger.info("No records to migrate")
            return 0, []

        logger.info(f"Migrating {len(records)} unique tenant_id/llm_factory pairs...")

        if self.dry_run:
            logger.info(f"[DRY RUN] Would insert {len(records)} records")
            return len(records), self.target_tables

        # 使用参数化 SQL 分批插入，避免引号转义问题和注入风险。
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            placeholders = []
            params = []
            for tenant_id, llm_factory in batch:
                record_id = self.generate_uuid()
                placeholders.append("(%s, %s, %s, %s, FROM_UNIXTIME(%s), %s, FROM_UNIXTIME(%s))")
                params.extend(
                    [
                        record_id,
                        llm_factory,
                        tenant_id,
                        current_ts * 1000,
                        current_ts,
                        current_ts * 1000,
                        current_ts,
                    ]
                )
            insert_sql = f"""
                INSERT INTO tenant_model_provider
                (id, provider_name, tenant_id, create_time, create_date, update_time, update_date)
                VALUES {", ".join(placeholders)}
            """
            self.db.execute_sql(insert_sql, params)
            rows_inserted += len(batch)
            logger.info(f"Inserted batch {i // batch_size + 1}: {len(batch)} records")

        return rows_inserted, self.target_tables

    def create_target_table(self):
        """创建 `tenant_model_provider` 目标表。"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS tenant_model_provider (
            id VARCHAR(32) NOT NULL PRIMARY KEY,
            provider_name VARCHAR(128) NOT NULL,
            tenant_id VARCHAR(32) NOT NULL,
            create_time BIGINT,
            create_date DATETIME,
            update_time BIGINT,
            update_date DATETIME,
            INDEX idx_provider_name (provider_name),
            INDEX idx_tenant_id (tenant_id),
            UNIQUE INDEX idx_tenant_provider_unique (tenant_id, provider_name)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        self.db.execute_sql(create_sql)
        logger.info("Created tenant_model_provider table")


class TenantModelInstanceStage(MigrationStage):
    """把旧表 `tenant_llm` 中的实例级配置迁移到 `tenant_model_instance`。"""

    name = "tenant_model_instance"
    description = "Migrate tenant_llm to tenant_model_instance with provider_id lookup"
    source_tables = ["tenant_llm", "tenant_model_provider"]
    target_tables = ["tenant_model_instance"]

    def current_timestamp(self) -> int:
        """返回当前 Unix 时间戳（秒）。"""
        return int(time.time())

    def generate_uuid(self) -> str:
        """生成 32 位 UUID 字符串，作为新记录主键。"""
        return uuid.uuid1().hex

    def check(self) -> bool:
        """检查实例迁移阶段是否需要执行。"""
        # 先确认源表是否存在。
        if not self.db.table_exists("tenant_llm"):
            logger.warning("Source table 'tenant_llm' does not exist")
            return False

        # 检查依赖表 `tenant_model_provider` 是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            if self.dry_run:
                logger.info("[DRY RUN] Dependency table 'tenant_model_provider' does not exist. Run 'tenant_model_provider' stage first or use --execute.")
                return False
            logger.warning("Dependency table 'tenant_model_provider' does not exist. Please run 'tenant_model_provider' stage first.")
            return False

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model_instance"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model_instance' does not exist. Use --execute to create and populate the table.")
                return False
            logger.info("Target table 'tenant_model_instance' does not exist, will create")
            return True

        # 检查当前是否还有待迁移的数据。
        cursor = self.db.execute_sql(
            "SELECT COUNT(*) FROM ("
            "  SELECT tl.tenant_id, tl.llm_factory, tl.api_key, tmp.id as provider_id "
            "  FROM tenant_llm tl "
            "  INNER JOIN tenant_model_provider tmp ON tmp.tenant_id = tl.tenant_id AND tmp.provider_name = tl.llm_factory "
            "  WHERE NOT EXISTS ("
            "    SELECT 1 FROM tenant_model_instance tmi "
            "    WHERE tmi.provider_id = tmp.id AND tmi.api_key = tl.api_key"
            "  ) "
            "  GROUP BY tl.tenant_id, tl.llm_factory, tl.api_key, tmp.id"
            ") AS distinct_records"
        )
        count = cursor.fetchone()[0]

        if count == 0:
            self.mark_noop_completes_migration()
            logger.info("No new data to migrate from tenant_llm to tenant_model_instance")
            return False

        logger.info(f"Found {count} rows to migrate from tenant_llm to tenant_model_instance")
        return True

    def execute(self) -> tuple[int, list]:
        """执行实例表的数据迁移，并处理 provider 依赖。"""
        current_ts = self.current_timestamp()
        rows_inserted = 0

        # 检查依赖表 `tenant_model_provider` 是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            logger.error("Dependency table 'tenant_model_provider' does not exist. Please run 'tenant_model_provider' stage first.")
            return 0, []

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model_instance"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model_instance' does not exist. Use --execute to create and populate the table.")
                return 0, []
            logger.info("Target table 'tenant_model_instance' does not exist, will create")
            self.create_target_table()

        # 如果只建表，则跳过数据迁移。
        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] Target table created/verified, skipping data migration")
            return 0, self.target_tables

        # 读取旧表记录，并同时解析对应的 `provider_id`。
        # 按 `tenant_id`、`llm_factory`、`api_key` 分组，得到唯一实例记录。
        # 其中 `instance_name` 固定为默认值，`provider_id` 来自 provider 表，`api_key` 来自旧表。
        cursor = self.db.execute_sql(
            "SELECT tl.tenant_id, tl.llm_factory, tl.api_key, MAX(tl.status) as status, tmp.id as provider_id "
            "FROM tenant_llm tl "
            "INNER JOIN tenant_model_provider tmp ON tmp.tenant_id = tl.tenant_id AND tmp.provider_name = tl.llm_factory "
            "WHERE NOT EXISTS ("
            "  SELECT 1 FROM tenant_model_instance tmi "
            "  WHERE tmi.provider_id = tmp.id AND tmi.api_key = tl.api_key"
            ") "
            "GROUP BY tl.tenant_id, tl.llm_factory, tl.api_key, tmp.id"
        )

        records = cursor.fetchall()

        if not records:
            logger.info("No records to migrate")
            return 0, []

        # 对仅在 `is_tools` 编码上不同的 `api_key` 记录做去重。
        # 当 `_encode_api_key_config` 把普通 `api_key` 包装成 `{"api_key": "...", "is_tools": true/false}` 时，
        # 同一 provider 下的多条 `tenant_llm` 记录可能在语义上使用同一个 `api_key`，
        # 只是 `is_tools` 字段不同，因此比较时先去掉该字段再合并。
        records = self._dedup_api_key_records(records)

        logger.info(f"Migrating {len(records)} tenant_model_instance records...")

        if self.dry_run:
            logger.info(f"[DRY RUN] Would insert {len(records)} records")
            for tenant_id, llm_factory, api_key, status, provider_id in records[:5]:
                logger.info(f"  instance_name=default, provider_id={provider_id}, api_key=***")
            if len(records) > 5:
                logger.info(f"  ... and {len(records) - 5} more records")
            return len(records), self.target_tables

        # 按批次写入记录。
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            values = []
            for tenant_id, llm_factory, api_key, status, provider_id in batch:
                record_id = self.generate_uuid()
                instance_name = "default"
                api_key_escaped = api_key.replace("'", "''") if api_key else ""
                status_val = "active" if status in ["1", "active", "enable"] else "inactive"
                values.append(
                    f"('{record_id}', '{instance_name}', '{provider_id}', "
                    f"'{api_key_escaped}', '{status_val}', "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}), "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}))"
                )

            insert_sql = f"""
                INSERT INTO tenant_model_instance
                (id, instance_name, provider_id, api_key, status, create_time, create_date, update_time, update_date)
                VALUES {", ".join(values)}
            """
            self.db.execute_sql(insert_sql)
            rows_inserted += len(batch)
            logger.info(f"Inserted batch {i // batch_size + 1}: {len(batch)} records")

        return rows_inserted, self.target_tables

    @staticmethod
    def _strip_is_tools_from_api_key(api_key: str) -> str:
        """去掉 `api_key` 配置里仅用于比较时无关的 `is_tools` 字段。"""
        if not api_key:
            return api_key

        try:
            parsed = json.loads(api_key)
        except (json.JSONDecodeError, TypeError, ValueError):
            return api_key

        if not isinstance(parsed, dict):
            return api_key

        # 情况 2：`{"api_key": "...", "is_tools": true/false}` 这种仅包一层的结构。
        if set(parsed.keys()) <= {"api_key", "is_tools"}:
            return parsed.get("api_key", "")

        # 情况 3：provider 自定义 JSON 结构上额外挂了 `is_tools`。
        if "is_tools" in parsed:
            payload = {k: v for k, v in parsed.items() if k != "is_tools"}
            return json.dumps(payload, sort_keys=True)

        # 如果本来就是不含 `is_tools` 的 JSON 字典，则直接按原意返回。
        return json.dumps(parsed, sort_keys=True)

    def _dedup_api_key_records(self, records: list) -> list:
        """按规范化后的 `api_key` 对候选实例记录做去重。"""
        from collections import defaultdict

        groups = defaultdict(list)
        for rec in records:
            tenant_id, llm_factory, api_key, status, provider_id = rec
            groups[(tenant_id, llm_factory, provider_id)].append(rec)

        deduped = []
        dup_count = 0
        for (tenant_id, llm_factory, provider_id), group in groups.items():
            if len(group) <= 1:
                deduped.extend(group)
                continue

            # 同一分组内如果有多条记录，则继续按规范化后的 `api_key` 去重。
            seen = {}  # canonical_key -> first record
            for rec in group:
                _, _, api_key, _, _ = rec
                canonical = self._strip_is_tools_from_api_key(api_key)
                if canonical not in seen:
                    seen[canonical] = rec
                else:
                    dup_count += 1
                    logger.debug(f"Dedup api_key for tenant={tenant_id}, factory={llm_factory}, provider={provider_id}: keeping '{api_key[:20]}...', dropping '{seen[canonical][2][:20]}...'")
            deduped.extend(seen.values())

        if dup_count > 0:
            logger.info(f"Deduplicated {dup_count} api_key records (is_tools-only differences)")

        return deduped

    def create_target_table(self):
        """创建 `tenant_model_instance` 目标表。"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS tenant_model_instance (
            id VARCHAR(32) NOT NULL PRIMARY KEY,
            instance_name VARCHAR(128) NOT NULL,
            provider_id VARCHAR(32) NOT NULL,
            api_key VARCHAR(512) NOT NULL,
            status VARCHAR(32) DEFAULT 'active',
            extra VARCHAR(512) DEFAULT '{}',
            create_time BIGINT,
            create_date DATETIME,
            update_time BIGINT,
            update_date DATETIME,
            INDEX idx_provider_id (provider_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        self.db.execute_sql(create_sql)
        logger.info("Created tenant_model_instance table")


class TenantModelStage(MigrationStage):
    """把旧表 `tenant_llm` 中的模型级数据迁移到 `tenant_model`。"""

    name = "tenant_model"
    description = "Migrate tenant_llm to tenant_model (status='0' records, plus status='1' for empty-llm factories)"
    source_tables = ["tenant_llm", "tenant_model_provider", "tenant_model_instance"]
    target_tables = ["tenant_model"]

    @staticmethod
    def _get_empty_llm_factories() -> list[str]:
        """读取配置中 `llm` 列表为空的工厂名称。"""
        conf_path = os.path.join(PROJECT_BASE, "conf", "llm_factories.json")
        with open(conf_path, "r") as f:
            data = json.load(f)
        factories = []
        for key, items in data.items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        llm = item.get("llm")
                        if isinstance(llm, list) and len(llm) == 0:
                            factories.append(item["name"])
        return factories

    def _build_status_condition(self) -> str:
        """构造筛选待迁移模型记录所需的状态条件。"""
        empty_factories = self._get_empty_llm_factories()
        if empty_factories:
            placeholders = ", ".join(f"'{f}'" for f in empty_factories)
            return f"(tl.status = '0' OR (tl.status = '1' AND tl.llm_factory IN ({placeholders})))"
        return "tl.status = '0'"

    def current_timestamp(self) -> int:
        """返回当前 Unix 时间戳（秒）。"""
        return int(time.time())

    def generate_uuid(self) -> str:
        """生成 32 位 UUID 字符串，作为新记录主键。"""
        return uuid.uuid1().hex

    def check(self) -> bool:
        """检查模型迁移阶段是否需要执行。"""
        # 先确认源表是否存在。
        if not self.db.table_exists("tenant_llm"):
            logger.warning("Source table 'tenant_llm' does not exist")
            return False

        # 检查依赖表 `tenant_model_provider` 是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            if self.dry_run:
                logger.info("[DRY RUN] Dependency table 'tenant_model_provider' does not exist. Run 'tenant_model_provider' stage first or use --execute.")
                return False
            logger.warning("Dependency table 'tenant_model_provider' does not exist. Please run 'tenant_model_provider' stage first.")
            return False

        # 检查依赖表 `tenant_model_instance` 是否存在。
        if not self.db.table_exists("tenant_model_instance"):
            if self.dry_run:
                logger.info("[DRY RUN] Dependency table 'tenant_model_instance' does not exist. Run 'tenant_model_instance' stage first or use --execute.")
                return False
            logger.warning("Dependency table 'tenant_model_instance' does not exist. Please run 'tenant_model_instance' stage first.")
            return False

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model' does not exist. Use --execute to create and populate the table.")
                return False
            logger.info("Target table 'tenant_model' does not exist, will create")
            return True

        status_condition = self._build_status_condition()

        # 检查当前是否还有待迁移的数据。
        # 不能直接用 `api_key` 把 `tenant_model_instance` 连表，原因是实例阶段
        # 已经对 `api_key` 做过去除 `is_tools` 的去重，单纯的 SQL 相等比较
        # 可能匹配不到被合并过的记录，所以这里只能先按 provider 级别统计。
        cursor = self.db.execute_sql(
            f"SELECT COUNT(*) FROM ("
            f"  SELECT tl.id "
            f"  FROM tenant_llm tl "
            f"  INNER JOIN tenant_model_provider tmp ON tmp.tenant_id = tl.tenant_id AND tmp.provider_name = tl.llm_factory "
            f"  WHERE {status_condition} "
            f") AS source_records"
        )
        count = cursor.fetchone()[0]

        if count == 0:
            self.mark_noop_completes_migration()
            logger.info("No new data to migrate from tenant_llm to tenant_model")
            return False

        logger.info(f"Found {count} rows to migrate from tenant_llm to tenant_model")
        return True

    def execute(self) -> tuple[int, list]:
        """执行模型表的数据迁移，并解析实例映射关系。"""
        current_ts = self.current_timestamp()
        rows_inserted = 0

        # 检查依赖表 `tenant_model_provider` 是否存在。
        if not self.db.table_exists("tenant_model_provider"):
            logger.error("Dependency table 'tenant_model_provider' does not exist. Please run 'tenant_model_provider' stage first.")
            return 0, []

        # 检查依赖表 `tenant_model_instance` 是否存在。
        if not self.db.table_exists("tenant_model_instance"):
            logger.error("Dependency table 'tenant_model_instance' does not exist. Please run 'tenant_model_instance' stage first.")
            return 0, []

        # 再确认目标表是否存在。
        if not self.db.table_exists("tenant_model"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model' does not exist. Use --execute to create and populate the table.")
                return 0, []
            logger.info("Target table 'tenant_model' does not exist, will create")
            self.create_target_table()

        # 如果只建表，则跳过数据迁移。
        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] Target table created/verified, skipping data migration")
            return 0, self.target_tables

        status_condition = self._build_status_condition()

        # 把 `tenant_model_instance` 全量读入内存，后面用 Python 做规范化匹配。
        # 这里同样不能在 SQL 里直接按 `api_key` 连表，因为实例阶段已经做过去重。
        # 去掉 `is_tools` 后，原始字符串相等关系不再可靠，
        # 否则会漏掉已在去重阶段被合并的实例记录。
        instance_lookup = self._build_instance_lookup()

        # 读取旧表记录，并同时解析对应的 `provider_id`。
        # 迁移 `status=0` 的记录，以及空 `llm` 工厂中 `status=1` 的记录。
        cursor = self.db.execute_sql(
            f"SELECT tl.id, tl.llm_name, tmp.id as provider_id, "
            f"       tl.model_type, tl.status, tl.api_key "
            f"FROM tenant_llm tl "
            f"INNER JOIN tenant_model_provider tmp ON tmp.tenant_id = tl.tenant_id AND tmp.provider_name = tl.llm_factory "
            f"WHERE {status_condition} "
            f"AND NOT EXISTS ("
            f"  SELECT 1 FROM tenant_model tm "
            f"  WHERE tm.provider_id = tmp.id AND tm.model_name = tl.llm_name"
            f")"
        )

        records = cursor.fetchall()

        if not records:
            logger.info("No records to migrate")
            return 0, []

        # 使用 Python 层的规范化匹配，为每条记录解析出 `instance_id`。
        resolved_records = self._resolve_instance_ids(records, instance_lookup)

        if not resolved_records:
            logger.info("No records with matching instance_id to migrate")
            return 0, []

        logger.info(f"Migrating {len(resolved_records)} tenant_model records...")

        if self.dry_run:
            logger.info(f"[DRY RUN] Would insert {len(resolved_records)} records")
            for source_id, llm_name, provider_id, instance_id, model_type, status, api_key in resolved_records[:5]:
                logger.info(f"  model_name={llm_name}, provider_id={provider_id}, instance_id={instance_id}, model_type={model_type}")
            if len(resolved_records) > 5:
                logger.info(f"  ... and {len(resolved_records) - 5} more records")
            return len(resolved_records), self.target_tables

        # 按批次写入记录。
        batch_size = 100
        for i in range(0, len(resolved_records), batch_size):
            batch = resolved_records[i : i + batch_size]
            values = []
            for source_id, llm_name, provider_id, instance_id, model_type, status, api_key in batch:
                record_id = self.generate_uuid()
                model_name_escaped = llm_name.replace("'", "''") if llm_name else ""
                model_type_escaped = model_type.replace("'", "''") if model_type else ""
                status_val = "active" if status in ["1", "active", "enable"] else "inactive"
                # 从 `api_key` 的 JSON 配置中提取 `is_tools`，转存到 `extra` 字段。
                extra = self._extract_extra_from_api_key(api_key)
                extra_escaped = extra.replace("'", "''") if extra else "{}"
                values.append(
                    f"('{record_id}', '{model_name_escaped}', '{provider_id}', "
                    f"'{instance_id}', '{model_type_escaped}', '{status_val}', "
                    f"'{extra_escaped}', "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}), "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}))"
                )

            insert_sql = f"""
                INSERT INTO tenant_model
                (id, model_name, provider_id, instance_id, model_type, status, extra,
                 create_time, create_date, update_time, update_date)
                VALUES {", ".join(values)}
            """
            self.db.execute_sql(insert_sql)
            rows_inserted += len(batch)
            logger.info(f"Inserted batch {i // batch_size + 1}: {len(batch)} records")

        return rows_inserted, self.target_tables

    def _build_instance_lookup(self) -> dict:
        """把实例表预加载成查找字典，便于后续解析 `instance_id`。"""
        cursor = self.db.execute_sql("SELECT id, provider_id, api_key FROM tenant_model_instance")
        lookup = {}
        for instance_id, provider_id, api_key in cursor.fetchall():
            canonical = TenantModelInstanceStage._strip_is_tools_from_api_key(api_key)
            lookup[(provider_id, canonical)] = instance_id
        logger.info(f"Loaded {len(lookup)} instance records for lookup")
        return lookup

    @staticmethod
    def _resolve_instance_ids(records: list, instance_lookup: dict) -> list:
        """根据 provider 和规范化后的 `api_key` 为模型记录补齐 `instance_id`。"""
        resolved = []
        skipped = 0
        for source_id, llm_name, provider_id, model_type, status, api_key in records:
            canonical = TenantModelInstanceStage._strip_is_tools_from_api_key(api_key)
            instance_id = instance_lookup.get((provider_id, canonical))
            if instance_id:
                resolved.append((source_id, llm_name, provider_id, instance_id, model_type, status, api_key))
            else:
                skipped += 1
                # 日志中不要输出 API Key，即便是截断后的内容也不安全。
                # CodeQL 会把这类日志判定为明文记录敏感信息，
                # 而且 API Key 前几十个字符通常已经包含足够的敏感熵值，
                # 一旦日志泄漏，就可能被攻击者利用。
                logger.warning(
                    "No matching instance for tenant_llm id=%s provider_id=%s llm_name=%s",
                    source_id,
                    provider_id,
                    llm_name,
                )

        if skipped > 0:
            logger.warning(f"Skipped {skipped} records with no matching instance_id")

        return resolved

    @staticmethod
    def _extract_extra_from_api_key(api_key: str) -> str:
        """从 `api_key` 的 JSON 配置里提取应写入 `extra` 的信息。"""
        if not api_key:
            return "{}"

        try:
            parsed = json.loads(api_key)
        except (json.JSONDecodeError, TypeError, ValueError):
            return "{}"

        if not isinstance(parsed, dict):
            return "{}"

        if parsed.get("is_tools") is True:
            return json.dumps({"is_tools": True})

        return "{}"

    def create_target_table(self):
        """创建 `tenant_model` 目标表。"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS tenant_model (
            id VARCHAR(32) NOT NULL PRIMARY KEY,
            model_name VARCHAR(128),
            provider_id VARCHAR(32) NOT NULL,
            instance_id VARCHAR(32) NOT NULL,
            model_type VARCHAR(32) NOT NULL,
            status VARCHAR(32) DEFAULT 'active',
            extra VARCHAR(1024) DEFAULT '{}',
            create_time BIGINT,
            create_date DATETIME,
            update_time BIGINT,
            update_date DATETIME,
            INDEX idx_instance_id (instance_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        self.db.execute_sql(create_sql)
        logger.info("Created tenant_model table")


class ModelIdConfigStage(MigrationStage):
    """把历史配置中的 `model@provider` 标识规范化为 `model@default@provider`。"""

    name = "model_id_config"
    description = "Normalize stored model IDs in config columns to model@default@provider"
    source_tables = [
        "tenant",
        "knowledgebase",
        "document",
        "dialog",
        "memory",
        "search",
        "user_canvas",
        "canvas_template",
        "user_canvas_version",
        "api_4_conversation",
        "pipeline_operation_log",
        "connector",
        "evaluation_runs",
    ]
    target_tables = source_tables

    model_id_fields = {
        "llm_id",
        "embd_id",
        "embedding_model",
        "rerank_id",
        "asr_id",
        "img2txt_id",
        "tts_id",
        "ocr_id",
    }
    search_config_model_id_fields = {"chat_id"}
    scan_batch_size = 500
    string_columns = {
        "tenant": ("llm_id", "embd_id", "asr_id", "img2txt_id", "rerank_id", "tts_id", "ocr_id"),
        "knowledgebase": ("embd_id",),
        "dialog": ("llm_id", "rerank_id"),
        "memory": ("embd_id", "llm_id"),
    }
    json_columns = {
        "knowledgebase": ("parser_config",),
        "document": ("parser_config",),
        "search": ("search_config",),
        "user_canvas": ("dsl",),
        "canvas_template": ("dsl",),
        "user_canvas_version": ("dsl",),
        "api_4_conversation": ("dsl",),
        "pipeline_operation_log": ("dsl",),
        "connector": ("config",),
        "evaluation_runs": ("config_snapshot",),
    }

    def normalize_model_id(self, value):
        """把单个模型标识规范化到三段式格式。"""
        if not isinstance(value, str) or not value:
            return value, False

        parts = value.split("@")
        if len(parts) != 2:
            return value, False

        model_name, provider_name = parts
        if not model_name or not provider_name:
            return value, False

        return f"{model_name}@default@{provider_name}", True

    def normalize_config(self, value, path=None):
        """递归遍历配置对象，并规范化其中的模型标识字段。"""
        path = path or ()

        if isinstance(value, dict):
            changed = False
            normalized = {}
            for key, item in value.items():
                key_path = path + (str(key),)
                should_normalize = key in self.model_id_fields or (key in self.search_config_model_id_fields and "search_config" in path)
                if should_normalize:
                    normalized_item, item_changed = self.normalize_model_id(item)
                else:
                    normalized_item, item_changed = self.normalize_config(item, key_path)
                normalized[key] = normalized_item
                changed = changed or item_changed
            return normalized, changed

        if isinstance(value, list):
            changed = False
            normalized = []
            for index, item in enumerate(value):
                normalized_item, item_changed = self.normalize_config(item, path + (str(index),))
                normalized.append(normalized_item)
                changed = changed or item_changed
            return normalized, changed

        return value, False

    def existing_columns(self, table_columns):
        """遍历真实存在的表和字段，跳过缺失项。"""
        for table_name, columns in table_columns.items():
            if not self.db.table_exists(table_name):
                logger.info("Table '%s' does not exist, skipping", table_name)
                continue
            for column_name in columns:
                if not self.db.column_exists(table_name, column_name):
                    logger.info("Column '%s.%s' does not exist, skipping", table_name, column_name)
                    continue
                yield table_name, column_name

    def load_json_value(self, raw_value, table_name, column_name, row_id):
        """把数据库中的 JSON 文本安全解析为 Python 对象。"""
        if raw_value in (None, ""):
            return None, False
        if isinstance(raw_value, (dict, list)):
            return raw_value, True
        try:
            return json.loads(raw_value), True
        except (TypeError, json.JSONDecodeError):
            logger.warning(
                "Failed to parse JSON in %s.%s id=%s, skipping",
                table_name,
                column_name,
                row_id,
            )
            return None, False

    def iter_string_changes(self):
        """逐条产出字符串字段中需要被规范化的记录。"""
        for table_name, column_name in self.existing_columns(self.string_columns):
            cursor = self.db.execute_sql(
                f"SELECT id, `{column_name}` FROM `{table_name}` WHERE `{column_name}` IS NOT NULL AND `{column_name}` != '' AND `{column_name}` LIKE %s",
                ("%@%",),
            )
            while True:
                rows = cursor.fetchmany(self.scan_batch_size)
                if not rows:
                    break
                for row_id, value in rows:
                    normalized, changed = self.normalize_model_id(value)
                    if changed:
                        yield table_name, column_name, row_id, normalized

    def iter_json_changes(self):
        """逐条产出 JSON 字段中需要被规范化的记录。"""
        for table_name, column_name in self.existing_columns(self.json_columns):
            cursor = self.db.execute_sql(
                f"SELECT id, `{column_name}` FROM `{table_name}` WHERE `{column_name}` IS NOT NULL AND `{column_name}` != '' AND `{column_name}` LIKE %s",
                ("%@%",),
            )
            while True:
                rows = cursor.fetchmany(self.scan_batch_size)
                if not rows:
                    break
                for row_id, raw_value in rows:
                    config, loaded = self.load_json_value(raw_value, table_name, column_name, row_id)
                    if not loaded:
                        continue
                    normalized, changed = self.normalize_config(config, (column_name,))
                    if changed:
                        normalized_json = json.dumps(
                            normalized,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        yield table_name, column_name, row_id, normalized_json

    def count_changes(self) -> tuple[int, set]:
        """统计当前阶段将会修改的记录数与涉及表。"""
        rows = 0
        tables = set()
        for table_name, _, _, _ in self.iter_string_changes():
            rows += 1
            tables.add(table_name)
        for table_name, _, _, _ in self.iter_json_changes():
            rows += 1
            tables.add(table_name)
        return rows, tables

    def check(self) -> bool:
        """检查配置里的模型标识是否还需要规范化。"""
        rows, tables = self.count_changes()
        if rows == 0:
            self.mark_noop_completes_migration()
            logger.info("No stored model IDs need normalization")
            return False
        logger.info(
            "Found %s rows to normalize across tables: %s",
            rows,
            ", ".join(sorted(tables)),
        )
        return True

    def execute(self) -> tuple[int, list]:
        """执行配置模型标识规范化，并更新对应字段。"""
        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] No tables are created for this data migration")
            return 0, []

        rows_updated = 0
        tables_operated = set()

        for table_name, column_name, row_id, normalized in self.iter_string_changes():
            tables_operated.add(table_name)
            rows_updated += 1
            if rows_updated <= 10:
                logger.info(
                    "%s %s.%s id=%s -> %s",
                    "[DRY RUN] Would update" if self.dry_run else "Updating",
                    table_name,
                    column_name,
                    row_id,
                    normalized,
                )
            if not self.dry_run:
                self.db.execute_sql(
                    f"UPDATE `{table_name}` SET `{column_name}` = %s WHERE id = %s",
                    (normalized, row_id),
                )

        for table_name, column_name, row_id, normalized_json in self.iter_json_changes():
            tables_operated.add(table_name)
            rows_updated += 1
            if rows_updated <= 10:
                logger.info(
                    "%s %s.%s id=%s",
                    "[DRY RUN] Would update" if self.dry_run else "Updating",
                    table_name,
                    column_name,
                    row_id,
                )
            if not self.dry_run:
                self.db.execute_sql(
                    f"UPDATE `{table_name}` SET `{column_name}` = %s WHERE id = %s",
                    (normalized_json, row_id),
                )

        if rows_updated > 10:
            logger.info("... and %s more row updates", rows_updated - 10)

        if self.dry_run:
            logger.info("[DRY RUN] Would update %s rows", rows_updated)
        else:
            logger.info("Updated %s rows", rows_updated)

        return rows_updated, sorted(tables_operated)


class TenantModelSeedingStage(MigrationStage):
    """根据 `llm_factories.json` 为已有 provider 和 instance 补种缺失模型。"""

    name = "tenant_model_seeding"
    description = "Seed tenant_model with models from conf/llm_factories.json for existing providers/instances"
    source_tables = ["tenant_model_provider", "tenant_model_instance", "tenant_model"]
    target_tables = ["tenant_model"]

    def current_timestamp(self) -> int:
        """返回当前 Unix 时间戳（秒）。"""
        return int(time.time())

    def generate_uuid(self) -> str:
        """生成 32 位 UUID 字符串，作为新记录主键。"""
        return uuid.uuid1().hex

    def _load_llm_factories(self) -> list:
        """读取 `llm_factories.json` 中的模型工厂定义。"""
        conf_path = os.path.join(PROJECT_BASE, "conf", "llm_factories.json")
        with open(conf_path, "r") as f:
            data = json.load(f)
        return data.get("factory_llm_infos", [])

    def check(self) -> bool:
        """检查 `tenant_model` 是否存在需要补种的模型记录。"""
        if not self.db.table_exists("tenant_model_provider"):
            logger.warning("Dependency table 'tenant_model_provider' does not exist")
            return False

        if not self.db.table_exists("tenant_model_instance"):
            logger.warning("Dependency table 'tenant_model_instance' does not exist")
            return False

        if not self.db.table_exists("tenant_model"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model' does not exist")
                return False
            return True

        # 如果 `model_type` 已经是 INT，说明后续的合并阶段已经执行过，
        model_type_dtype = self.db.get_column_type("tenant_model", "model_type")
        if model_type_dtype and model_type_dtype.lower() == "int":
            self.mark_noop_completes_migration()
            logger.info("tenant_model.model_type is already INT, seeding stage is not applicable (merge already done)")
            return False

        # 检查是否还存在待补种的模型。
        factories = self._load_llm_factories()
        total_missing = 0
        for factory in factories:
            llm_list = factory.get("llm", [])
            if not llm_list:
                continue
            factory_name = factory["name"]
            # 计算本轮要查询的 `provider_name`，以及可选的实例 `extra` 过滤条件。
            if factory_name == "siliconflow_intl":
                provider_name_filter = "SILICONFLOW"
                instance_extra_include = '%"region": "intl"%'
                instance_extra_exclude = None
            elif factory_name == "SILICONFLOW":
                provider_name_filter = "SILICONFLOW"
                instance_extra_include = None
                instance_extra_exclude = '%"region": "intl"%'
            else:
                provider_name_filter = factory_name
                instance_extra_include = None
                instance_extra_exclude = None
            # 先为当前工厂查询 provider。
            cursor = self.db.execute_sql("SELECT id FROM tenant_model_provider WHERE provider_name = %s", (provider_name_filter,))
            providers = cursor.fetchall()
            for (provider_id,) in providers:
                # 再查询该 provider 下的实例，并按需套用 `extra` 包含/排除过滤。
                if instance_extra_include and instance_extra_exclude:
                    cursor = self.db.execute_sql(
                        "SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra LIKE %s AND extra NOT LIKE %s", (provider_id, instance_extra_include, instance_extra_exclude)
                    )
                elif instance_extra_include:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra LIKE %s", (provider_id, instance_extra_include))
                elif instance_extra_exclude:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra NOT LIKE %s", (provider_id, instance_extra_exclude))
                else:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s", (provider_id,))
                instances = cursor.fetchall()
                for (instance_id,) in instances:
                    for llm in llm_list:
                        model_name = llm.get("llm_name", "")
                        model_types = llm.get("model_type", "chat")
                        if isinstance(model_types, str):
                            model_types = [model_types]
                        for mt in model_types:
                            cursor = self.db.execute_sql(
                                "SELECT COUNT(*) FROM tenant_model WHERE provider_id = %s AND instance_id = %s AND model_name = %s AND model_type = %s", (provider_id, instance_id, model_name, mt)
                            )
                            if cursor.fetchone()[0] == 0:
                                total_missing += 1

        if total_missing == 0:
            self.mark_noop_completes_migration()
            logger.info("No missing models to seed in tenant_model")
            return False

        logger.info(f"Found {total_missing} missing models to seed in tenant_model")
        return True

    def execute(self) -> tuple[int, list]:
        """执行模型补种逻辑，为缺失组合批量插入记录。"""
        current_ts = self.current_timestamp()
        rows_inserted = 0

        if not self.db.table_exists("tenant_model_provider"):
            logger.error("Dependency table 'tenant_model_provider' does not exist")
            return 0, []

        if not self.db.table_exists("tenant_model_instance"):
            logger.error("Dependency table 'tenant_model_instance' does not exist")
            return 0, []

        if not self.db.table_exists("tenant_model"):
            if self.dry_run:
                logger.info("[DRY RUN] Target table 'tenant_model' does not exist")
                return 0, []
            logger.info("Target table 'tenant_model' does not exist, will create")
            self.create_target_table()

        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] Target table created/verified, skipping data seeding")
            return 0, self.target_tables

        # 预加载 `tenant_model` 中已有模型的 `extra` 值，
        # 以便在跨 provider 补种同名模型时复用非默认配置。
        cursor = self.db.execute_sql("SELECT model_name, extra FROM tenant_model WHERE extra != '{}' AND extra IS NOT NULL")
        existing_extra_map = {}
        for model_name, extra in cursor.fetchall():
            if model_name and extra and extra != "{}":
                existing_extra_map[model_name] = extra

        # 预加载 `tenant_model` 中已有模型的状态值，
        # 给同名模型补种新记录时，优先复用非 `unsupported` 的状态。
        cursor = self.db.execute_sql("SELECT model_name, status FROM tenant_model WHERE status != 'unsupported' AND status IS NOT NULL")
        existing_status_map = {}
        for model_name, status in cursor.fetchall():
            if model_name and status:
                existing_status_map[model_name] = status

        factories = self._load_llm_factories()
        all_records = []

        for factory in factories:
            llm_list = factory.get("llm", [])
            if not llm_list:
                continue
            factory_name = factory["name"]

            # 计算本轮要查询的 `provider_name`，以及可选的实例 `extra` 过滤条件。
            if factory_name == "siliconflow_intl":
                provider_name_filter = "SILICONFLOW"
                instance_extra_include = '%"region": "intl"%'
                instance_extra_exclude = None
            elif factory_name == "SILICONFLOW":
                provider_name_filter = "SILICONFLOW"
                instance_extra_include = None
                instance_extra_exclude = '%"region": "intl"%'
            else:
                provider_name_filter = factory_name
                instance_extra_include = None
                instance_extra_exclude = None

            # 先为当前工厂查询 provider。
            cursor = self.db.execute_sql("SELECT id FROM tenant_model_provider WHERE provider_name = %s", (provider_name_filter,))
            providers = cursor.fetchall()

            for (provider_id,) in providers:
                # 再查询该 provider 下的实例，并按需套用 `extra` 包含/排除过滤。
                if instance_extra_include and instance_extra_exclude:
                    cursor = self.db.execute_sql(
                        "SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra LIKE %s AND extra NOT LIKE %s", (provider_id, instance_extra_include, instance_extra_exclude)
                    )
                elif instance_extra_include:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra LIKE %s", (provider_id, instance_extra_include))
                elif instance_extra_exclude:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s AND extra NOT LIKE %s", (provider_id, instance_extra_exclude))
                else:
                    cursor = self.db.execute_sql("SELECT id FROM tenant_model_instance WHERE provider_id = %s", (provider_id,))
                instances = cursor.fetchall()
                if not instances:
                    logger.warning(f"No instances found for provider '{provider_name_filter}' (id={provider_id}), skipping")
                    continue

                for (instance_id,) in instances:
                    for llm in llm_list:
                        model_name = llm.get("llm_name", "")
                        if not model_name:
                            continue
                        model_types = llm.get("model_type", "chat")
                        if isinstance(model_types, str):
                            model_types = [model_types]

                        # `extra` 优先复用同名模型的现有非默认值；
                        # 否则再根据配置里的 `is_tools` 和 `max_tokens` 生成默认值。
                        if model_name in existing_extra_map:
                            extra = existing_extra_map[model_name]
                        else:
                            extra_dict = {}
                            if llm.get("is_tools") is True:
                                extra_dict["is_tools"] = True
                            max_tokens = llm.get("max_tokens")
                            if max_tokens is not None:
                                extra_dict["max_tokens"] = max_tokens
                            extra = json.dumps(extra_dict) if extra_dict else "{}"

                        # `status` 优先复用同名模型已有的非 `unsupported` 值，否则默认写成 `active`。
                        status = existing_status_map.get(model_name, "active")

                        for mt in model_types:
                            # 插入前先检查记录是否已存在。
                            cursor = self.db.execute_sql(
                                "SELECT COUNT(*) FROM tenant_model WHERE provider_id = %s AND instance_id = %s AND model_name = %s AND model_type = %s", (provider_id, instance_id, model_name, mt)
                            )
                            if cursor.fetchone()[0] > 0:
                                continue
                            all_records.append((model_name, provider_id, instance_id, mt, status, extra))

        if not all_records:
            logger.info("No missing models to seed")
            return 0, []

        logger.info(f"Seeding {len(all_records)} tenant_model records...")

        if self.dry_run:
            logger.info(f"[DRY RUN] Would insert {len(all_records)} records")
            for model_name, provider_id, instance_id, mt, status, extra in all_records[:5]:
                logger.info(f"  model_name={model_name}, provider_id={provider_id}, instance_id={instance_id}, model_type={mt}, status={status}, extra={extra}")
            if len(all_records) > 5:
                logger.info(f"  ... and {len(all_records) - 5} more records")
            return len(all_records), self.target_tables

        # 按批次写入记录。
        batch_size = 100
        for i in range(0, len(all_records), batch_size):
            batch = all_records[i : i + batch_size]
            values = []
            for model_name, provider_id, instance_id, mt, status, extra in batch:
                record_id = self.generate_uuid()
                model_name_escaped = model_name.replace("'", "''") if model_name else ""
                mt_escaped = mt.replace("'", "''") if mt else ""
                extra_escaped = extra.replace("'", "''") if extra else "{}"
                status_escaped = status.replace("'", "''") if status else "active"
                values.append(
                    f"('{record_id}', '{model_name_escaped}', '{provider_id}', "
                    f"'{instance_id}', '{mt_escaped}', '{status_escaped}', "
                    f"'{extra_escaped}', "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}), "
                    f"{current_ts * 1000}, FROM_UNIXTIME({current_ts}))"
                )

            insert_sql = f"""
                INSERT INTO tenant_model
                (id, model_name, provider_id, instance_id, model_type, status, extra,
                 create_time, create_date, update_time, update_date)
                VALUES {", ".join(values)}
            """
            self.db.execute_sql(insert_sql)
            rows_inserted += len(batch)
            logger.info(f"Inserted batch {i // batch_size + 1}: {len(batch)} records")

        return rows_inserted, self.target_tables

    def create_target_table(self):
        """在需要时创建 `tenant_model` 目标表。"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS tenant_model (
            id VARCHAR(32) NOT NULL PRIMARY KEY,
            model_name VARCHAR(128),
            provider_id VARCHAR(32) NOT NULL,
            instance_id VARCHAR(32) NOT NULL,
            model_type VARCHAR(32) NOT NULL,
            status VARCHAR(32) DEFAULT 'active',
            extra VARCHAR(1024) DEFAULT '{}',
            create_time BIGINT,
            create_date DATETIME,
            update_time BIGINT,
            update_date DATETIME,
            INDEX idx_instance_id (instance_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        self.db.execute_sql(create_sql)
        logger.info("Created tenant_model table")


class ModelTypeMergeStage(MigrationStage):
    """把同一模型的多条类型记录合并为位图整数形式的单条记录。"""

    name = "model_type_merge"
    description = "Merge tenant_model rows by provider_id/instance_id/model_name, converting model_type to binary integer"
    source_tables = ["tenant_model"]
    target_tables = ["tenant_model_merge_tmp"]

    # 把字符串形式的 `LLMType` 映射成二进制位图整数。
    MODEL_TYPE_STR_TO_INT = {
        "chat": 1,  # 0b0000001
        "embedding": 2,  # 0b0000010
        "asr": 4,  # 0b0000100
        "speech2text": 4,  # 0b0000100 legacy alias
        "vision": 8,  # 0b0001000
        "image2text": 8,  # 0b0001000 legacy alias
        "rerank": 16,  # 0b0010000
        "tts": 32,  # 0b0100000
        "ocr": 64,  # 0b1000000
    }

    def current_timestamp(self) -> int:
        """返回当前 Unix 时间戳（秒）。"""
        return int(time.time())

    def generate_uuid(self) -> str:
        """生成 32 位 UUID 字符串，作为新记录主键。"""
        return uuid.uuid1().hex

    def check(self) -> bool:
        """检查模型类型合并阶段是否还需要执行。"""
        if not self.db.table_exists("tenant_model"):
            logger.warning("Source table 'tenant_model' does not exist")
            return False

        # 如果 `model_type` 已经是 INT，说明合并步骤已经完成，
        model_type_dtype = self.db.get_column_type("tenant_model", "model_type")
        if model_type_dtype and model_type_dtype.lower() == "int":
            self.mark_noop_completes_migration()
            logger.info("tenant_model.model_type is already INT, merge stage is not applicable (already done)")
            return False

        return True

    def execute(self) -> tuple[int, list]:
        """执行模型类型合并，并在成功后完成表重命名。"""
        current_ts = self.current_timestamp()
        rows_inserted = 0

        if not self.db.table_exists("tenant_model"):
            logger.error("Source table 'tenant_model' does not exist")
            return 0, []

        # 创建一个 `model_type` 为整数类型的临时表。
        self.create_target_table()

        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] Temporary table created, skipping data merge")
            return 0, self.target_tables

        # 读取 `tenant_model` 中的全部记录。
        cursor = self.db.execute_sql("SELECT id, model_name, provider_id, instance_id, model_type, status, extra, create_time, create_date, update_time, update_date FROM tenant_model ORDER BY id")
        all_rows = cursor.fetchall()

        # 按 `(provider_id, instance_id, model_name)` 分组。
        from collections import defaultdict

        groups = defaultdict(list)
        for row in all_rows:
            id_, model_name, provider_id, instance_id, model_type_str, status, extra, create_time, create_date, update_time, update_date = row
            groups[(provider_id, instance_id, model_name)].append(row)

        # 把每个分组合并成一条记录。
        merged_records = []
        for (provider_id, instance_id, model_name), rows in groups.items():
            # 计算合并后的位图型 `model_type`。
            #   先把所有非 `unsupported` 状态的类型位做按位或。
            #   再减掉所有 `unsupported` 状态对应的类型位。
            supported_bits = 0
            unsupported_bits = 0
            first_non_unsupported_status = None
            first_row = rows[0]

            for row in rows:
                _, _, _, _, model_type_str, status, _, _, _, _, _ = row
                type_bit = self.MODEL_TYPE_STR_TO_INT.get(model_type_str, 0)
                if status == "unsupported":
                    unsupported_bits |= type_bit
                else:
                    supported_bits |= type_bit
                    if first_non_unsupported_status is None:
                        first_non_unsupported_status = status

            merged_type = supported_bits & ~unsupported_bits
            merged_status = first_non_unsupported_status or "active"

            # 其余字段沿用分组中的第一条记录，但会替换 `id`、`model_type` 和 `status`。
            id_, model_name, provider_id, instance_id, _, _, extra, create_time, create_date, update_time, update_date = first_row

            # 最终只保留合并后状态为 `active` 的记录。
            if merged_status != "active":
                continue

            merged_records.append((self.generate_uuid(), model_name, provider_id, instance_id, merged_type, merged_status, extra, create_time, create_date, update_time, update_date))

        if not merged_records:
            logger.info("No records to merge")
            return 0, []

        logger.info(f"Merging {len(all_rows)} rows into {len(merged_records)} rows...")

        if self.dry_run:
            logger.info(f"[DRY RUN] Would insert {len(merged_records)} merged rows, then rename tables")
            for rec in merged_records[:5]:
                _, model_name, provider_id, instance_id, merged_type, status, extra, *_ = rec
                logger.info(f"  model_name={model_name}, provider_id={provider_id}, instance_id={instance_id}, model_type={merged_type}, status={status}, extra={extra}")
            if len(merged_records) > 5:
                logger.info(f"  ... and {len(merged_records) - 5} more rows")
            return len(merged_records), self.target_tables

        # 把合并后的记录写入临时表。
        batch_size = 100
        for i in range(0, len(merged_records), batch_size):
            batch = merged_records[i : i + batch_size]
            values = []
            for rec in batch:
                id_, model_name, provider_id, instance_id, merged_type, status, extra, create_time, create_date, update_time, update_date = rec
                model_name_escaped = (model_name.replace("'", "''") if model_name else "") or None
                extra_escaped = extra.replace("'", "''") if extra else "{}"
                status_escaped = status.replace("'", "''") if status else "active"
                # 需要单独处理可能为空的日期字段。
                create_time_val = create_time if create_time is not None else current_ts * 1000
                update_time_val = update_time if update_time is not None else current_ts * 1000
                create_date_sql = f"FROM_UNIXTIME({int(create_time_val / 1000)})" if create_time_val else "NULL"
                update_date_sql = f"FROM_UNIXTIME({int(update_time_val / 1000)})" if update_time_val else "NULL"
                values.append(
                    f"('{id_}', '{model_name_escaped}', '{provider_id}', "
                    f"'{instance_id}', {merged_type}, '{status_escaped}', "
                    f"'{extra_escaped}', "
                    f"{create_time_val}, {create_date_sql}, "
                    f"{update_time_val}, {update_date_sql})"
                )

            insert_sql = f"""
                INSERT INTO tenant_model_merge_tmp
                (id, model_name, provider_id, instance_id, model_type, status, extra,
                 create_time, create_date, update_time, update_date)
                VALUES {", ".join(values)}
            """
            self.db.execute_sql(insert_sql)
            rows_inserted += len(batch)
            logger.info(f"Inserted batch {i // batch_size + 1}: {len(batch)} merged rows")

        # 先把原表改名为备份表，再把临时表改名成 `tenant_model`。
        logger.info("Renaming tables: tenant_model -> tenant_model_backup, tenant_model_merge_tmp -> tenant_model")
        self.db.execute_sql("DROP TABLE IF EXISTS tenant_model_backup")
        self.db.execute_sql("ALTER TABLE tenant_model RENAME TO tenant_model_backup")
        self.db.execute_sql("ALTER TABLE tenant_model_merge_tmp RENAME TO tenant_model")
        logger.info("Table rename completed successfully")

        return rows_inserted, ["tenant_model_merge_tmp", "tenant_model", "tenant_model_backup"]

    def create_target_table(self):
        """创建用于合并结果的临时表 `tenant_model_merge_tmp`。"""
        create_sql = """
        CREATE TABLE IF NOT EXISTS tenant_model_merge_tmp (
            id VARCHAR(32) NOT NULL PRIMARY KEY,
            model_name VARCHAR(128),
            provider_id VARCHAR(32) NOT NULL,
            instance_id VARCHAR(32) NOT NULL,
            model_type INT NOT NULL,
            status VARCHAR(32) DEFAULT 'active',
            extra VARCHAR(1024) DEFAULT '{}',
            create_time BIGINT,
            create_date DATETIME,
            update_time BIGINT,
            update_date DATETIME,
            INDEX idx_instance_id (instance_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """
        self.db.execute_sql(create_sql)
        logger.info("Created tenant_model_merge_tmp table")


class TenantModelIdMigrationStage(MigrationStage):
    """把业务表中的 `tenant_*_id` 列补齐为 `tenant_model.id`。"""

    name = "tenant_model_id_migration"
    description = "Populate tenant_*_id columns with tenant_model.id, converting from IntegerField to CharField (VARCHAR(32))"
    source_tables = ["tenant_model", "tenant_model_provider", "tenant_model_instance", "tenant", "knowledgebase", "dialog", "memory"]
    target_tables = ["tenant", "knowledgebase", "dialog", "memory"]

    # 定义“表名 -> (`tenant_*_id` 列、历史模型列、模型类型)”的映射关系。
    # 历史列里存的是模型名（例如 `gpt-4o@default@OpenAI`），这里据此反查 `tenant_model.id`。
    TENANT_ID_FIELDS = {
        "tenant": [
            ("tenant_llm_id", "llm_id", "chat"),
            ("tenant_embd_id", "embd_id", "embedding"),
            ("tenant_asr_id", "asr_id", "speech2text"),
            ("tenant_img2txt_id", "img2txt_id", "image2text"),
            ("tenant_rerank_id", "rerank_id", "rerank"),
            ("tenant_tts_id", "tts_id", "tts"),
            ("tenant_ocr_id", "ocr_id", "ocr"),
        ],
        "knowledgebase": [
            ("tenant_embd_id", "embd_id", "embedding"),
        ],
        "dialog": [
            ("tenant_llm_id", "llm_id", "chat"),
            ("tenant_rerank_id", "rerank_id", "rerank"),
        ],
        "memory": [
            ("tenant_embd_id", "embd_id", "embedding"),
            ("tenant_llm_id", "llm_id", "chat"),
        ],
    }

    # 把模型类型字符串映射到位图整数。
    MODEL_TYPE_TO_INT = {
        "chat": 1,
        "embedding": 2,
        "asr": 4,
        "speech2text": 4,
        "vision": 8,
        "image2text": 8,
        "rerank": 16,
        "tts": 32,
        "ocr": 64,
    }

    scan_batch_size = 500

    def check(self) -> bool:
        """检查 `tenant_*_id` 字段是否仍需补列、改型或回填。"""
        if not self.db.table_exists("tenant_model"):
            logger.warning("Dependency table 'tenant_model' does not exist")
            return False

        if not self.db.table_exists("tenant_model_provider"):
            logger.warning("Dependency table 'tenant_model_provider' does not exist")
            return False

        if not self.db.table_exists("tenant_model_instance"):
            logger.warning("Dependency table 'tenant_model_instance' does not exist")
            return False

        has_work = False
        for table_name, fields in self.TENANT_ID_FIELDS.items():
            if not self.db.table_exists(table_name):
                continue
            for tenant_id_col, _, _ in fields:
                if not self.db.column_exists(table_name, tenant_id_col):
                    # 字段还不存在，说明需要新增。
                    has_work = True
                    break
                # 如果字段仍是 INT 类型，说明还需要转换。
                col_type = self.db.get_column_type(table_name, tenant_id_col)
                if col_type and col_type.lower() in ("int", "bigint", "integer"):
                    has_work = True
                    break
                # 检查是否仍有待回填的空值。
                cursor = self.db.execute_sql(f"SELECT COUNT(*) FROM `{table_name}` WHERE `{tenant_id_col}` IS NULL OR `{tenant_id_col}` = '' OR LENGTH(`{tenant_id_col}`) <> 32")
                null_count = cursor.fetchone()[0]
                if null_count > 0:
                    has_work = True
                    break
            if has_work:
                break

        if not has_work:
            self.mark_noop_completes_migration()
            logger.info("All tenant_*_id columns are already VARCHAR(32) and populated, no migration needed")
            return False

        return True

    def execute(self) -> tuple[int, list]:
        """执行 `tenant_*_id` 列的结构调整与数据回填。"""
        rows_updated = 0
        tables_operated = set()

        if self.create_table_only:
            logger.info("[CREATE TABLE ONLY] No tables are created for this data migration")
            return 0, []

        # 第一步：补加缺失列，或把现有 INT 列改成 `VARCHAR(32)`。
        for table_name, fields in self.TENANT_ID_FIELDS.items():
            if not self.db.table_exists(table_name):
                continue
            for tenant_id_col, _, _ in fields:
                if not self.db.column_exists(table_name, tenant_id_col):
                    # 字段还不存在，说明需要新增。
                    logger.info(f"Adding column {table_name}.{tenant_id_col} as VARCHAR(32) NULL")
                    if not self.dry_run:
                        self.db.execute_sql(f"ALTER TABLE `{table_name}` ADD COLUMN `{tenant_id_col}` VARCHAR(32) NULL")
                    tables_operated.add(table_name)
                    continue
                col_type = self.db.get_column_type(table_name, tenant_id_col)
                if col_type and col_type.lower() in ("int", "bigint", "integer"):
                    logger.info(f"Converting {table_name}.{tenant_id_col} from {col_type} to VARCHAR(32)")
                    if not self.dry_run:
                        self.db.execute_sql(f"ALTER TABLE `{table_name}` MODIFY COLUMN `{tenant_id_col}` VARCHAR(32) NULL")
                    tables_operated.add(table_name)

        # 第二步：从 `tenant_model` 联合 provider 构建查找缓存。
        # 这个缓存用来把 `model_name@instance@provider` 解析为 `tenant_model.id`。
        model_lookup = self._build_model_lookup()
        logger.info(f"Built model lookup with {len(model_lookup)} entries")

        # 第三步：依据模型名回填各业务表中的 `tenant_*_id`。
        for table_name, fields in self.TENANT_ID_FIELDS.items():
            if not self.db.table_exists(table_name):
                continue
            for tenant_id_col, legacy_col, model_type_str in fields:
                if not self.db.column_exists(table_name, tenant_id_col):
                    logger.info(f"Column {table_name}.{tenant_id_col} does not exist, skipping")
                    continue
                if not self.db.column_exists(table_name, legacy_col):
                    logger.info(f"Column {table_name}.{legacy_col} does not exist, skipping")
                    continue

                # 查模型时还需要租户 ID。
                # 对 `tenant` 表来说，主键本身就是 `tenant_id`。
                # 对其他业务表，则要从记录里显式读取 `tenant_id`。
                if table_name == "tenant":
                    cursor = self.db.execute_sql(
                        f"SELECT id, `{legacy_col}` FROM `{table_name}` WHERE (`{tenant_id_col}` IS NULL OR `{tenant_id_col}` = '' OR LENGTH(`{tenant_id_col}`) <> 32) AND `{legacy_col}` IS NOT NULL AND `{legacy_col}` != ''"
                    )
                    while True:
                        rows = cursor.fetchmany(self.scan_batch_size)
                        if not rows:
                            break
                        for row_id, model_name in rows:
                            tenant_id = row_id  # For tenant table, id == tenant_id
                            resolved_id = self._resolve_model_id(model_lookup, tenant_id, model_name, model_type_str)
                            if resolved_id:
                                if not self.dry_run:
                                    self.db.execute_sql(
                                        f"UPDATE `{table_name}` SET `{tenant_id_col}` = %s WHERE id = %s",
                                        (resolved_id, row_id),
                                    )
                            else:
                                if not self.dry_run:
                                    self.db.execute_sql(
                                        f"UPDATE `{table_name}` SET `{tenant_id_col}` = '' WHERE id = %s",
                                        (row_id,),
                                    )
                            rows_updated += 1
                            tables_operated.add(table_name)
                else:
                    cursor = self.db.execute_sql(
                        f"SELECT id, tenant_id, `{legacy_col}` FROM `{table_name}` WHERE (`{tenant_id_col}` IS NULL OR `{tenant_id_col}` = '' OR LENGTH(`{tenant_id_col}`) <> 32) AND `{legacy_col}` IS NOT NULL AND `{legacy_col}` != ''"
                    )
                    while True:
                        rows = cursor.fetchmany(self.scan_batch_size)
                        if not rows:
                            break
                        for row_id, tenant_id, model_name in rows:
                            resolved_id = self._resolve_model_id(model_lookup, tenant_id, model_name, model_type_str)
                            if resolved_id:
                                if not self.dry_run:
                                    self.db.execute_sql(
                                        f"UPDATE `{table_name}` SET `{tenant_id_col}` = %s WHERE id = %s",
                                        (resolved_id, row_id),
                                    )
                            else:
                                if not self.dry_run:
                                    self.db.execute_sql(
                                        f"UPDATE `{table_name}` SET `{tenant_id_col}` = '' WHERE id = %s",
                                        (row_id,),
                                    )
                            rows_updated += 1
                            tables_operated.add(table_name)

        if self.dry_run:
            logger.info(f"[DRY RUN] Would update {rows_updated} rows")
        else:
            logger.info(f"Updated {rows_updated} rows with tenant_model.id values")

        return rows_updated, sorted(tables_operated)

    def _split_model_name(self, model_name: str) -> tuple[str, str, str]:
        """把模型名拆成“模型名、实例名、provider 名”三部分。"""
        if not model_name:
            return "", "", ""
        parts = model_name.split("@")
        if len(parts) == 1:
            return parts[0], "default", ""
        elif len(parts) == 2:
            return parts[0], "default", parts[1]
        else:
            return parts[0], parts[1], parts[2]

    def _build_model_lookup(self) -> dict:
        """构建从模型特征到 `tenant_model.id` 的查找缓存。"""
        cursor = self.db.execute_sql(
            "SELECT tm.id, tm.model_name, tm.model_type, tmp.tenant_id, tmp.provider_name "
            "FROM tenant_model tm "
            "INNER JOIN tenant_model_provider tmp ON tm.provider_id = tmp.id "
            "WHERE tm.status = 'active'"
        )
        lookup = {}
        for model_id, model_name, model_type, tenant_id, provider_name in cursor.fetchall():
            # 这里的 `model_type` 是位图整数，需要逐位检查。
            for type_str, type_bit in self.MODEL_TYPE_TO_INT.items():
                if model_type & type_bit:
                    key = (tenant_id, model_name, provider_name, type_str)
                    lookup[key] = model_id
        return lookup

    def _resolve_model_id(self, model_lookup: dict, tenant_id: str, model_name: str, model_type_str: str) -> str | None:
        """根据租户、模型名和类型解析出对应的 `tenant_model.id`。"""
        pure_name, instance_name, provider_name = self._split_model_name(model_name)
        if not pure_name or not provider_name:
            logger.warning(f"Cannot resolve model id for {model_name}: missing model_name or provider")
            return None

        # 先按模型名中解析出的 provider 精确查找。
        key = (tenant_id, pure_name, provider_name, model_type_str)
        result = model_lookup.get(key)
        if result:
            return result

        # 如果精确查找失败，再尝试一些非常规情况的兼容匹配。
        # 最后退化成同租户下按模型名和类型做模糊匹配。
        for (t_id, m_name, p_name, m_type), m_id in model_lookup.items():
            if t_id == tenant_id and m_name == pure_name and m_type == model_type_str:
                return m_id

        logger.warning(f"No tenant_model.id found for tenant={tenant_id}, model={model_name}, type={model_type_str}")
        return None


# 注册当前脚本支持的所有迁移阶段。
MIGRATION_STAGES = {
    "tenant_model_provider": TenantModelProviderStage,
    "tenant_model_instance": TenantModelInstanceStage,
    "tenant_model": TenantModelStage,
    "model_id_config": ModelIdConfigStage,
    "tenant_model_seeding": TenantModelSeedingStage,
    "model_type_merge": ModelTypeMergeStage,
    "tenant_model_id_migration": TenantModelIdMigrationStage,
}


def list_available_stages():
    """输出当前脚本支持的全部迁移阶段及其说明。"""
    logger.info("Available migration stages:")
    for name, stage_cls in MIGRATION_STAGES.items():
        logger.info(f"  - {name}: {stage_cls.description}")
        logger.info(f"    Source tables: {stage_cls.source_tables}")
        logger.info(f"    Target tables: {stage_cls.target_tables}")


def run_migration(
    config: MigrationConfig,
    stages: list,
    dry_run: bool = True,
    create_table_only: bool = False,
    database_version: str | None = None,
    mark_database_version_on_success: bool = False,
):
    """按给定阶段顺序执行迁移，并汇总整次运行的统计信息。"""
    stats = MigrationStats()
    stats.start()

    db = MigrationDatabase(config)

    try:
        db.connect()

        if database_version:
            current_db_version = db.get_database_version()
            if should_skip_migration(current_db_version, database_version):
                logger.info(
                    "Database migration version is %s, target version is %s, skipping all stages",
                    current_db_version,
                    database_version,
                )
                return

            if current_db_version:
                logger.info(
                    "Current database migration version is %s, target version is %s",
                    current_db_version,
                    database_version,
                )
            else:
                logger.info(
                    "Database migration version marker is not set, target version is %s",
                    database_version,
                )

        total_stages = len(stages)
        all_stages_completed = True

        for idx, stage_name in enumerate(stages, 1):
            logger.info(f"{'=' * 60}")
            logger.info(f"Stage [{idx}/{total_stages}]: {stage_name}")
            logger.info(f"{'=' * 60}")

            if stage_name not in MIGRATION_STAGES:
                logger.error(f"Unknown stage: {stage_name}")
                stats.add_stage_stats(stage_name, [], 0, 0)
                all_stages_completed = False
                continue

            stage_cls = MIGRATION_STAGES[stage_name]
            stage = stage_cls(db, dry_run=dry_run, create_table_only=create_table_only)

            stage_start = time.time()

            # 在只建表模式下，不做检查，直接执行建表流程。
            if create_table_only:
                logger.info("[CREATE TABLE ONLY] Skipping check, will create/verify target table")
                rows, tables = stage.execute()
            else:
                # 先检查该阶段是否真的需要执行。
                if not stage.check():
                    logger.info(f"Stage '{stage_name}' check: no migration needed")
                    stats.add_stage_stats(stage_name, [], 0, time.time() - stage_start)
                    continue

                # 然后执行具体迁移。
                rows, tables = stage.execute()

            stage_duration = time.time() - stage_start

            stats.add_stage_stats(stage_name, tables, rows, stage_duration)
            logger.info(f"Stage '{stage_name}' completed: {rows} rows in {stage_duration:.2f}s")

        if mark_database_version_on_success and not dry_run and not create_table_only and database_version and all_stages_completed:
            db.set_database_version(database_version)
            logger.info("Marked database migration version as %s", database_version)

    finally:
        db.close()
        stats.end()
        stats.print_summary()


def check_database_version(config: MigrationConfig, target_version: str) -> int:
    """检查当前数据库版本是否已经达到目标版本。"""
    db = MigrationDatabase(config)
    try:
        db.connect()
        current_db_version = db.get_database_version()
        if should_skip_migration(current_db_version, target_version):
            logger.info(
                "Database migration version is %s, target version is %s, migration is not needed",
                current_db_version,
                target_version,
            )
            return 0

        if current_db_version:
            logger.info(
                "Database migration version is %s, target version is %s, migration is needed",
                current_db_version,
                target_version,
            )
        else:
            logger.info(
                "Database migration version marker is not set, target version is %s, migration is needed",
                target_version,
            )
        return 1
    finally:
        db.close()


def mark_database_version(config: MigrationConfig, version: str) -> None:
    """单独写入数据库版本标记。"""
    db = MigrationDatabase(config)
    try:
        db.connect()
        db.set_database_version(version)
        logger.info("Marked database migration version as %s", version)
    finally:
        db.close()


def main():
    """解析命令行参数，并根据运行模式调度迁移相关操作。"""
    parser = argparse.ArgumentParser(
        description="MySQL Data Migration Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 列出可用阶段。
  python mysql_migration.py --list-stages

  # 检查目标版本是否需要迁移。
  python mysql_migration.py --check-database-version --database-version v0.26.4 --config /path/to/config.yaml

  # 单独写入数据库版本标记。
  python mysql_migration.py --mark-database-version --database-version v0.26.4 --config /path/to/config.yaml

  # 使用配置文件执行干跑模式（默认只检查、不写库）。
  python mysql_migration.py --stages tenant_model_provider --config /path/to/config.yaml

  # 通过命令行提供 MySQL 连接参数执行干跑。
  python mysql_migration.py --stages tenant_model_provider --host localhost --port 3306 --user root --password secret

  # 只创建目标表，不迁移数据。
  python mysql_migration.py --stages tenant_model_provider --config /path/to/config.yaml --create-table-only

  # 执行完整迁移：既建表也搬运数据。
  python mysql_migration.py --stages tenant_model_provider --config /path/to/config.yaml --execute

  # 然后执行具体迁移。
  python mysql_migration.py --stages tenant_model_provider --config /path/to/config.yaml --execute --database-version v0.26.4

  # 然后执行具体迁移。
  python mysql_migration.py --stages tenant_model_provider,tenant_model_instance,tenant_model,model_id_config --config /path/to/config.yaml --execute --database-version v0.26.4 --mark-database-version-on-success

  # 规范化历史配置中的旧模型 ID。
  python mysql_migration.py --stages model_id_config --config /path/to/config.yaml --execute

  # 连续执行多个阶段。
  python mysql_migration.py --stages stage1,stage2,stage3 --config /path/to/config.yaml --execute
""",
    )

    # MySQL 连接参数。
    parser.add_argument("--host", type=str, default="localhost", help="MySQL host (default: localhost)")
    parser.add_argument("--port", type=int, default=3306, help="MySQL port (default: 3306)")
    parser.add_argument("--user", type=str, default="root", help="MySQL user (default: root)")
    parser.add_argument("--password", type=str, default="", help="MySQL password (default: empty)")
    parser.add_argument("--database", type=str, default="rag_flow", help="MySQL database name (default: rag_flow)")

    # 配置文件参数。
    parser.add_argument("--config", "-c", type=str, help="Path to YAML config file")

    # 迁移执行参数。
    parser.add_argument("--stages", "-s", type=str, help="Comma-separated list of stages to run")
    parser.add_argument("--list-stages", "-l", action="store_true", help="List available stages")
    parser.add_argument("--check-database-version", action="store_true", help="Check whether migration is needed for the target database version")
    parser.add_argument("--mark-database-version", action="store_true", help="Write the database migration version marker and exit")
    parser.add_argument("--database-version", type=str, metavar="VERSION", help="Database migration version used by check/mark commands and as the migration threshold for --stages")
    parser.add_argument("--mark-database-version-on-success", action="store_true", help="When used with --stages and --execute, write --database-version after all stages succeed")
    parser.add_argument("--execute", "-e", action="store_true", default=False, help="Execute full migration: create tables and migrate data")
    parser.add_argument("--create-table-only", action="store_true", default=False, help="Only create target tables, skip data migration")

    args = parser.parse_args()

    # 列出阶段后直接退出。
    if args.list_stages:
        list_available_stages()
        return

    # 先加载配置文件，再让命令行参数覆盖默认值。
    if args.config:
        config = MigrationConfig.from_config_file(args.config)
        # 如果命令行显式传入参数，则覆盖配置文件内容。
        if args.host != "localhost":
            config.host = args.host
        if args.port != 3306:
            config.port = args.port
        if args.user != "root":
            config.user = args.user
        if args.password != "":
            config.password = args.password
        if args.database != "rag_flow":
            config.database = args.database
    else:
        # 未提供配置文件时，直接使用命令行参数。
        config = MigrationConfig(host=args.host, port=args.port, user=args.user, password=args.password, database=args.database)

    logger.info(f"MySQL Configuration: host={config.host}, port={config.port}, user={config.user}, database={config.database}")

    if args.check_database_version and args.mark_database_version:
        logger.error("--check-database-version and --mark-database-version are mutually exclusive")
        sys.exit(1)

    if args.check_database_version:
        if not args.database_version:
            logger.error("--check-database-version requires --database-version")
            sys.exit(1)
        sys.exit(check_database_version(config, args.database_version))

    if args.mark_database_version:
        if not args.database_version:
            logger.error("--mark-database-version requires --database-version")
            sys.exit(1)
        mark_database_version(config, args.database_version)
        return

    if args.mark_database_version_on_success and not args.database_version:
        logger.error("--mark-database-version-on-success requires --database-version")
        sys.exit(1)

    # 三种互斥模式：干跑、只建表、正式执行。
    if args.execute and args.create_table_only:
        logger.error("--execute and --create-table-only are mutually exclusive")
        sys.exit(1)

    if not args.stages:
        logger.error("No stages specified. Use --stages to specify stages or --list-stages to see available stages.")
        sys.exit(1)

    stages = [s.strip() for s in args.stages.split(",")]
    dry_run = True
    create_table_only = False

    if args.create_table_only:
        logger.info("Running in CREATE TABLE ONLY mode (create tables, no data migration)")
        dry_run = False
        create_table_only = True
    elif args.execute:
        logger.info("Running in EXECUTE mode (create tables and migrate data)")
        dry_run = False
    else:
        logger.info("Running in DRY-RUN mode (check only, no write). Use --create-table-only to create tables, or --execute for full migration.")

    run_migration(
        config=config,
        stages=stages,
        dry_run=dry_run,
        create_table_only=create_table_only,
        database_version=args.database_version,
        mark_database_version_on_success=args.mark_database_version_on_success,
    )


if __name__ == "__main__":
    main()
