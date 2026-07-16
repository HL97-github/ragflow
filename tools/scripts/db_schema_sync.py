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
提供一个数据库模式同步脚本，用来比较 `api/db/db_models.py…
================================================================================

【这个文件是干什么的？】
  提供一个数据库模式同步脚本，用来比较 `api/db/db_models.py` 中的 Peewee 模型与真实 MySQL 表结构，并生成或执行迁移文件。

【在项目中的角色】
  它是数据库版本演进工具链的一部分，负责把“代码里的模型定义”转成“可执行的迁移脚本”，帮助团队维护模式一致性。

【几个初学者需要知道的概念】
  schema：数据库的表结构、字段类型、索引等定义。
  migration：把一个数据库版本升级到另一个版本的变更脚本。
  peewee-migrate：基于 Peewee 的迁移工具，能管理迁移文件与执行记录。
  diff：把模型定义和真实数据库做对比，找出新增、变更和删除项。

【谁调用它？】
  通常由开发者在命令行中执行 `python tools/scripts/db_schema_sync.py ...`，也可以被发布流程调用。
================================================================================
"""


import argparse
import importlib.util
import inspect
import logging
import os
import re
import sys

from peewee import MySQLDatabase, Model, Field
from peewee_migrate import Router

# 把项目根目录加入导入路径，方便脚本直接加载仓库模块。
PROJECT_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_BASE)

# 配置日志输出。
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def validate_version(version: str) -> bool:
    """校验版本号是否符合 `v主.次.补丁` 格式。"""
    pattern = r"^v\d+\.\d+\.\d+$"
    return bool(re.match(pattern, version))


def version_to_dirname(version: str) -> str:
    """把版本号转换为适合目录名使用的字符串。"""
    return version.replace(".", "_")


def load_db_models():
    """动态加载 `api/db/db_models.py` 并收集其中的模型类。"""
    models_path = os.path.join(PROJECT_BASE, "api", "db", "db_models.py")

    if not os.path.exists(models_path):
        raise FileNotFoundError(f"db_models.py not found at {models_path}")

    # 动态导入模型模块。
    spec = importlib.util.spec_from_file_location("db_models", models_path)
    db_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db_models)

    # 收集所有 `Model` 子类。
    models = []
    for name, obj in inspect.getmembers(db_models):
        if inspect.isclass(obj) and issubclass(obj, Model) and obj is not Model:
            # 跳过只做继承复用的基类模型。
            if obj.__name__ in ["BaseModel", "DataBaseModel"]:
                continue
            # 只保留真正绑定了数据库元信息的模型类。
            if hasattr(obj._meta, "database"):
                models.append(obj)

    return models, db_models


def create_database_connection(host: str, port: int, user: str, password: str, database: str):
    """根据命令行参数创建 MySQL 数据库连接。"""
    db = MySQLDatabase(database, host=host, port=port, user=user, password=password, charset="utf8mb4")
    return db


# MySQL 类型到 Peewee 字段类型的映射表。
MYSQL_TO_PEEWEE_TYPE = {
    "varchar": "CharField",
    "char": "CharField",
    "text": "TextField",
    "longtext": "TextField",
    "mediumtext": "TextField",
    "int": "IntegerField",
    "integer": "IntegerField",
    "bigint": "BigIntegerField",
    "float": "FloatField",
    "double": "FloatField",
    "decimal": "FloatField",
    "datetime": "DateTimeField",
    "timestamp": "DateTimeField",
    "tinyint(1)": "BooleanField",
    "tinyint": "IntegerField",
    "smallint": "IntegerField",
    "mediumint": "IntegerField",
}

PEEWEE_TO_MYSQL_TYPE = {
    "CharField": "varchar",
    "TextField": "text",
    "IntegerField": "int",
    "BigIntegerField": "bigint",
    "FloatField": "float",
    "BooleanField": "tinyint",
    "DateTimeField": "datetime",
}


def get_table_columns(db, table_name: str) -> dict:
    """读取指定数据库表的字段元信息。"""
    cursor = db.execute_sql(
        """
        SELECT
            column_name,
            data_type,
            column_type,
            is_nullable,
            column_default,
            column_key,
            extra
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        ORDER BY ordinal_position
    """,
        (db.database, table_name),
    )

    columns = {}
    for row in cursor.fetchall():
        col_name = row[0]
        data_type = row[1].lower()
        column_type = row[2].lower()
        is_nullable = row[3] == "YES"
        column_default = row[4]
        column_key = row[5]
        extra = row[6] or ""

        # 推断当前列对应的 Peewee 字段类型。
        if column_type.startswith("tinyint(1)"):
            peewee_type = "BooleanField"
        else:
            peewee_type = MYSQL_TO_PEEWEE_TYPE.get(data_type, "TextField")

        columns[col_name] = {
            "data_type": data_type,
            "column_type": column_type,
            "peewee_type": peewee_type,
            "nullable": is_nullable,
            "default": column_default,
            "is_primary": column_key == "PRI",
            "extra": extra,
        }

    return columns


def get_peewee_field_type(field: Field) -> str:
    """返回字段对象对应的 Peewee 类型名。"""
    field_class = field.__class__.__name__
    return field_class


def get_base_field_type(field: Field) -> str:
    """沿着继承链找到自定义字段底层对应的标准 Peewee 类型。"""
    # 这里列出我们视为“基础类型”的标准 Peewee 字段。
    STANDARD_TYPES = {
        "CharField",
        "TextField",
        "IntegerField",
        "BigIntegerField",
        "FloatField",
        "BooleanField",
        "DateTimeField",
        "DateField",
        "TimeField",
        "DecimalField",
        "ForeignKeyField",
        "ManyToManyField",
        "PrimaryKeyField",
        "AutoField",
    }

    # 沿着 MRO（方法解析顺序）向上查找底层标准字段类型。
    for cls in field.__class__.__mro__:
        class_name = cls.__name__
        if class_name in STANDARD_TYPES:
            return class_name

    # 如果找不到匹配的标准类型，就退回到 `TextField`。
    return "TextField"


def normalize_field_type(field: Field) -> str:
    """把字段类型规范化为便于比较的基础类型。"""
    return get_base_field_type(field)


def compare_fields(model_fields: dict, db_columns: dict) -> dict:
    """比较模型字段与数据库列，找出新增、变更和删除项。"""
    result = {
        "added": {},
        "changed": {},
        "removed": {},
    }

    # 跳过 `id`、`create_time` 之类的自动生成字段。
    skip_fields = {"id"}

    for field_name, field in model_fields.items():
        if field_name in skip_fields:
            continue

        # 先看数据库里是否已经有这个字段。
        if field_name not in db_columns:
            result["added"][field_name] = field
            logger.info(f"  New field detected: {field_name} ({field.__class__.__name__})")
        else:
            # 如果字段已存在，再检查类型是否变化。
            db_col = db_columns[field_name]
            model_base_type = normalize_field_type(field)
            db_type = db_col["peewee_type"]

            # 类型不一致时，记录为待修改项。
            if model_base_type != db_type:
                result["changed"][field_name] = (db_col, field)
                logger.info(f"  Field type changed: {field_name} ({db_type} -> {model_base_type}, actual: {field.__class__.__name__})")

    # 检测已从模型中删除、但数据库中仍存在的字段。
    for col_name, col_info in db_columns.items():
        if col_name in skip_fields:
            continue
        if col_name not in model_fields:
            result["removed"][col_name] = col_info
            logger.info(f"  Removed field detected: {col_name} ({col_info['column_type']})")

    return result


def generate_field_code(field: Field, field_name: str) -> str:
    """生成可写入迁移文件的 Peewee 字段定义代码。"""
    field_class = field.__class__.__name__

    # 迁移文件里把自定义字段类型映射成标准 Peewee 类型。
    # 这些自定义类型最终按底层标准类型落到数据库。
    custom_to_standard = {
        "LongTextField": "TextField",
        "JSONField": "TextField",
        "ListField": "TextField",
        "SerializedField": "TextField",
        "DateTimeTzField": "CharField",
    }

    # 自定义字段统一按标准类型生成代码。
    pw_field_class = custom_to_standard.get(field_class, field_class)

    # 组装字段构造参数。
    args = []

    # `CharField` 需要补充 `max_length`。
    if pw_field_class == "CharField" and hasattr(field, "max_length") and field.max_length is not None:
        args.append(f"max_length={field.max_length}")

    # 处理是否允许为空。
    if field.null:
        args.append("null=True")

    # 处理默认值。
    if field.default is not None:
        default_val = field.default
        if isinstance(default_val, str):
            # 字符串默认值要先转义引号。
            escaped = default_val.replace("'", "\\'")
            args.append(f"default='{escaped}'")
        elif isinstance(default_val, bool):
            args.append(f"default={'True' if default_val else 'False'}")
        elif isinstance(default_val, (int, float)):
            args.append(f"default={default_val}")
        elif isinstance(default_val, dict):
            args.append(f"default={default_val}")
        elif isinstance(default_val, list):
            args.append(f"default={default_val}")

    # 处理索引属性。
    if getattr(field, "index", False):
        args.append("index=True")

    # 处理唯一约束属性。
    if getattr(field, "unique", False):
        args.append("unique=True")

    args_str = ", ".join(args)
    return f"pw.{pw_field_class}({args_str})"


def generate_add_field_sql(table_name: str, field: Field, field_name: str) -> str:
    """生成为现有表追加字段所需的原始 SQL。"""
    field_class = field.__class__.__name__

    # 推断应生成的 MySQL 列类型。
    mysql_type_map = {
        "CharField": f"VARCHAR({field.max_length})" if hasattr(field, "max_length") and field.max_length else "VARCHAR(255)",
        "TextField": "LONGTEXT",
        "LongTextField": "LONGTEXT",
        "JSONField": "LONGTEXT",
        "ListField": "LONGTEXT",
        "SerializedField": "LONGTEXT",
        "IntegerField": "INT",
        "BigIntegerField": "BIGINT",
        "FloatField": "DOUBLE",
        "BooleanField": "TINYINT(1)",
        "DateTimeField": "DATETIME",
        "DateTimeTzField": f"VARCHAR({field.max_length})" if hasattr(field, "max_length") and field.max_length else "VARCHAR(255)",
    }

    mysql_type = mysql_type_map.get(field_class, "LONGTEXT")

    # 组装列定义片段。
    parts = [f"`{field_name}`", mysql_type]

    # 设置 `NULL` / `NOT NULL`。
    if field.null:
        parts.append("NULL")
    else:
        parts.append("NOT NULL")

    # 处理默认值定义。
    if field.default is not None:
        default_val = field.default
        if isinstance(default_val, str):
            escaped = default_val.replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")
        elif isinstance(default_val, bool):
            parts.append(f"DEFAULT {1 if default_val else 0}")
        elif isinstance(default_val, (int, float)):
            parts.append(f"DEFAULT {default_val}")
        elif isinstance(default_val, dict) or isinstance(default_val, list):
            import json

            escaped = json.dumps(default_val).replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")

    # 如果字段带注释，也一并写入。
    if hasattr(field, "help_text") and field.help_text:
        escaped = field.help_text.replace("'", "''")
        parts.append(f"COMMENT '{escaped}'")

    sql = f"ALTER TABLE `{table_name}` ADD COLUMN {' '.join(parts)}"

    # 如有需要，再额外补索引 SQL。
    index_sql = None
    if getattr(field, "index", False):
        index_sql = f"CREATE INDEX `idx_{table_name}_{field_name}` ON `{table_name}` (`{field_name}`)"

    return sql, index_sql


def generate_drop_field_sql(table_name: str, field_name: str) -> str:
    """生成删除字段的 SQL。"""
    return f"ALTER TABLE `{table_name}` DROP COLUMN `{field_name}`"


def generate_rollback_field_sql(table_name: str, field_name: str) -> str:
    """生成回滚时删除新增字段的 SQL。"""
    return f"ALTER TABLE `{table_name}` DROP COLUMN `{field_name}`"


def generate_rollback_add_field_sql(table_name: str, col_info: dict, field_name: str) -> str:
    """根据旧列信息生成回滚时重新加列的 SQL。"""
    mysql_type = col_info.get("column_type", "LONGTEXT")

    parts = [f"`{field_name}`", mysql_type]

    # 设置 `NULL` / `NOT NULL`。
    if col_info.get("nullable", True):
        parts.append("NULL")
    else:
        parts.append("NOT NULL")

    # 处理默认值定义。
    default_val = col_info.get("default")
    if default_val is not None:
        if isinstance(default_val, str):
            escaped = default_val.replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")
        elif isinstance(default_val, bool):
            parts.append(f"DEFAULT {1 if default_val else 0}")
        elif isinstance(default_val, (int, float)):
            parts.append(f"DEFAULT {default_val}")

    sql = f"ALTER TABLE `{table_name}` ADD COLUMN {' '.join(parts)}"

    # 如果旧列原本有普通索引，回滚时也要补回来。
    index_sql = None
    if col_info.get("column_key") == "MUL":
        index_sql = f"CREATE INDEX `idx_{table_name}_{field_name}` ON `{table_name}` (`{field_name}`)"

    return sql, index_sql


def generate_rollback_modify_sql(table_name: str, old_info: dict, field_name: str) -> str:
    """生成把字段类型改回旧定义的 SQL。"""
    # 根据旧列信息反推出原始 MySQL 类型。
    mysql_type = old_info.get("column_type", "LONGTEXT")

    # 组装列定义片段。
    parts = [f"`{field_name}`", mysql_type]

    # 设置 `NULL` / `NOT NULL`。
    if old_info.get("nullable", True):
        parts.append("NULL")
    else:
        parts.append("NOT NULL")

    # 处理默认值定义。
    if old_info.get("default") is not None:
        default_val = old_info["default"]
        if isinstance(default_val, str):
            escaped = default_val.replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")
        elif isinstance(default_val, bool):
            parts.append(f"DEFAULT {1 if default_val else 0}")
        elif isinstance(default_val, (int, float)):
            parts.append(f"DEFAULT {default_val}")

    return f"ALTER TABLE `{table_name}` MODIFY COLUMN {' '.join(parts)}"


def generate_modify_field_sql(table_name: str, field: Field, field_name: str) -> str:
    """生成修改已有字段定义的 SQL。"""
    field_class = field.__class__.__name__

    # 推断应生成的 MySQL 列类型。
    mysql_type_map = {
        "CharField": f"VARCHAR({field.max_length})" if hasattr(field, "max_length") and field.max_length else "VARCHAR(255)",
        "TextField": "LONGTEXT",
        "LongTextField": "LONGTEXT",
        "JSONField": "LONGTEXT",
        "ListField": "LONGTEXT",
        "SerializedField": "LONGTEXT",
        "IntegerField": "INT",
        "BigIntegerField": "BIGINT",
        "FloatField": "DOUBLE",
        "BooleanField": "TINYINT(1)",
        "DateTimeField": "DATETIME",
        "DateTimeTzField": f"VARCHAR({field.max_length})" if hasattr(field, "max_length") and field.max_length else "VARCHAR(255)",
    }

    mysql_type = mysql_type_map.get(field_class, "LONGTEXT")

    # 组装列定义片段。
    parts = [f"`{field_name}`", mysql_type]

    # 设置 `NULL` / `NOT NULL`。
    if field.null:
        parts.append("NULL")
    else:
        parts.append("NOT NULL")

    # 处理默认值定义。
    if field.default is not None:
        default_val = field.default
        if isinstance(default_val, str):
            escaped = default_val.replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")
        elif isinstance(default_val, bool):
            parts.append(f"DEFAULT {1 if default_val else 0}")
        elif isinstance(default_val, (int, float)):
            parts.append(f"DEFAULT {default_val}")
        elif isinstance(default_val, dict) or isinstance(default_val, list):
            import json

            escaped = json.dumps(default_val).replace("'", "''")
            parts.append(f"DEFAULT '{escaped}'")

    # 如果字段带注释，也一并写入。
    if hasattr(field, "help_text") and field.help_text:
        escaped = field.help_text.replace("'", "''")
        parts.append(f"COMMENT '{escaped}'")

    return f"ALTER TABLE `{table_name}` MODIFY COLUMN {' '.join(parts)}"


def generate_migration_content(new_tables: list, field_changes: dict, migrate_dir: str, migration_name: str, drop_fields: bool = False) -> str:
    """把检测到的结构差异组装成完整迁移文件内容。"""
    lines = [
        '"""Peewee migrations."""',
        "",
        "from contextlib import suppress",
        "",
        "import peewee as pw",
        "from peewee_migrate import Migrator",
        "",
        "",
        "with suppress(ImportError):",
        "    import playhouse.postgres_ext as pw_pext",
        "",
        "",
        "def migrate(migrator: Migrator, database: pw.Database, *, fake=False):",
        '    """Write your migrations here."""',
        "",
    ]

    # 为新表生成 `create_model` 迁移代码。
    for model in new_tables:
        table_name = model._meta.table_name
        model_name = model.__name__

        lines.append("    @migrator.create_model")
        lines.append(f"    class {model_name}(pw.Model):")

        # 收集模型上的全部字段。
        fields = model._meta.fields
        for field_name, field in fields.items():
            field_code = generate_field_code(field, field_name)
            lines.append(f"        {field_name} = {field_code}")

        lines.append("")
        lines.append("        class Meta:")
        lines.append(f'            table_name = "{table_name}"')

        # 如果模型声明了复合索引，也写入迁移文件。
        indexes = getattr(model._meta, "indexes", None)
        if indexes:
            lines.append(f"            indexes = {indexes}")

        lines.append("")

    # 为现有表新增字段生成 SQL。
    for table_name, changes in field_changes.items():
        if changes.get("added"):
            for field_name, field in changes["added"].items():
                sql, index_sql = generate_add_field_sql(table_name, field, field_name)
                lines.append(f'    migrator.sql("{sql}")')
                if index_sql:
                    lines.append(f'    migrator.sql("{index_sql}")')
                lines.append("")

    # 为现有字段类型变更生成 SQL。
    for table_name, changes in field_changes.items():
        if changes.get("changed"):
            for field_name, (old_info, field) in changes["changed"].items():
                modify_sql = generate_modify_field_sql(table_name, field, field_name)
                lines.append(f'    migrator.sql("{modify_sql}")')
                lines.append("")

    # 在允许删除字段时，为移除列生成 SQL。
    if drop_fields:
        for table_name, changes in field_changes.items():
            if changes.get("removed"):
                for field_name, col_info in changes["removed"].items():
                    drop_sql = generate_drop_field_sql(table_name, field_name)
                    lines.append(f"    # WARNING: Dropping column `{field_name}` from `{table_name}` - this will permanently delete data!")
                    lines.append(f'    migrator.sql("{drop_sql}")')
                    lines.append("")

    # 继续生成回滚逻辑。
    lines.append("")
    lines.append("def rollback(migrator: Migrator, database: pw.Database, *, fake=False):")
    lines.append('    """Write your rollback migrations here."""')
    lines.append("")

    # 回滚时先把被删除的字段加回来，避免后续步骤依赖不到它们。
    if drop_fields:
        for table_name, changes in field_changes.items():
            if changes.get("removed"):
                for field_name, col_info in changes["removed"].items():
                    add_sql, index_sql = generate_rollback_add_field_sql(table_name, col_info, field_name)
                    lines.append(f"    # Re-add dropped column `{field_name}` to `{table_name}` (data is lost)")
                    lines.append(f'    migrator.sql("{add_sql}")')
                    if index_sql:
                        lines.append(f'    migrator.sql("{index_sql}")')

    # 再回滚字段类型修改，然后才移除新增字段。
    for table_name, changes in field_changes.items():
        if changes.get("changed"):
            for field_name, (old_info, field) in changes["changed"].items():
                rollback_modify_sql = generate_rollback_modify_sql(table_name, old_info, field_name)
                lines.append("    # Note: Data values may need manual handling if type conversion caused data loss")
                lines.append(f'    migrator.sql("{rollback_modify_sql}")')

    # 使用 SQL 删除本次新增的字段。
    for table_name, changes in field_changes.items():
        if changes.get("added"):
            for field_name in changes["added"].keys():
                rollback_sql = generate_rollback_field_sql(table_name, field_name)
                lines.append(f'    migrator.sql("{rollback_sql}")')

    # 最后按逆序删除本次新增的表。
    for model in reversed(new_tables):
        table_name = model._meta.table_name
        lines.append(f'    migrator.remove_model("{table_name}")')

    lines.append("")

    return "\n".join(lines)


def create_migration(router: Router, models: list, db, name: str = "auto", drop_fields: bool = False):
    """根据模型与数据库差异自动创建新的迁移文件。"""
    try:
        # 先读取数据库里当前已有的表。
        cursor = db.execute_sql("SELECT table_name FROM information_schema.tables WHERE table_schema = %s", (db.database,))
        existing_tables = {row[0] for row in cursor.fetchall()}

        new_tables = []
        field_changes = {}

        for model in models:
            table_name = model._meta.table_name

            if table_name not in existing_tables:
                # 这是模型中新增、数据库里还不存在的表。
                new_tables.append(model)
                logger.info(f"New table detected: {table_name}")
            else:
                # 对已存在的表继续检查字段差异。
                logger.info(f"Checking existing table: {table_name}")

                # 收集模型字段，并排除自动生成项。
                model_fields = {}
                for field_name, field in model._meta.fields.items():
                    # 跳过主键和通用基础字段。
                    if field_name in ("id", "create_time", "create_date", "update_time", "update_date"):
                        continue
                    if hasattr(field, "_auto_created") and field._auto_created:
                        continue
                    model_fields[field_name] = field

                # 读取数据库中的真实列信息。
                db_columns = get_table_columns(db, table_name)

                # 比较模型字段与数据库列。
                changes = compare_fields(model_fields, db_columns)

                if changes["added"] or changes["changed"] or changes["removed"]:
                    field_changes[table_name] = changes

        # 判断本轮是否真的检测到了差异。
        has_removed = any(changes.get("removed") for changes in field_changes.values())
        if not drop_fields and has_removed:
            removed_details = []
            for table_name, changes in field_changes.items():
                if changes.get("removed"):
                    for col_name in changes["removed"]:
                        removed_details.append(f"{table_name}.{col_name}")
            logger.warning(f"Removed fields detected (not included in migration, use --drop to include): {', '.join(removed_details)}")
            # 如果本次不允许删列，就把 `removed` 从待执行变更中剔除。
            for table_name in field_changes:
                field_changes[table_name]["removed"] = {}

        if not new_tables and not any(changes["added"] or changes["changed"] for changes in field_changes.values()):
            if not (drop_fields and has_removed):
                logger.info("No schema changes detected, migration not created")
                return None

        # 生成最终迁移文件内容。
        migration_content = generate_migration_content(new_tables, field_changes, router.migrate_dir, name, drop_fields=drop_fields)

        # 通过统计现有迁移文件数量，计算下一个迁移编号。
        existing_migrations = [f for f in os.listdir(router.migrate_dir) if f.endswith(".py") and not f.startswith("_")]
        migration_num = len(existing_migrations) + 1
        migration_file = os.path.join(router.migrate_dir, f"{migration_num:03d}_{name}.py")

        with open(migration_file, "w") as f:
            f.write(migration_content)

        logger.info(f"Created migration: {migration_file}")
        return migration_file

    except Exception as e:
        logger.error(f"Failed to create migration: {e}")
        raise


def run_migrations(router: Router):
    """执行所有尚未应用的迁移。"""
    try:
        diff = router.diff
        if not diff:
            logger.info("No pending migrations to run")
            return

        router.run()
        logger.info("Migrations completed successfully")
    except Exception as e:
        logger.error(f"Failed to run migrations: {e}")
        raise


def list_migrations(router: Router):
    """列出当前版本目录下的迁移文件及其状态。"""
    todo = router.todo
    if not todo:
        logger.info("No migration files found")
        return

    logger.info("Available migrations:")
    done = set(router.done)
    for migration in todo:
        status = "applied" if migration in done else "pending"
        logger.info(f"  [{status}] {migration}")


def diff_schema(models: list, db):
    """输出模型定义与真实数据库之间的结构差异。"""
    logger.info("Checking schema differences...")

    # 这些表由 `peewee-migrate` 自己维护，需要忽略。
    IGNORE_TABLES = {"migratehistory"}

    # 收集模型对应的全部表名。
    model_tables = set()
    for model in models:
        table_name = model._meta.table_name
        model_tables.add(table_name)

    logger.info(f"Found {len(model_tables)} model tables")

    # 先读取数据库里当前已有的表。
    cursor = db.execute_sql("SELECT table_name FROM information_schema.tables WHERE table_schema = %s", (db.database,))
    existing_tables = {row[0] for row in cursor.fetchall() if row[0] not in IGNORE_TABLES}

    # 找出模型里有、数据库里没有的表。
    missing_tables = model_tables - existing_tables
    if missing_tables:
        logger.warning(f"Tables not in database ({len(missing_tables)}): {', '.join(sorted(missing_tables))}")

    # 找出数据库里有、模型里没有的表。
    extra_tables = existing_tables - model_tables
    if extra_tables:
        logger.info(f"Tables in database but not in models: {', '.join(sorted(extra_tables))}")

    # 对共同存在的表继续比较字段差异。
    common_tables = model_tables & existing_tables
    if common_tables:
        logger.info(f"\nChecking field differences for {len(common_tables)} existing tables...")

        total_added = 0
        total_changed = 0
        total_removed = 0

        for model in models:
            table_name = model._meta.table_name
            if table_name not in common_tables:
                continue

            # Get model fields
            model_fields = {}
            for field_name, field in model._meta.fields.items():
                if field_name in ("id", "create_time", "create_date", "update_time", "update_date"):
                    continue
                model_fields[field_name] = field

            # 读取数据库中的真实列信息。
            db_columns = get_table_columns(db, table_name)

            # 比较模型字段与数据库列。
            changes = compare_fields(model_fields, db_columns)

            if changes["added"]:
                total_added += len(changes["added"])
                field_details = [f"{k}:{v.__class__.__name__}" for k, v in changes["added"].items()]
                logger.info(f"  {table_name}: {len(changes['added'])} new field(s) - {field_details}")

            if changes["changed"]:
                total_changed += len(changes["changed"])
                field_details = [f"{k}:{v[1].__class__.__name__}" for k, v in changes["changed"].items()]
                logger.info(f"  {table_name}: {len(changes['changed'])} changed field(s) - {field_details}")

            if changes["removed"]:
                total_removed += len(changes["removed"])
                field_details = [f"{k}:{v['column_type']}" for k, v in changes["removed"].items()]
                logger.warning(f"  {table_name}: {len(changes['removed'])} removed field(s) - {field_details}")

        logger.info(f"\nSummary: {total_added} new fields, {total_changed} changed fields, {total_removed} removed fields")


def main():
    """解析命令行参数，并按请求执行列出、创建、迁移或对比操作。"""
    parser = argparse.ArgumentParser(
        description="Database Schema Synchronization Tool using peewee-migrate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 列出所有迁移文件。
  python db_schema_sync.py --list --host localhost --port 3306 --user root --password xxx --database rag_flow --version v0.26.4

  # 根据模型差异创建迁移。
  python db_schema_sync.py --create --host localhost --port 3306 --user root --password xxx --database rag_flow --version v0.26.4

  # 创建包含删列操作的迁移（具有破坏性）。
  python db_schema_sync.py --create --drop --host localhost --port 3306 --user root --password xxx --database rag_flow --version v0.26.4

  # 执行所有未应用的迁移。
  python db_schema_sync.py --migrate --host localhost --port 3306 --user root --password xxx --database rag_flow --version v0.26.4

  # 展示模式差异。
  python db_schema_sync.py --diff --host localhost --port 3306 --user root --password xxx --database rag_flow --version v0.26.4
""",
    )

    # 数据库连接参数。
    parser.add_argument("--host", type=str, required=True, help="MySQL host")
    parser.add_argument("--port", type=int, default=3306, help="MySQL port (default: 3306)")
    parser.add_argument("--user", type=str, required=True, help="MySQL user")
    parser.add_argument("--password", type=str, required=True, help="MySQL password")
    parser.add_argument("--database", type=str, required=True, help="MySQL database name")

    # 版本参数。
    parser.add_argument("--version", "-v", type=str, required=True, help="Version number in format vxx.xx.xx (e.g., v0.26.4)")

    # 操作类型参数。
    parser.add_argument("--list", "-l", action="store_true", help="List all migrations")
    parser.add_argument("--create", "-c", action="store_true", help="Create migration from model changes (auto-detect)")
    parser.add_argument("--migrate", "-m", action="store_true", help="Run pending migrations")
    parser.add_argument("--diff", "-d", action="store_true", help="Show schema differences")

    # 迁移行为参数。
    parser.add_argument("--name", "-n", type=str, default="auto", help="Migration name")
    parser.add_argument("--drop", action="store_true", help="Include DROP COLUMN for fields removed from models (destructive - will permanently delete data!)")

    args = parser.parse_args()

    # 校验版本号格式。
    if not validate_version(args.version):
        logger.error(f"Invalid version format: {args.version}. Expected format: vxx.xx.xx (e.g., v0.26.4)")
        sys.exit(1)

    # 确保至少指定了一种动作。
    if not any([args.list, args.create, args.migrate, args.diff]):
        parser.print_help()
        logger.error("Please specify at least one action: --list, --create, --migrate, or --diff")
        sys.exit(1)

    # 把版本号转换成目录名。
    version_dir = version_to_dirname(args.version)
    migrate_dir = os.path.join(PROJECT_BASE, "tools", "migrate", version_dir)

    logger.info(f"Version: {args.version}")
    logger.info(f"Migration directory: {migrate_dir}")

    # 如果迁移目录不存在，就先创建出来。
    os.makedirs(migrate_dir, exist_ok=True)

    # 加载数据库模型。
    logger.info("Loading database models from api/db/db_models.py...")
    models, _ = load_db_models()
    logger.info(f"Found {len(models)} model classes")

    # 创建数据库连接。
    db = create_database_connection(host=args.host, port=args.port, user=args.user, password=args.password, database=args.database)

    try:
        db.connect()
        logger.info(f"Connected to database: {args.database}")

        # 创建迁移路由器。
        router = Router(db, migrate_dir, ignore=["basemodel", "base_model", "migratehistory"])

        # 依次执行用户请求的动作。
        if args.list:
            list_migrations(router)

        if args.create:
            create_migration(router, models, db, args.name, drop_fields=args.drop)

        if args.migrate:
            run_migrations(router)

        if args.diff:
            diff_schema(models, db)

    finally:
        if not db.is_closed():
            db.close()
            logger.info("Database connection closed")

    logger.info("Done.")


if __name__ == "__main__":
    main()
