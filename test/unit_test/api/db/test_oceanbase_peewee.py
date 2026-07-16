"""
模块概述：
本模块收集 `test/unit_test/api/db/test_oceanbase_peewee.py` 的单元测试，围绕 `oceanbase peewee` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from api.db.db_models import (
    RetryingPooledOceanBaseDatabase,
    PooledDatabase,
    DatabaseLock,
    TextFieldType,
)


class TestOceanBaseDatabase:
    """归类 `TestOceanBaseDatabase` 相关的测试场景，便于集中阅读断言意图。"""

    def test_oceanbase_database_class_exists(self):
        """验证 `测试 oceanbase database class 存在` 场景的行为与断言结果保持一致。"""
        assert RetryingPooledOceanBaseDatabase is not None

    def test_oceanbase_in_pooled_database_enum(self):
        """验证 `测试 oceanbase 在 pooled database enum` 场景的行为与断言结果保持一致。"""
        assert hasattr(PooledDatabase, "OCEANBASE")
        assert PooledDatabase.OCEANBASE.value == RetryingPooledOceanBaseDatabase

    def test_oceanbase_in_database_lock_enum(self):
        """验证 `测试 oceanbase 在 database lock enum` 场景的行为与断言结果保持一致。"""
        assert hasattr(DatabaseLock, "OCEANBASE")

    def test_oceanbase_in_text_field_type_enum(self):
        """验证 `测试 oceanbase 在 文本 field 类型 enum` 场景的行为与断言结果保持一致。"""
        assert hasattr(TextFieldType, "OCEANBASE")
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert TextFieldType.OCEANBASE.value == "LONGTEXT"

    def test_oceanbase_database_inherits_mysql(self):
        """验证 `测试 oceanbase database inherits mysql` 场景的行为与断言结果保持一致。"""
        from playhouse.pool import PooledMySQLDatabase

        assert issubclass(RetryingPooledOceanBaseDatabase, PooledMySQLDatabase)

    def test_oceanbase_database_init(self):
        """验证 `测试 oceanbase database init` 场景的行为与断言结果保持一致。"""
        db = RetryingPooledOceanBaseDatabase(
            "test_db",
            host="localhost",
            port=2881,
            user="root",
            password="password",
        )
        assert db is not None
        assert db.max_retries == 5  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert db.retry_delay == 1  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_oceanbase_database_custom_retries(self):
        """验证 `测试 oceanbase database custom retries` 场景的行为与断言结果保持一致。"""
        db = RetryingPooledOceanBaseDatabase(
            "test_db",
            host="localhost",
            max_retries=10,
            retry_delay=2,
        )
        assert db.max_retries == 10
        assert db.retry_delay == 2

    def test_pooled_database_enum_values(self):
        """验证 `测试 pooled database enum values` 场景的行为与断言结果保持一致。"""
        expected = {"MYSQL", "OCEANBASE", "POSTGRES"}
        actual = {e.name for e in PooledDatabase}
        assert expected.issubset(actual), f"Missing: {expected - actual}"

    def test_database_lock_enum_values(self):
        """验证 `测试 database lock enum values` 场景的行为与断言结果保持一致。"""
        expected = {"MYSQL", "OCEANBASE", "POSTGRES"}
        actual = set(DatabaseLock.__members__.keys())
        assert expected.issubset(actual), f"Missing: {expected - actual}"


class TestOceanBaseConfiguration:
    """归类 `TestOceanBaseConfiguration` 相关的测试场景，便于集中阅读断言意图。"""

    def test_settings_default_to_mysql(self):
        """验证 `测试 settings 默认 到 mysql` 场景的行为与断言结果保持一致。"""
        import os

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        original = os.environ.get("DB_TYPE")

        try:
            # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
            if "DB_TYPE" in os.environ:
                del os.environ["DB_TYPE"]

            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            from common import settings

            settings.DATABASE_TYPE = os.getenv("DB_TYPE", "mysql")

            assert settings.DATABASE_TYPE == "mysql"
        finally:
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            if original:
                os.environ["DB_TYPE"] = original

    def test_settings_can_use_oceanbase(self):
        """验证 `测试 settings can 使用 oceanbase` 场景的行为与断言结果保持一致。"""
        import os

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        original = os.environ.get("DB_TYPE")

        try:
            os.environ["DB_TYPE"] = "oceanbase"

            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            from common import settings

            settings.DATABASE_TYPE = os.getenv("DB_TYPE", "mysql")

            assert settings.DATABASE_TYPE == "oceanbase"
        finally:
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            if original:
                os.environ["DB_TYPE"] = original
            else:
                if "DB_TYPE" in os.environ:
                    del os.environ["DB_TYPE"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
