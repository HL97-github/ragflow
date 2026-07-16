"""
================================================================================
迁移校验逻辑测试模块。
================================================================================

【这个文件是干什么的？】
  迁移校验逻辑测试模块。
  该模块覆盖校验结果对象、数量对比、样本比对、字段值比较以及报告生成等行为。
  测试目标是一个把 Elasticsearch 数据与 Schema 迁移到 OceanBase 的命令行工具中的校验层实现。
  文件中的断言用于确认迁移完成后的自动校验逻辑能够稳定发现缺失与不一致数据。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import pytest
from unittest.mock import Mock

from es_ob_migration.verify import MigrationVerifier, VerificationResult


class TestVerificationResult:
    """验证 `VerificationResult` 数据类的行为。"""

    def test_create_basic_result(self):
        """验证可以创建基础校验结果对象。"""
        result = VerificationResult(
            es_index="ragflow_test",
            ob_table="ragflow_test",
        )

        assert result.es_index == "ragflow_test"
        assert result.ob_table == "ragflow_test"
        assert result.es_count == 0
        assert result.ob_count == 0
        assert result.passed is False

    def test_result_default_values(self):
        """验证默认字段取值。"""
        result = VerificationResult(
            es_index="test",
            ob_table="test",
        )

        assert result.count_match is False
        assert result.count_diff == 0
        assert result.sample_size == 0
        assert result.samples_verified == 0
        assert result.samples_matched == 0
        assert result.sample_match_rate == 0.0
        assert result.missing_in_ob == []
        assert result.data_mismatches == []
        assert result.message == ""

    def test_result_with_counts(self):
        """验证可携带数量统计信息。"""
        result = VerificationResult(
            es_index="test",
            ob_table="test",
            es_count=1000,
            ob_count=1000,
            count_match=True,
        )

        assert result.es_count == 1000
        assert result.ob_count == 1000
        assert result.count_match is True


class TestMigrationVerifier:
    """验证 `MigrationVerifier` 的行为。"""

    @pytest.fixture
    def mock_es_client(self):
        """创建模拟 ES 客户端。"""
        client = Mock()
        client.count_documents = Mock(return_value=100)
        client.get_sample_documents = Mock(return_value=[])
        return client

    @pytest.fixture
    def mock_ob_client(self):
        """创建模拟 OB 客户端。"""
        client = Mock()
        client.count_rows = Mock(return_value=100)
        client.get_row_by_id = Mock(return_value=None)
        return client

    @pytest.fixture
    def verifier(self, mock_es_client, mock_ob_client):
        """使用模拟客户端创建校验器。"""
        return MigrationVerifier(mock_es_client, mock_ob_client)

    def test_verify_counts_match(self, mock_es_client, mock_ob_client):
        """验证数量一致时的校验结果。"""
        mock_es_client.count_documents.return_value = 1000
        mock_ob_client.count_rows.return_value = 1000
        mock_es_client.get_sample_documents.return_value = []

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("ragflow_test", "ragflow_test", sample_size=0)

        assert result.es_count == 1000
        assert result.ob_count == 1000
        assert result.count_match is True
        assert result.count_diff == 0

    def test_verify_counts_mismatch(self, mock_es_client, mock_ob_client):
        """验证数量不一致时的校验结果。"""
        mock_es_client.count_documents.return_value = 1000
        mock_ob_client.count_rows.return_value = 950
        mock_es_client.get_sample_documents.return_value = []

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("ragflow_test", "ragflow_test", sample_size=0)

        assert result.es_count == 1000
        assert result.ob_count == 950
        assert result.count_match is False
        assert result.count_diff == 50

    def test_verify_samples_all_match(self, mock_es_client, mock_ob_client):
        """验证样本文档全部匹配时的结果。"""
        # 准备 ES 样本文档。
        es_samples = [{"_id": f"doc_{i}", "id": f"doc_{i}", "kb_id": "kb_001", "content_with_weight": f"content_{i}"} for i in range(10)]
        mock_es_client.count_documents.return_value = 100
        mock_es_client.get_sample_documents.return_value = es_samples

        # 准备 OB 端对应的匹配文档。
        def get_row(table, doc_id):
            """返回与样本文档对应的模拟 OceanBase 记录。"""
            return {"id": doc_id, "kb_id": "kb_001", "content_with_weight": f"content_{doc_id.split('_')[1]}"}

        mock_ob_client.count_rows.return_value = 100
        mock_ob_client.get_row_by_id.side_effect = get_row

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("ragflow_test", "ragflow_test", sample_size=10)

        assert result.samples_verified == 10
        assert result.samples_matched == 10
        assert result.sample_match_rate == 1.0

    def test_verify_samples_some_missing(self, mock_es_client, mock_ob_client):
        """验证部分样本文档缺失时的结果。"""
        es_samples = [{"_id": f"doc_{i}", "id": f"doc_{i}", "kb_id": "kb_001"} for i in range(10)]
        mock_es_client.count_documents.return_value = 100
        mock_es_client.get_sample_documents.return_value = es_samples

        # 只返回部分文档。
        def get_row(table, doc_id):
            """仅为部分样本返回模拟 OceanBase 记录。"""
            idx = int(doc_id.split("_")[1])
            if idx < 7:  # 仅返回前 7 条。
                return {"id": doc_id, "kb_id": "kb_001"}
            return None

        mock_ob_client.count_rows.return_value = 100
        mock_ob_client.get_row_by_id.side_effect = get_row

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("ragflow_test", "ragflow_test", sample_size=10)

        assert result.samples_verified == 10
        assert result.samples_matched == 7
        assert len(result.missing_in_ob) == 3

    def test_verify_samples_data_mismatch(self, mock_es_client, mock_ob_client):
        """验证样本文档字段不匹配时的结果。"""
        es_samples = [{"_id": "doc_1", "id": "doc_1", "kb_id": "kb_001", "available_int": 1}]
        mock_es_client.count_documents.return_value = 100
        mock_es_client.get_sample_documents.return_value = es_samples

        # 返回字段不同的文档。
        mock_ob_client.count_rows.return_value = 100
        mock_ob_client.get_row_by_id.return_value = {
            "id": "doc_1",
            "kb_id": "kb_002",
            "available_int": 0,  # 字段值刻意设置为不同。
        }

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("ragflow_test", "ragflow_test", sample_size=1)

        assert result.samples_verified == 1
        assert result.samples_matched == 0
        assert len(result.data_mismatches) == 1

    def test_values_equal_none_values(self, verifier):
        """验证空值比较逻辑。"""
        assert verifier._values_equal("field", None, None) is True
        assert verifier._values_equal("field", "value", None) is False
        assert verifier._values_equal("field", None, "value") is False

    def test_values_equal_array_columns(self, verifier):
        """验证数组列的值比较逻辑。"""
        # OceanBase 侧数组通常存为 JSON 字符串。
        assert verifier._values_equal("important_kwd", ["key1", "key2"], '["key1", "key2"]') is True

        # 数组比较时元素顺序不应影响结果。
        assert verifier._values_equal("important_kwd", ["key2", "key1"], '["key1", "key2"]') is True

    def test_values_equal_json_columns(self, verifier):
        """验证 JSON 列的值比较逻辑。"""
        assert verifier._values_equal("metadata", {"author": "John"}, '{"author": "John"}') is True

    def test_values_equal_kb_id_list(self, verifier):
        """验证 ES 中 `kb_id` 为列表时的比较逻辑。"""
        # ES 中的 `kb_id` 有时会保存成列表。
        assert verifier._values_equal("kb_id", ["kb_001", "kb_002"], "kb_001") is True

    def test_values_equal_content_with_weight_dict(self, verifier):
        """验证 `content_with_weight` 的跨格式比较逻辑。"""
        assert verifier._values_equal("content_with_weight", {"text": "content", "weight": 1.0}, '{"text": "content", "weight": 1.0}') is True

    def test_determine_result_passed(self, mock_es_client, mock_ob_client):
        """验证通过校验时的结果判定。"""
        mock_es_client.count_documents.return_value = 1000
        mock_ob_client.count_rows.return_value = 1000

        es_samples = [{"_id": f"doc_{i}", "id": f"doc_{i}", "kb_id": "kb_001"} for i in range(100)]
        mock_es_client.get_sample_documents.return_value = es_samples
        mock_ob_client.get_row_by_id.side_effect = lambda t, d: {"id": d, "kb_id": "kb_001"}

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("test", "test", sample_size=100)

        assert result.passed is True
        assert "PASSED" in result.message

    def test_determine_result_failed_count(self, mock_es_client, mock_ob_client):
        """验证数量差异过大时的失败判定。"""
        mock_es_client.count_documents.return_value = 1000
        mock_ob_client.count_rows.return_value = 500  # 差异足够大，应判定失败。
        mock_es_client.get_sample_documents.return_value = []

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("test", "test", sample_size=0)

        assert result.passed is False
        assert "FAILED" in result.message

    def test_determine_result_failed_samples(self, mock_es_client, mock_ob_client):
        """验证样本校验失败时的结果判定。"""
        mock_es_client.count_documents.return_value = 100
        mock_ob_client.count_rows.return_value = 100

        es_samples = [{"_id": f"doc_{i}", "id": f"doc_{i}"} for i in range(10)]
        mock_es_client.get_sample_documents.return_value = es_samples
        mock_ob_client.get_row_by_id.return_value = None  # 所有样本都缺失。

        verifier = MigrationVerifier(mock_es_client, mock_ob_client)
        result = verifier.verify("test", "test", sample_size=10)

        assert result.passed is False

    def test_generate_report(self, verifier):
        """验证报告文本生成功能。"""
        result = VerificationResult(
            es_index="ragflow_test",
            ob_table="ragflow_test",
            es_count=1000,
            ob_count=1000,
            count_match=True,
            count_diff=0,
            sample_size=100,
            samples_verified=100,
            samples_matched=100,
            sample_match_rate=1.0,
            passed=True,
            message="Verification PASSED",
        )

        report = verifier.generate_report(result)

        assert "ragflow_test" in report
        assert "1,000" in report
        assert "PASSED" in report
        assert "100.00%" in report

    def test_generate_report_with_missing(self, verifier):
        """验证缺失文档场景下的报告生成。"""
        result = VerificationResult(
            es_index="test",
            ob_table="test",
            es_count=100,
            ob_count=95,
            count_match=False,
            count_diff=5,
            sample_size=10,
            samples_verified=10,
            samples_matched=8,
            sample_match_rate=0.8,
            missing_in_ob=["doc_1", "doc_2"],
            passed=False,
            message="Verification FAILED",
        )

        report = verifier.generate_report(result)

        assert "Missing in OceanBase" in report
        assert "doc_1" in report
        assert "FAILED" in report

    def test_generate_report_with_mismatches(self, verifier):
        """验证数据不一致场景下的报告生成。"""
        result = VerificationResult(
            es_index="test",
            ob_table="test",
            es_count=100,
            ob_count=100,
            count_match=True,
            sample_size=10,
            samples_verified=10,
            samples_matched=8,
            sample_match_rate=0.8,
            data_mismatches=[{"id": "doc_1", "differences": [{"field": "kb_id", "es_value": "kb_001", "ob_value": "kb_002"}]}],
            passed=False,
            message="Verification FAILED",
        )

        report = verifier.generate_report(result)

        assert "Data Mismatches" in report
        assert "doc_1" in report
        assert "kb_id" in report


class TestValueComparison:
    """验证值比较逻辑的边界场景。"""

    @pytest.fixture
    def verifier(self):
        """使用模拟客户端创建校验器。"""
        return MigrationVerifier(Mock(), Mock())

    def test_string_comparison(self, verifier):
        """验证字符串比较。"""
        assert verifier._values_equal("field", "value", "value") is True
        assert verifier._values_equal("field", "value1", "value2") is False

    def test_integer_comparison(self, verifier):
        """验证整数比较时会统一转成字符串。"""
        assert verifier._values_equal("field", 123, "123") is True
        assert verifier._values_equal("field", "123", 123) is True

    def test_float_comparison(self, verifier):
        """验证浮点数比较。"""
        assert verifier._values_equal("field", 1.5, "1.5") is True

    def test_boolean_comparison(self, verifier):
        """验证布尔值比较。"""
        assert verifier._values_equal("field", True, "True") is True
        assert verifier._values_equal("field", False, "False") is True

    def test_empty_array_comparison(self, verifier):
        """验证空数组比较。"""
        assert verifier._values_equal("important_kwd", [], "[]") is True

    def test_nested_json_comparison(self, verifier):
        """验证嵌套 JSON 的比较逻辑。"""
        es_value = {"nested": {"key": "value"}}
        ob_value = '{"nested": {"key": "value"}}'
        assert verifier._values_equal("metadata", es_value, ob_value) is True
