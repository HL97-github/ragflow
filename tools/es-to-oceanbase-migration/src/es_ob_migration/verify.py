"""
================================================================================
RAGFlow 迁移结果校验模块。
================================================================================

【这个文件是干什么的？】
  RAGFlow 迁移结果校验模块。
  该模块负责对比 Elasticsearch 与 OceanBase 中的文档数量和样本文档内容，以评估迁移质量。
  文件用于迁移后的自动验证阶段，帮助 CLI 工具快速发现缺失数据、字段不一致和抽样匹配率异常。
  这里关注的是迁移结果一致性校验，不负责执行具体迁移动作。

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
from dataclasses import dataclass, field
from typing import Any

from .es_client import ESClient
from .ob_client import OBClient
from .schema import ARRAY_COLUMNS, JSON_COLUMNS

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """表示一次迁移校验的结果。"""

    es_index: str
    ob_table: str

    # 数量统计
    es_count: int = 0
    ob_count: int = 0
    count_match: bool = False
    count_diff: int = 0

    # 抽样校验
    sample_size: int = 0
    samples_verified: int = 0
    samples_matched: int = 0
    sample_match_rate: float = 0.0

    # 不匹配详情
    missing_in_ob: list[str] = field(default_factory=list)
    data_mismatches: list[dict[str, Any]] = field(default_factory=list)

    # 总体结果
    passed: bool = False
    message: str = ""


class MigrationVerifier:
    """校验 RAGFlow 迁移后的数据一致性。"""

    # 校验时默认比较的字段。
    VERIFY_FIELDS = [
        "id",
        "kb_id",
        "doc_id",
        "docnm_kwd",
        "content_with_weight",
        "available_int",
        "create_time",
    ]

    def __init__(
        self,
        es_client: ESClient,
        ob_client: OBClient,
    ):
        """
        初始化校验器。

        Args:
            es_client: Elasticsearch 客户端。
            ob_client: OceanBase 客户端。
        """
        self.es_client = es_client
        self.ob_client = ob_client

    def verify(
        self,
        es_index: str,
        ob_table: str,
        sample_size: int = 100,
        primary_key: str = "id",
        verify_fields: list[str] | None = None,
    ) -> VerificationResult:
        """
        通过比对 ES 与 OceanBase 数据来校验迁移结果。

        Args:
            es_index: Elasticsearch 索引名。
            ob_table: OceanBase 表名。
            sample_size: 抽样校验的文档数。
            primary_key: 主键列名。
            verify_fields: 需要校验的字段列表，`None` 表示使用默认字段。

        Returns:
            包含详细信息的校验结果对象。
        """
        result = VerificationResult(
            es_index=es_index,
            ob_table=ob_table,
        )

        if verify_fields is None:
            verify_fields = self.VERIFY_FIELDS

        # 第 1 步：校验文档总数。
        logger.info("Verifying document counts...")

        result.es_count = self.es_client.count_documents(es_index)
        result.ob_count = self.ob_client.count_rows(ob_table)

        result.count_diff = abs(result.es_count - result.ob_count)
        result.count_match = result.count_diff == 0

        logger.info(f"Document counts - ES: {result.es_count}, OB: {result.ob_count}, Diff: {result.count_diff}")

        # 第 2 步：执行抽样校验。
        result.sample_size = min(sample_size, result.es_count)

        if result.sample_size > 0:
            logger.info(f"Verifying {result.sample_size} sample documents...")
            self._verify_samples(es_index, ob_table, result, primary_key, verify_fields)

        # 第 3 步：汇总最终判定结果。
        self._determine_result(result)

        logger.info(result.message)
        return result

    def _verify_samples(
        self,
        es_index: str,
        ob_table: str,
        result: VerificationResult,
        primary_key: str,
        verify_fields: list[str],
    ):
        """校验抽样文档是否一致。"""
        # 从 ES 读取样本文档。
        es_samples = self.es_client.get_sample_documents(es_index, result.sample_size)

        for es_doc in es_samples:
            result.samples_verified += 1
            doc_id = es_doc.get("_id") or es_doc.get("id")

            if not doc_id:
                logger.warning("Document without ID found")
                continue

            # 从 OceanBase 中读取对应文档。
            ob_doc = self.ob_client.get_row_by_id(ob_table, doc_id)

            if ob_doc is None:
                result.missing_in_ob.append(doc_id)
                continue

            # 比较两端文档内容。
            match, differences = self._compare_documents(es_doc, ob_doc, verify_fields)

            if match:
                result.samples_matched += 1
            else:
                result.data_mismatches.append(
                    {
                        "id": doc_id,
                        "differences": differences,
                    }
                )

        # 计算抽样匹配率。
        if result.samples_verified > 0:
            result.sample_match_rate = result.samples_matched / result.samples_verified

    def _compare_documents(
        self,
        es_doc: dict[str, Any],
        ob_doc: dict[str, Any],
        verify_fields: list[str],
    ) -> tuple[bool, list[dict[str, Any]]]:
        """
        比较 ES 文档与 OceanBase 行记录。

        Returns:
            返回 `(是否匹配, 差异列表)` 元组。
        """
        differences = []

        for field_name in verify_fields:
            es_value = es_doc.get(field_name)
            ob_value = ob_doc.get(field_name)

            # 两边都为空时视为一致。
            if es_value is None and ob_value is None:
                continue

            # 按字段类型执行特化比较。
            if not self._values_equal(field_name, es_value, ob_value):
                differences.append(
                    {
                        "field": field_name,
                        "es_value": es_value,
                        "ob_value": ob_value,
                    }
                )

        return len(differences) == 0, differences

    def _values_equal(self, field_name: str, es_value: Any, ob_value: Any) -> bool:
        """按字段类型语义比较两个值是否相等。"""
        if es_value is None and ob_value is None:
            return True

        if es_value is None or ob_value is None:
            # 只有一侧为空时视为不一致。
            return False

        # 处理数组字段，OceanBase 中通常存成 JSON 字符串。
        if field_name in ARRAY_COLUMNS:
            if isinstance(ob_value, str):
                try:
                    ob_value = json.loads(ob_value)
                except json.JSONDecodeError:
                    pass
            if isinstance(es_value, list) and isinstance(ob_value, list):
                return set(str(x) for x in es_value) == set(str(x) for x in ob_value)

        # 处理 JSON 字段。
        if field_name in JSON_COLUMNS:
            if isinstance(ob_value, str):
                try:
                    ob_value = json.loads(ob_value)
                except json.JSONDecodeError:
                    pass
            if isinstance(es_value, str):
                try:
                    es_value = json.loads(es_value)
                except json.JSONDecodeError:
                    pass
            return es_value == ob_value

        # `content_with_weight` 可能在两端使用不同承载形式。
        if field_name == "content_with_weight":
            if isinstance(ob_value, str) and isinstance(es_value, dict):
                try:
                    ob_value = json.loads(ob_value)
                except json.JSONDecodeError:
                    pass

        # `kb_id` 在 ES 中有时是列表。
        if field_name == "kb_id":
            if isinstance(es_value, list) and len(es_value) > 0:
                es_value = es_value[0]

        # 兜底使用字符串比较。
        return str(es_value) == str(ob_value)

    def _determine_result(self, result: VerificationResult):
        """根据统计结果与样本结果给出最终判定。"""
        # 允许极小的数量偏差，例如迁移期间有新增文档。
        count_tolerance = 0.01  # 允许 1% 的数量偏差。
        count_ok = result.count_match or (result.es_count > 0 and result.count_diff / result.es_count <= count_tolerance)

        if count_ok and result.sample_match_rate >= 0.99:
            result.passed = True
            result.message = f"Verification PASSED. ES: {result.es_count:,}, OB: {result.ob_count:,}. Sample match rate: {result.sample_match_rate:.2%}"
        elif count_ok and result.sample_match_rate >= 0.95:
            result.passed = True
            result.message = f"Verification PASSED with warnings. ES: {result.es_count:,}, OB: {result.ob_count:,}. Sample match rate: {result.sample_match_rate:.2%}"
        else:
            result.passed = False
            issues = []
            if not count_ok:
                issues.append(f"Count mismatch (ES: {result.es_count}, OB: {result.ob_count}, diff: {result.count_diff})")
            if result.sample_match_rate < 0.95:
                issues.append(f"Low sample match rate: {result.sample_match_rate:.2%}")
            if result.missing_in_ob:
                issues.append(f"{len(result.missing_in_ob)} documents missing in OB")
            result.message = f"Verification FAILED: {'; '.join(issues)}"

    def generate_report(self, result: VerificationResult) -> str:
        """生成可供 CLI 展示的校验报告文本。"""
        lines = [
            "",
            "=" * 60,
            "Migration Verification Report",
            "=" * 60,
            f"ES Index:  {result.es_index}",
            f"OB Table:  {result.ob_table}",
        ]

        lines.extend(
            [
                "",
                "Document Counts:",
                f"  Elasticsearch: {result.es_count:,}",
                f"  OceanBase:     {result.ob_count:,}",
                f"  Difference:    {result.count_diff:,}",
                f"  Match:         {'Yes' if result.count_match else 'No'}",
                "",
                "Sample Verification:",
                f"  Sample Size:   {result.sample_size}",
                f"  Verified:      {result.samples_verified}",
                f"  Matched:       {result.samples_matched}",
                f"  Match Rate:    {result.sample_match_rate:.2%}",
                "",
            ]
        )

        if result.missing_in_ob:
            lines.append(f"Missing in OceanBase ({len(result.missing_in_ob)}):")
            for doc_id in result.missing_in_ob[:5]:
                lines.append(f"  - {doc_id}")
            if len(result.missing_in_ob) > 5:
                lines.append(f"  ... and {len(result.missing_in_ob) - 5} more")
            lines.append("")

        if result.data_mismatches:
            lines.append(f"Data Mismatches ({len(result.data_mismatches)}):")
            for mismatch in result.data_mismatches[:3]:
                lines.append(f"  - ID: {mismatch['id']}")
                for diff in mismatch.get("differences", [])[:2]:
                    lines.append(f"    {diff['field']}: ES={diff['es_value']}, OB={diff['ob_value']}")
            if len(result.data_mismatches) > 3:
                lines.append(f"  ... and {len(result.data_mismatches) - 3} more")
            lines.append("")

        lines.extend(
            [
                "=" * 60,
                f"Result: {'PASSED' if result.passed else 'FAILED'}",
                result.message,
                "=" * 60,
                "",
            ]
        )

        return "\n".join(lines)
