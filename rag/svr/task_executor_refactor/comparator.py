#
# 版权所有 2024 The InfiniFlow Authors。保留所有权利。
#
# 本文件遵循 Apache License 2.0（下称“许可证”）发布；
# 除非遵循该许可证，否则不得使用此文件。
# 你可以在下述地址获取许可证副本：
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# 除非适用法律要求或以书面形式另行约定，否则本软件
# 均按“原样”分发，不附带任何明示或暗示担保，
# 包括但不限于任何形式的明示或暗示条件与保证。
# 有关权限与限制的具体条款，请参见许可证正文。
# 许可证中的限制条款同样适用。

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明重构版任务执行器中与 `comparator` 相关的执行逻辑。
  - 围绕解析任务、后处理、RAPTOR 或数据流流程拆分职责。
  - 为 `TaskManager` / `TaskHandler` 等上层调度对象提供可复用实现。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`ContextComparator`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import logging
from typing import Any, List, Optional, Set

from rag.svr.task_executor_refactor.recording_context import BaseRecordingContext
from rag.svr.task_executor_refactor.report_generator import (
    ComparisonResult,
    ComparisonReport,
)
from rag.svr.task_executor_refactor.write_operation_interceptor import ALLOWED_METHOD_NAMES


class ContextComparator:
    """
    概述：
        封装类 `ContextComparator` 的相关职责。
    
    职责：
    - 为当前模块提供面向对象的状态组织与方法分发能力。
    - 具体行为以类方法、属性以及调用链约定为准。
    
    继承关系：
        基类：无显式基类。
    
    补充说明：
        这里补充中文学习注释，不调整类的字段、方法或运行逻辑。
    """

    # 浮点比较的默认容差。
    DEFAULT_FLOAT_TOLERANCE = 1e-6

    # 比较前需要从字典中剔除的键（通常是非确定性值）。
    DICT_KEYS_TO_STRIP = {"seconds", "_created_time", "_elapsed_time"}

    # 表示计数的键，应按数字比较。
    COUNT_KEYS = {
        "outline_entry_count",
        "tags_applied_count",
        "final_chunk_count",
        "final_chunk_ids_count",
        "chunk_count",
        "chunk_ids_count",
        "token_count",
        "raptor_token_count",
    }

    # 承载分块数据、需要参与比较的键。
    CHUNK_KEYS = {
        "toc_chunk",
        "raw_chunks",
        "final_chunks",
        "chunks",
        "raptor_chunks",
        "docs_after_prep",
        "dataflow_chunks",
    }

    def __init__(self, float_tolerance: float = None):
        """
        概述：
            初始化当前对象的运行状态。
        
        参数：
        - `self`：当前实例。
        - `float_tolerance`：参数 `float_tolerance`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        self.float_tolerance = self.DEFAULT_FLOAT_TOLERANCE if float_tolerance is None else float_tolerance

    def _strip_non_deterministic_fields(self, data: dict) -> dict:
        """
        概述：
            执行`ContextComparator._strip_non_deterministic_fields`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `data`：参数 `data`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        import copy

        result = copy.copy(data)
        for key, value in result.items():
            if isinstance(value, dict):
                # 创建一个移除了非确定性键的新字典。
                cleaned = {k: v for k, v in value.items() if k not in self.DICT_KEYS_TO_STRIP}
                result[key] = cleaned
        return result

    @staticmethod
    def _get_key_values_to_compare(prod_data_all: dict):
        """
        概述：
            执行`ContextComparator._get_key_values_to_compare`相关逻辑。
        
        参数：
        - `prod_data_all`：参数 `prod_data_all`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """

        prod_data = dict()
        for key, value in prod_data_all.items():
            if key in ALLOWED_METHOD_NAMES:
                continue
            if key.endswith("_time"):
                continue
            if key.startswith("settings.docStoreConn."):
                continue
            prod_data[key] = value
        return prod_data

    def compare(
        self,
        task_id: str,
        ctx_production: BaseRecordingContext,
        ctx_dry_run: BaseRecordingContext,
        comparison_keys: List[str] = None,
    ) -> ComparisonReport:
        """
        概述：
            执行`ContextComparator.compare`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `task_id`：任务 ID。
        - `ctx_production`：参数 `ctx_production`，含义以当前调用链约定为准。
        - `ctx_dry_run`：参数 `ctx_dry_run`，含义以当前调用链约定为准。
        - `comparison_keys`：参数 `comparison_keys`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        report = ComparisonReport(task_id=task_id)

        # 汇总两个上下文中的全部键。
        prod_data_all = ctx_production.get_all_func_return_values() if ctx_production else {}
        prod_data = self._get_key_values_to_compare(prod_data_all)
        dry_run_data_all = ctx_dry_run.get_all_func_return_values() if ctx_dry_run else {}
        dry_run_data = self._get_key_values_to_compare(dry_run_data_all)

        # 从字典值中剔除非确定性字段（例如 `seconds`）。
        prod_data = self._strip_non_deterministic_fields(prod_data)
        dry_run_data = self._strip_non_deterministic_fields(dry_run_data)

        # 确定需要比较的键。
        if comparison_keys:
            keys_to_compare = set(comparison_keys)
        else:
            keys_to_compare = set(prod_data.keys()) | set(dry_run_data.keys())

        # 查找缺失的键。
        prod_keys = set(prod_data.keys())
        dry_run_keys = set(dry_run_data.keys())

        report.missing_in_production = sorted(dry_run_keys - prod_keys)
        report.missing_in_dry_run = sorted(prod_keys - dry_run_keys)

        # 逐个比较键值。
        for key in sorted(keys_to_compare):
            if key in prod_data and key in dry_run_data:
                result = self.compare_value(key, prod_data[key], dry_run_data[key])
                report.details.append(result)
                if result.match:
                    report.matched_keys += 1
                else:
                    report.mismatched_keys += 1
                    logging.info(f"---prod:{prod_data[key]} diff with dry run:{dry_run_data[key]}")

        report.total_keys = report.matched_keys + report.mismatched_keys
        return report

    def compare_value(
        self,
        key: str,
        prod_value: Any,
        dry_run_value: Any,
    ) -> ComparisonResult:
        """
        概述：
            比较`ContextComparator.compare_value`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `prod_value`：参数 `prod_value`，含义以当前调用链约定为准。
        - `dry_run_value`：参数 `dry_run_value`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        # 处理 `None` 场景。
        if prod_value is None and dry_run_value is None:
            return ComparisonResult(key=key, match=True)
        if prod_value is None or dry_run_value is None:
            return ComparisonResult(
                key=key,
                match=False,
                production_value=prod_value,
                dry_run_value=dry_run_value,
                diff_details="One value is None",
            )

        # 处理布尔值。
        if isinstance(prod_value, bool) and isinstance(dry_run_value, bool):
            match = prod_value == dry_run_value
            return ComparisonResult(
                key=key,
                match=match,
                production_value=prod_value,
                dry_run_value=dry_run_value,
                diff_details=None if match else "Boolean values differ",
            )

        # 处理列表（分块集合）。
        if isinstance(prod_value, list) and isinstance(dry_run_value, list):
            if key in self.CHUNK_KEYS:
                return self._compare_chunks(key, prod_value, dry_run_value)
            return self._compare_lists(key, prod_value, dry_run_value)

        # 处理字典。
        if isinstance(prod_value, dict) and isinstance(dry_run_value, dict):
            return self._compare_dicts(key, prod_value, dry_run_value)

        # 处理数值。
        if isinstance(prod_value, (int, float)) and isinstance(dry_run_value, (int, float)):
            return self._compare_numbers(key, prod_value, dry_run_value)

        # 处理字符串。
        if isinstance(prod_value, str) and isinstance(dry_run_value, str):
            match = prod_value == dry_run_value
            return ComparisonResult(
                key=key,
                match=match,
                production_value=prod_value,
                dry_run_value=dry_run_value,
                diff_details=None if match else "String values differ",
            )

        # 默认先尝试直接判等。
        match = prod_value == dry_run_value
        return ComparisonResult(
            key=key,
            match=match,
            production_value=prod_value,
            dry_run_value=dry_run_value,
            diff_details=None if match else "Values differ",
        )

    @classmethod
    def _compare_lists(cls, key: str, prod_list: list, dry_run_list: list) -> ComparisonResult:
        """
        概述：
            执行`ContextComparator._compare_lists`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `prod_list`：参数 `prod_list`，含义以当前调用链约定为准。
        - `dry_run_list`：参数 `dry_run_list`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if len(prod_list) != len(dry_run_list):
            return ComparisonResult(
                key=key,
                match=False,
                production_value=len(prod_list),
                dry_run_value=len(dry_run_list),
                diff_details=f"Length differs: {len(prod_list)} vs {len(dry_run_list)}",
            )

        # 尝试逐元素比较。
        for i, (p, d) in enumerate(zip(prod_list, dry_run_list)):
            if p != d:
                return ComparisonResult(
                    key=key,
                    match=False,
                    production_value=len(prod_list),
                    dry_run_value=len(dry_run_list),
                    diff_details=f"Element {i} differs",
                )

        return ComparisonResult(
            key=key,
            match=True,
            production_value=len(prod_list),
            dry_run_value=len(dry_run_list),
        )

    def _compare_chunks(
        self,
        key: str,
        prod_chunks: list,
        dry_run_chunks: list,
    ) -> ComparisonResult:
        """
        概述：
            执行`ContextComparator._compare_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `prod_chunks`：参数 `prod_chunks`，含义以当前调用链约定为准。
        - `dry_run_chunks`：参数 `dry_run_chunks`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        # 第一层：比较长度。
        if len(prod_chunks) != len(dry_run_chunks):
            return ComparisonResult(
                key=key,
                match=False,
                production_value=len(prod_chunks),
                dry_run_value=len(dry_run_chunks),
                diff_details=f"Chunk count differs: {len(prod_chunks)} vs {len(dry_run_chunks)}",
            )

        # 第二层：比较 ID 集合。
        prod_ids = self._extract_chunk_ids(prod_chunks)
        dry_run_ids = self._extract_chunk_ids(dry_run_chunks)

        if prod_ids != dry_run_ids:
            missing_ids = prod_ids - dry_run_ids
            extra_ids = dry_run_ids - prod_ids
            details = f"Chunk IDs differ, total prod:{len(prod_ids)}, dry run:{len(dry_run_ids)}"
            if missing_ids:
                details += f", missing in dry-run: {len(missing_ids)}"
            if extra_ids:
                details += f", extra in dry-run: {len(extra_ids)}"
            return ComparisonResult(
                key=key,
                match=False,
                production_value=len(prod_ids),
                dry_run_value=len(dry_run_ids),
                diff_details=details,
            )

        # 第三层：比较全部内容（所有分块）。
        content_diffs = self._compare_all_chunks(prod_chunks, dry_run_chunks)
        if content_diffs:
            return ComparisonResult(
                key=key,
                match=False,
                production_value=len(prod_chunks),
                dry_run_value=len(dry_run_chunks),
                diff_details=f"Content differs in samples: {'; '.join(content_diffs[:3])}",
            )

        return ComparisonResult(
            key=key,
            match=True,
            production_value=len(prod_chunks),
            dry_run_value=len(dry_run_chunks),
        )

    def _compare_all_chunks(
        self,
        prod_chunks: list,
        dry_run_chunks: list,
    ) -> List[str]:
        """
        概述：
            执行`ContextComparator._compare_all_chunks`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `prod_chunks`：参数 `prod_chunks`，含义以当前调用链约定为准。
        - `dry_run_chunks`：参数 `dry_run_chunks`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if not prod_chunks or not dry_run_chunks:
            return []

        diffs = []
        n = len(prod_chunks)

        # 检查分块是否带有有效 ID。
        prod_has_id = any(self._get_chunk_id(c) for c in prod_chunks)
        dry_run_has_id = any(self._get_chunk_id(c) for c in dry_run_chunks)
        use_index_matching = not prod_has_id or not dry_run_has_id

        # 按 chunk ID 建索引以便匹配（仅当 ID 可用时）。
        if not use_index_matching:
            dry_run_by_id = {self._get_chunk_id(c): c for c in dry_run_chunks}
        else:
            dry_run_by_id = None

        # 比较全部分块。
        for idx in range(n):
            prod_chunk = prod_chunks[idx]
            chunk_id = self._get_chunk_id(prod_chunk)

            if use_index_matching:
                # 按索引位置进行匹配。
                if idx < len(dry_run_chunks):
                    dry_run_chunk = dry_run_chunks[idx]
                else:
                    dry_run_chunk = None
            else:
                # 按 ID 进行匹配。
                dry_run_chunk = dry_run_by_id.get(chunk_id)

            if dry_run_chunk is None:
                diffs.append(f"Chunk {idx} (id={chunk_id}) not found in dry-run")
                continue

            # 比较内容。
            content_diff = self._compare_chunk_content(prod_chunk, dry_run_chunk)
            if content_diff:
                diffs.append(f"Chunk {idx} (id={chunk_id}): {content_diff}")

        return diffs

    @classmethod
    def _compare_chunk_content(cls, prod_chunk: dict, dry_run_chunk: dict) -> Optional[str]:
        """
        概述：
            执行`ContextComparator._compare_chunk_content`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `prod_chunk`：参数 `prod_chunk`，含义以当前调用链约定为准。
        - `dry_run_chunk`：参数 `dry_run_chunk`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        # 比较关键字段。
        key_fields = ["content_with_weight", "content_ltks", "doc_id", "kb_id"]
        for fld in key_fields:
            if prod_chunk.get(fld) != dry_run_chunk.get(fld):
                return f"Field '{fld}' differs, prod_chunk:{prod_chunk.get(fld)}, dry_run_chunk:{dry_run_chunk}"

        # 比较向量字段。
        prod_vec_keys = {k for k in prod_chunk if k.startswith("q_") and k.endswith("_vec")}
        dry_run_vec_keys = {k for k in dry_run_chunk if k.startswith("q_") and k.endswith("_vec")}

        if prod_vec_keys != dry_run_vec_keys:
            return f"Vector fields differ: {prod_vec_keys} vs {dry_run_vec_keys}"

        for vec_key in prod_vec_keys:
            p_vec = prod_chunk.get(vec_key)
            d_vec = dry_run_chunk.get(vec_key)
            if p_vec != d_vec:
                return f"Vector '{vec_key}' differs"

        return None

    @classmethod
    def _extract_chunk_ids(cls, chunks: list) -> Set[str]:
        """
        概述：
            执行`ContextComparator._extract_chunk_ids`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `chunks`：分块列表。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        ids = set()
        for c in chunks:
            if isinstance(c, dict) and "id" in c:
                ids.add(str(c["id"]))
        return ids

    @classmethod
    def _get_chunk_id(cls, chunk: Any) -> str:
        """
        概述：
            执行`ContextComparator._get_chunk_id`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `chunk`：单个分块对象。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        if isinstance(chunk, dict):
            return str(chunk.get("id", ""))
        return ""

    @classmethod
    def _compare_dicts(cls, key: str, prod_dict: dict, dry_run_dict: dict) -> ComparisonResult:
        """
        概述：
            执行`ContextComparator._compare_dicts`相关逻辑。
        
        参数：
        - `cls`：当前类对象。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `prod_dict`：参数 `prod_dict`，含义以当前调用链约定为准。
        - `dry_run_dict`：参数 `dry_run_dict`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        prod_keys = set(prod_dict.keys())
        dry_run_keys = set(dry_run_dict.keys())

        if prod_keys != dry_run_keys:
            missing = prod_keys - dry_run_keys
            extra = dry_run_keys - prod_keys
            details = "Keys differ"
            if missing:
                details += f", missing in dry-run: {missing}"
            if extra:
                details += f", extra in dry-run: {extra}"
            return ComparisonResult(
                key=key,
                match=False,
                production_value=sorted(prod_keys),
                dry_run_value=sorted(dry_run_keys),
                diff_details=details,
            )

        # 逐键比较取值。
        for k in prod_keys:
            p_val = prod_dict[k]
            d_val = dry_run_dict[k]
            if p_val != d_val:
                return ComparisonResult(
                    key=key,
                    match=False,
                    production_value=prod_dict,
                    dry_run_value=dry_run_dict,
                    diff_details=f"Value for key '{k}' differs",
                )

        return ComparisonResult(
            key=key,
            match=True,
            production_value=prod_dict,
            dry_run_value=dry_run_dict,
        )

    def _compare_numbers(
        self,
        key: str,
        prod_value: float,
        dry_run_value: float,
    ) -> ComparisonResult:
        """
        概述：
            执行`ContextComparator._compare_numbers`相关逻辑。
        
        参数：
        - `self`：当前实例。
        - `key`：参数 `key`，含义以当前调用链约定为准。
        - `prod_value`：参数 `prod_value`，含义以当前调用链约定为准。
        - `dry_run_value`：参数 `dry_run_value`，含义以当前调用链约定为准。
        
        返回：
            返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
        
        异常：
            透传底层实现抛出的异常，供调用方按原有控制流处理。
        """
        diff = abs(prod_value - dry_run_value)
        if diff <= self.float_tolerance:
            return ComparisonResult(
                key=key,
                match=True,
                production_value=prod_value,
                dry_run_value=dry_run_value,
            )

        return ComparisonResult(
            key=key,
            match=False,
            production_value=prod_value,
            dry_run_value=dry_run_value,
            diff_details=f"Difference {diff} exceeds tolerance {self.float_tolerance}",
        )
