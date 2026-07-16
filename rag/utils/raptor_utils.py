#
# 版权所有 2025 The InfiniFlow Authors。保留所有权利。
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
#

"""
================================================================================
概述：
================================================================================

【这个文件是干什么的？】
  概述：
  说明 `raptor_utils` 在 RAGFlow 检索与存储工具层中的作用。
  - 提供工具函数、缓存能力或底层适配实现。
  - 尽量把具体连接细节收束在该模块内部。

【在项目中的角色】
  属于 rag 包中的相关模块，为检索增强流程提供能力。

【几个初学者需要知道的概念】
  - 主要导出对象：`get_raptor_tree_builder`、`get_raptor_clustering_method`、`_as_extra_dict`、`_has_raptor_marker`、`_raptor_methods_from_fields`、`collect_raptor_methods`
  - 适合作为阅读该子系统时的入口注释文件。

【谁调用它？】
  本模块仅补充中文学习注释，不改变既有逻辑、接口与执行顺序。
================================================================================
"""

import json
import logging
from typing import Optional

import xxhash

RAPTOR_TREE_BUILDER = "raptor"
PSI_TREE_BUILDER = "psi"
SUPPORTED_TREE_BUILDERS = {RAPTOR_TREE_BUILDER, PSI_TREE_BUILDER}
GMM_CLUSTERING_METHOD = "gmm"
AHC_CLUSTERING_METHOD = "ahc"
SUPPORTED_CLUSTERING_METHODS = {GMM_CLUSTERING_METHOD, AHC_CLUSTERING_METHOD}

# 说明：File extensions for structured 数据 类型。
EXCEL_EXTENSIONS = {".xls", ".xlsx", ".xlsm", ".xlsb"}
CSV_EXTENSIONS = {".csv", ".tsv"}
STRUCTURED_EXTENSIONS = EXCEL_EXTENSIONS | CSV_EXTENSIONS


def get_raptor_tree_builder(raptor_config: dict | None) -> str:
    """
    概述：
        获取`get_raptor_tree_builder`相关逻辑。
    
    参数：
    - `raptor_config`：`raptor_config` 对应的配置对象。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    raptor_config = raptor_config or {}
    ext = raptor_config.get("ext") or {}
    tree_builder = ext.get("tree_builder") or raptor_config.get("tree_builder") or RAPTOR_TREE_BUILDER
    if tree_builder not in SUPPORTED_TREE_BUILDERS:
        raise ValueError(f"Unsupported RAPTOR tree builder: {tree_builder}")
    return tree_builder


def get_raptor_clustering_method(raptor_config: dict | None) -> str:
    """
    概述：
        获取`get_raptor_clustering_method`相关逻辑。
    
    参数：
    - `raptor_config`：`raptor_config` 对应的配置对象。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    raptor_config = raptor_config or {}
    ext = raptor_config.get("ext") or {}
    clustering_method = ext.get("clustering_method") or raptor_config.get("clustering_method") or GMM_CLUSTERING_METHOD
    if clustering_method not in SUPPORTED_CLUSTERING_METHODS:
        raise ValueError(f"Unsupported RAPTOR clustering method: {clustering_method}")
    return clustering_method


def _as_extra_dict(extra) -> dict:
    """
    概述：
        执行`_as_extra_dict`相关逻辑。
    
    参数：
    - `extra`：参数 `extra`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if isinstance(extra, dict):
        return extra
    if isinstance(extra, str) and extra:
        # 尝试standard JSON 首个 (double quotes)
        try:
            parsed = json.loads(extra)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            last_exc = True

        # 回退: try parsing Python 字典 literal (单个 quotes)
        try:
            import ast

            parsed = ast.literal_eval(extra)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            last_exc = True

        logging.warning(
            "Ignoring malformed RAPTOR extra payload while collecting chunk metadata: %s",
            extra[:200],
            exc_info=last_exc,
        )
        return {}
    return {}


def _has_raptor_marker(marker) -> bool:
    """
    概述：
        执行`_has_raptor_marker`相关逻辑。
    
    参数：
    - `marker`：参数 `marker`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if isinstance(marker, list):
        return any(str(item) == RAPTOR_TREE_BUILDER for item in marker)
    return str(marker) == RAPTOR_TREE_BUILDER


def _raptor_methods_from_fields(fields: dict, extra: dict | None = None) -> set[str]:
    """
    概述：
        执行`_raptor_methods_from_fields`相关逻辑。
    
    参数：
    - `fields`：参数 `fields`，含义以当前调用链约定为准。
    - `extra`：参数 `extra`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    extra = extra if extra is not None else _as_extra_dict(fields.get("extra"))
    method = extra.get("raptor_method") or RAPTOR_TREE_BUILDER
    if isinstance(method, list):
        return {str(item) for item in method if item}
    return {str(method)} if method else set()


def collect_raptor_methods(field_map: dict) -> set[str]:
    """
    概述：
        收集`collect_raptor_methods`相关逻辑。
    
    参数：
    - `field_map`：参数 `field_map`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    methods = set()
    for fields in field_map.values():
        extra = _as_extra_dict(fields.get("extra"))
        marker = fields.get("raptor_kwd") or extra.get("raptor_kwd")
        if not _has_raptor_marker(marker):
            continue

        methods.update(_raptor_methods_from_fields(fields, extra))
    return methods


def collect_raptor_chunk_ids(field_map: dict, exclude_methods: set[str] | None = None) -> set[str]:
    """
    概述：
        收集`collect_raptor_chunk_ids`相关逻辑。
    
    参数：
    - `field_map`：参数 `field_map`，含义以当前调用链约定为准。
    - `exclude_methods`：参数 `exclude_methods`，含义以当前调用链约定为准。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    chunk_ids = set()
    exclude_methods = exclude_methods or set()
    for chunk_id, fields in field_map.items():
        extra = _as_extra_dict(fields.get("extra"))
        marker = fields.get("raptor_kwd") or extra.get("raptor_kwd")
        if _has_raptor_marker(marker):
            if _raptor_methods_from_fields(fields, extra).issubset(exclude_methods):
                continue
            chunk_ids.add(chunk_id)
    return chunk_ids


def make_raptor_summary_chunk_id(content: str, doc_id: str) -> str:
    """
    概述：
        执行`make_raptor_summary_chunk_id`相关逻辑。
    
    参数：
    - `content`：参数 `content`，含义以当前调用链约定为准。
    - `doc_id`：文档 ID。
    
    返回：
        返回与原实现保持一致的结果；若无显式返回，则等价于返回 `None`。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    return xxhash.xxh64((content + str(doc_id)).encode("utf-8")).hexdigest()


def is_structured_file_type(file_type: Optional[str]) -> bool:
    """
    概述：
        判断`is_structured_file_type`对应的条件是否成立。
    
    参数：
    - `file_type`：参数 `file_type`，含义以当前调用链约定为准。
    
    返回：
        返回布尔值，用于表示条件是否成立。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    if not file_type:
        return False

    # 说明：Normalize to lowercase and ensure leading dot。
    file_type = file_type.lower()
    if not file_type.startswith("."):
        file_type = f".{file_type}"

    return file_type in STRUCTURED_EXTENSIONS


def is_tabular_pdf(parser_id: str = "", parser_config: Optional[dict] = None) -> bool:
    """
    概述：
        判断`is_tabular_pdf`对应的条件是否成立。
    
    参数：
    - `parser_id`：`parser_id` 对应的标识符。
    - `parser_config`：解析器配置。
    
    返回：
        返回布尔值，用于表示条件是否成立。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    parser_config = parser_config or {}

    # 说明：If using 表 parser, it's tabular。
    if parser_id and parser_id.lower() == "table":
        return True

    # 检查是否html4excel is enabled (Excel-like 表 parsing)
    if parser_config.get("html4excel", False):
        return True

    return False


def should_skip_raptor(file_type: Optional[str] = None, parser_id: str = "", parser_config: Optional[dict] = None, raptor_config: Optional[dict] = None) -> bool:
    """
    概述：
        判断`should_skip_raptor`对应的条件是否成立。
    
    参数：
    - `file_type`：参数 `file_type`，含义以当前调用链约定为准。
    - `parser_id`：`parser_id` 对应的标识符。
    - `parser_config`：解析器配置。
    - `raptor_config`：`raptor_config` 对应的配置对象。
    
    返回：
        返回布尔值，用于表示条件是否成立。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    parser_config = parser_config or {}
    raptor_config = raptor_config or {}

    # 说明：检查是否auto-disable is explicitly disabled in 配置。
    if raptor_config.get("auto_disable_for_structured_data", True) is False:
        logging.info("Raptor auto-disable is turned off via configuration")
        return False

    # 说明：检查 for Excel/CSV files。
    if is_structured_file_type(file_type):
        logging.info(f"Skipping Raptor for structured file type: {file_type}")
        return True

    # 说明：检查 for tabular PDFs。
    if file_type and file_type.lower() in [".pdf", "pdf"]:
        if is_tabular_pdf(parser_id, parser_config):
            logging.info(f"Skipping Raptor for tabular PDF (parser_id={parser_id})")
            return True

    return False


def get_skip_reason(file_type: Optional[str] = None, parser_id: str = "", parser_config: Optional[dict] = None) -> str:
    """
    概述：
        获取`get_skip_reason`相关逻辑。
    
    参数：
    - `file_type`：参数 `file_type`，含义以当前调用链约定为准。
    - `parser_id`：`parser_id` 对应的标识符。
    - `parser_config`：解析器配置。
    
    返回：
        返回与原实现一致的处理结果。
    
    异常：
        透传底层实现抛出的异常，供调用方按原有控制流处理。
    """
    parser_config = parser_config or {}

    if is_structured_file_type(file_type):
        return f"Structured data file ({file_type}) - Raptor auto-disabled"

    if file_type and file_type.lower() in [".pdf", "pdf"]:
        if is_tabular_pdf(parser_id, parser_config):
            return f"Tabular PDF (parser={parser_id}) - Raptor auto-disabled"

    return ""
