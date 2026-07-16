"""
================================================================================
RAGFlow 专用的 Elasticsearch 到 OceanBase S…
================================================================================

【这个文件是干什么的？】
  RAGFlow 专用的 Elasticsearch 到 OceanBase Schema 与数据转换模块。
  该模块定义 RAGFlow 固定列结构，并提供 Mapping 分析与文档字段转换能力，帮助迁移流程把 ES 数据落成 OceanBase 兼容格式。
  文件既服务于 Schema 预览，也服务于实际迁移中的字段映射、数组处理、JSON 序列化和向量字段识别。
  这里聚焦 RAGFlow 约定结构下的转换规则，不尝试做通用数据库 Schema 推断。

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
import re
from typing import Any

logger = logging.getLogger(__name__)


# RAGFlow 固定列定义（来自 `rag/utils/ob_conn.py`）。
# 这些列就是 RAGFlow 运行时实际使用的列。
RAGFLOW_COLUMNS = {
    # 主标识字段
    "id": {"ob_type": "String(256)", "nullable": False, "is_primary": True},
    "kb_id": {"ob_type": "String(256)", "nullable": False, "index": True},
    "doc_id": {"ob_type": "String(256)", "nullable": True, "index": True},
    # 文档元数据字段
    "docnm_kwd": {"ob_type": "String(256)", "nullable": True},  # document name
    "doc_type_kwd": {"ob_type": "String(256)", "nullable": True},  # document type
    # 标题相关字段
    "title_tks": {"ob_type": "String(256)", "nullable": True},  # title tokens
    "title_sm_tks": {"ob_type": "String(256)", "nullable": True},  # fine-grained title tokens
    # 内容相关字段
    "content_with_weight": {"ob_type": "LONGTEXT", "nullable": True},  # original content
    "content_ltks": {"ob_type": "LONGTEXT", "nullable": True},  # long text tokens
    "content_sm_ltks": {"ob_type": "LONGTEXT", "nullable": True},  # fine-grained tokens
    # 特征字段
    "pagerank_fea": {"ob_type": "Integer", "nullable": True},  # page rank priority
    # 数组字段
    "important_kwd": {"ob_type": "ARRAY(String(256))", "nullable": True, "is_array": True},  # keywords
    "important_tks": {"ob_type": "TEXT", "nullable": True},  # keyword tokens
    "question_kwd": {"ob_type": "ARRAY(String(1024))", "nullable": True, "is_array": True},  # questions
    "question_tks": {"ob_type": "TEXT", "nullable": True},  # question tokens
    "tag_kwd": {"ob_type": "ARRAY(String(256))", "nullable": True, "is_array": True},  # tags
    "tag_feas": {"ob_type": "JSON", "nullable": True, "is_json": True},  # tag features
    # 状态字段
    "available_int": {"ob_type": "Integer", "nullable": False, "default": 1},
    # 时间字段
    "create_time": {"ob_type": "String(19)", "nullable": True},
    "create_timestamp_flt": {"ob_type": "Double", "nullable": True},
    # 图片字段
    "img_id": {"ob_type": "String(128)", "nullable": True},
    # 位置字段（数组）
    "position_int": {"ob_type": "ARRAY(ARRAY(Integer))", "nullable": True, "is_array": True},
    "page_num_int": {"ob_type": "ARRAY(Integer)", "nullable": True, "is_array": True},
    "top_int": {"ob_type": "ARRAY(Integer)", "nullable": True, "is_array": True},
    # 知识图谱字段
    "knowledge_graph_kwd": {"ob_type": "String(256)", "nullable": True, "index": True},
    "source_id": {"ob_type": "ARRAY(String(256))", "nullable": True, "is_array": True},
    "entity_kwd": {"ob_type": "String(256)", "nullable": True},
    "entity_type_kwd": {"ob_type": "String(256)", "nullable": True, "index": True},
    "from_entity_kwd": {"ob_type": "String(256)", "nullable": True},
    "to_entity_kwd": {"ob_type": "String(256)", "nullable": True},
    "weight_int": {"ob_type": "Integer", "nullable": True},
    "weight_flt": {"ob_type": "Double", "nullable": True},
    "entities_kwd": {"ob_type": "ARRAY(String(256))", "nullable": True, "is_array": True},
    "rank_flt": {"ob_type": "Double", "nullable": True},
    # 删除状态
    "removed_kwd": {"ob_type": "String(256)", "nullable": True, "index": True, "default": "N"},
    # JSON 字段
    "metadata": {"ob_type": "JSON", "nullable": True, "is_json": True},
    "extra": {"ob_type": "JSON", "nullable": True, "is_json": True},
    # 新增列
    "_order_id": {"ob_type": "Integer", "nullable": True},
    "group_id": {"ob_type": "String(256)", "nullable": True},
    "mom_id": {"ob_type": "String(256)", "nullable": True},
}

# 需要特殊处理的数组列名。
ARRAY_COLUMNS = ["important_kwd", "question_kwd", "tag_kwd", "source_id", "entities_kwd", "position_int", "page_num_int", "top_int"]

# JSON 列名。
JSON_COLUMNS = ["tag_feas", "metadata", "extra"]

# 全文检索列（用于参考）。
FTS_COLUMNS_ORIGIN = ["docnm_kwd", "content_with_weight", "important_tks", "question_tks"]
FTS_COLUMNS_TKS = ["title_tks", "title_sm_tks", "important_tks", "question_tks", "content_ltks", "content_sm_ltks"]

# 向量字段模式：`q_{vector_size}_vec`。
VECTOR_FIELD_PATTERN = re.compile(r"q_(?P<vector_size>\d+)_vec")


class RAGFlowSchemaConverter:
    """
    负责 RAGFlow Schema 分析与字段定义生成。

    由于 RAGFlow 使用固定结构，该转换器能够明确识别标准字段、未知字段与向量字段。
    """

    def __init__(self):
        """初始化 Schema 转换器。"""
        self.vector_fields: list[dict[str, Any]] = []
        self.detected_vector_size: int | None = None

    def analyze_es_mapping(self, es_mapping: dict[str, Any]) -> dict[str, Any]:
        """
        分析 ES Mapping 并提取向量字段维度。

        Args:
            es_mapping: Elasticsearch 索引 Mapping。

        Returns:
            包含已识别字段结果的分析字典。
        """
        result = {
            "known_fields": [],
            "vector_fields": [],
            "unknown_fields": [],
        }

        properties = es_mapping.get("properties", {})

        for field_name, field_def in properties.items():
            # 判断是否为 RAGFlow 已知字段。
            if field_name in RAGFLOW_COLUMNS:
                result["known_fields"].append(field_name)
            # 判断是否为向量字段。
            elif VECTOR_FIELD_PATTERN.match(field_name):
                match = VECTOR_FIELD_PATTERN.match(field_name)
                vec_size = int(match.group("vector_size"))
                result["vector_fields"].append(
                    {
                        "name": field_name,
                        "dimension": vec_size,
                    }
                )
                self.vector_fields.append(
                    {
                        "name": field_name,
                        "dimension": vec_size,
                    }
                )
                if self.detected_vector_size is None:
                    self.detected_vector_size = vec_size
            else:
                # 未知字段可能是自定义字段，后续会落到 `extra` 中。
                result["unknown_fields"].append(field_name)

        logger.info(f"Analyzed ES mapping: {len(result['known_fields'])} known fields, {len(result['vector_fields'])} vector fields, {len(result['unknown_fields'])} unknown fields")

        return result

    def get_column_definitions(self) -> list[dict[str, Any]]:
        """
        获取用于创建 OceanBase 表的 RAGFlow 列定义。

        Returns:
            列定义列表。
        """
        columns = []

        for col_name, col_def in RAGFLOW_COLUMNS.items():
            columns.append(
                {
                    "name": col_name,
                    "ob_type": col_def["ob_type"],
                    "nullable": col_def.get("nullable", True),
                    "is_primary": col_def.get("is_primary", False),
                    "index": col_def.get("index", False),
                    "is_array": col_def.get("is_array", False),
                    "is_json": col_def.get("is_json", False),
                    "default": col_def.get("default"),
                }
            )

        # 把已检测到的向量字段追加到列定义中。
        for vec_field in self.vector_fields:
            columns.append(
                {
                    "name": vec_field["name"],
                    "ob_type": f"VECTOR({vec_field['dimension']})",
                    "nullable": True,
                    "is_vector": True,
                    "dimension": vec_field["dimension"],
                }
            )

        return columns

    def get_vector_fields(self) -> list[dict[str, Any]]:
        """获取用于建索引的向量字段列表。"""
        return self.vector_fields


class RAGFlowDataConverter:
    """
    负责把 RAGFlow ES 文档转换为 OceanBase 行格式。

    该转换器处理默认值、数组字段、JSON 字段、文本字段和向量字段等迁移时所需的数据整理工作。
    """

    def __init__(self):
        """初始化数据转换器。"""
        self.vector_fields: set[str] = set()

    def detect_vector_fields(self, doc: dict[str, Any]) -> None:
        """从示例文档中识别向量字段。"""
        for key in doc.keys():
            if VECTOR_FIELD_PATTERN.match(key):
                self.vector_fields.add(key)

    def convert_document(self, es_doc: dict[str, Any]) -> dict[str, Any]:
        """
        把单条 ES 文档转换为 OceanBase 行数据。

        Args:
            es_doc: Elasticsearch 文档，可能包含 `_id` 与 `_source`。

        Returns:
            可直接写入 OceanBase 的字典对象。
        """
        # 提取 `_id` 与 `_source`。
        doc_id = es_doc.get("_id")
        source = es_doc.get("_source", es_doc)

        row = {}

        # 设置文档主键 ID。
        if doc_id:
            row["id"] = str(doc_id)
        elif "id" in source:
            row["id"] = str(source["id"])

        # 逐个处理 RAGFlow 预定义字段。
        for field_name, field_def in RAGFLOW_COLUMNS.items():
            if field_name == "id":
                continue  # `id` 已经单独处理过。

            value = source.get(field_name)

            if value is None:
                # 若字段为空，则尝试补默认值。
                default = field_def.get("default")
                if default is not None:
                    row[field_name] = default
                continue

            # 按字段类型执行转换。
            row[field_name] = self._convert_field_value(field_name, value, field_def)

        # 处理向量字段。
        for key, value in source.items():
            if VECTOR_FIELD_PATTERN.match(key):
                if isinstance(value, list):
                    row[key] = value
                self.vector_fields.add(key)

        # 未知字段统一存入 `extra`。
        extra_fields = {}
        for key, value in source.items():
            if key not in RAGFLOW_COLUMNS and not VECTOR_FIELD_PATTERN.match(key):
                extra_fields[key] = value

        if extra_fields:
            existing_extra = row.get("extra")
            if existing_extra and isinstance(existing_extra, dict):
                existing_extra.update(extra_fields)
            else:
                row["extra"] = json.dumps(extra_fields, ensure_ascii=False)

        return row

    def _convert_field_value(self, field_name: str, value: Any, field_def: dict[str, Any]) -> Any:
        """
        把字段值转换为 OceanBase 适合的格式。

        Args:
            field_name: 字段名。
            value: ES 中的原始值。
            field_def: `RAGFLOW_COLUMNS` 中的字段定义。

        Returns:
            转换后的值。
        """
        if value is None:
            return None

        ob_type = field_def.get("ob_type", "")
        is_array = field_def.get("is_array", False)
        is_json = field_def.get("is_json", False)

        # 处理数组字段。
        if is_array:
            return self._convert_array_value(value)

        # 处理 JSON 字段。
        if is_json:
            return self._convert_json_value(value)

        # 处理特定基础类型。
        if "Integer" in ob_type:
            return self._convert_integer(value)

        if "Double" in ob_type or "Float" in ob_type:
            return self._convert_float(value)

        if "LONGTEXT" in ob_type or "TEXT" in ob_type:
            return self._convert_text(value)

        if "String" in ob_type:
            return self._convert_string(value, field_name)

        # 兜底转成字符串。
        return str(value) if value is not None else None

    def _convert_array_value(self, value: Any) -> str | None:
        """把数组值转换为适合 OceanBase 存储的 JSON 字符串。"""
        if value is None:
            return None

        if isinstance(value, str):
            # 字符串可能已经是 JSON。
            try:
                # 先验证字符串是否为合法 JSON。
                json.loads(value)
                return value
            except json.JSONDecodeError:
                # 不是合法 JSON 时包装成单元素数组。
                return json.dumps([value], ensure_ascii=False)

        if isinstance(value, list):
            # 清理数组中的元素内容。
            cleaned = []
            for item in value:
                if isinstance(item, str):
                    # 清理特殊字符，避免落库后格式异常。
                    cleaned_str = item.strip()
                    cleaned_str = cleaned_str.replace("\\", "\\\\")
                    cleaned_str = cleaned_str.replace("\n", "\\n")
                    cleaned_str = cleaned_str.replace("\r", "\\r")
                    cleaned_str = cleaned_str.replace("\t", "\\t")
                    cleaned.append(cleaned_str)
                else:
                    cleaned.append(item)
            return json.dumps(cleaned, ensure_ascii=False)

        # 单值场景统一包装成数组。
        return json.dumps([value], ensure_ascii=False)

    def _convert_json_value(self, value: Any) -> str | None:
        """把 JSON 值转换为适合 OceanBase 存储的字符串。"""
        if value is None:
            return None

        if isinstance(value, str):
            # 字符串场景先尝试校验 JSON。
            try:
                json.loads(value)
                return value
            except json.JSONDecodeError:
                # 非 JSON 字符串保持原样返回。
                return value

        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)

        return str(value)

    def _convert_integer(self, value: Any) -> int | None:
        """把值转换为整数。"""
        if value is None:
            return None

        if isinstance(value, bool):
            return 1 if value else 0

        try:
            return int(value)
        except (ValueError, TypeError):
            return None

    def _convert_float(self, value: Any) -> float | None:
        """把值转换为浮点数。"""
        if value is None:
            return None

        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def _convert_text(self, value: Any) -> str | None:
        """把值转换为文本或长文本。"""
        if value is None:
            return None

        if isinstance(value, dict):
            # `content_with_weight` 可能在 ES 中以字典形式存储。
            return json.dumps(value, ensure_ascii=False)

        if isinstance(value, list):
            return json.dumps(value, ensure_ascii=False)

        return str(value)

    def _convert_string(self, value: Any, field_name: str) -> str | None:
        """结合字段语义把值转换为字符串。"""
        if value is None:
            return None

        # `kb_id` 在 ES 中有时会以列表形式出现。
        if field_name == "kb_id" and isinstance(value, list):
            return str(value[0]) if value else None

        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)

        return str(value)

    def convert_batch(self, es_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        批量转换 ES 文档。

        Args:
            es_docs: Elasticsearch 文档列表。

        Returns:
            可直接写入 OceanBase 的字典列表。
        """
        return [self.convert_document(doc) for doc in es_docs]


# 向后兼容别名
SchemaConverter = RAGFlowSchemaConverter
DataConverter = RAGFlowDataConverter
