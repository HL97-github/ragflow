"""
================================================================================
RAGFlow Schema 与数据转换测试模块。
================================================================================

【这个文件是干什么的？】
  RAGFlow Schema 与数据转换测试模块。
  该模块覆盖 Mapping 分析、字段定义生成、ES 文档到 OceanBase 行数据的转换、向量字段识别以及常量约束。
  测试目标是一个把 Elasticsearch 数据与 Schema 迁移到 OceanBase 的命令行工具中的转换层实现。
  文件中的断言主要验证固定 Schema 规则与边界输入在迁移过程中的行为是否稳定。

【在项目中的角色】
  属于 tools 目录下的辅助脚本/工具模块。

【几个初学者需要知道的概念】
  阅读本文件中的类与函数说明即可。

【谁调用它？】
  开发者本地运行、运维脚本或相关集成流程。
================================================================================
"""

import json
from es_ob_migration.schema import (
    RAGFlowSchemaConverter,
    RAGFlowDataConverter,
    RAGFLOW_COLUMNS,
    ARRAY_COLUMNS,
    JSON_COLUMNS,
    VECTOR_FIELD_PATTERN,
    FTS_COLUMNS_ORIGIN,
    FTS_COLUMNS_TKS,
)


class TestRAGFlowSchemaConverter:
    """验证 `RAGFlowSchemaConverter` 的行为。"""

    def test_analyze_ragflow_mapping(self):
        """验证可以分析 RAGFlow 风格的 ES Mapping。"""
        converter = RAGFlowSchemaConverter()

        # 模拟一个 RAGFlow 风格的 ES Mapping。
        es_mapping = {
            "properties": {
                "id": {"type": "keyword"},
                "kb_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "docnm_kwd": {"type": "keyword"},
                "content_with_weight": {"type": "text"},
                "content_ltks": {"type": "text"},
                "available_int": {"type": "integer"},
                "important_kwd": {"type": "keyword"},
                "q_768_vec": {"type": "dense_vector", "dims": 768},
            }
        }

        analysis = converter.analyze_es_mapping(es_mapping)

        # 检查已识别的标准字段。
        assert "id" in analysis["known_fields"]
        assert "kb_id" in analysis["known_fields"]
        assert "content_with_weight" in analysis["known_fields"]

        # 检查向量字段识别结果。
        assert len(analysis["vector_fields"]) == 1
        assert analysis["vector_fields"][0]["name"] == "q_768_vec"
        assert analysis["vector_fields"][0]["dimension"] == 768

    def test_detect_vector_size(self):
        """验证可以自动识别向量维度。"""
        converter = RAGFlowSchemaConverter()

        es_mapping = {
            "properties": {
                "q_1536_vec": {"type": "dense_vector", "dims": 1536},
            }
        }

        converter.analyze_es_mapping(es_mapping)

        assert converter.detected_vector_size == 1536

    def test_unknown_fields(self):
        """验证未知字段会被正确识别。"""
        converter = RAGFlowSchemaConverter()

        es_mapping = {
            "properties": {
                "id": {"type": "keyword"},
                "custom_field": {"type": "text"},
                "another_field": {"type": "integer"},
            }
        }

        analysis = converter.analyze_es_mapping(es_mapping)

        assert "custom_field" in analysis["unknown_fields"]
        assert "another_field" in analysis["unknown_fields"]

    def test_get_column_definitions(self):
        """验证可以获取 RAGFlow 列定义。"""
        converter = RAGFlowSchemaConverter()

        # 先分析 Mapping 以识别向量字段。
        es_mapping = {
            "properties": {
                "q_768_vec": {"type": "dense_vector", "dims": 768},
            }
        }
        converter.analyze_es_mapping(es_mapping)

        columns = converter.get_column_definitions()

        # 检查所有 RAGFlow 标准列都存在。
        column_names = [c["name"] for c in columns]

        for col_name in RAGFLOW_COLUMNS:
            assert col_name in column_names, f"Missing column: {col_name}"

        # 检查向量列已被追加。
        assert "q_768_vec" in column_names


class TestRAGFlowDataConverter:
    """验证 `RAGFlowDataConverter` 的行为。"""

    def test_convert_basic_document(self):
        """验证基础 RAGFlow 文档可被正确转换。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "test-id-123",
            "_source": {
                "id": "test-id-123",
                "kb_id": "kb-001",
                "doc_id": "doc-001",
                "docnm_kwd": "test_document.pdf",
                "content_with_weight": "This is test content",
                "available_int": 1,
            },
        }

        row = converter.convert_document(es_doc)

        assert row["id"] == "test-id-123"
        assert row["kb_id"] == "kb-001"
        assert row["doc_id"] == "doc-001"
        assert row["docnm_kwd"] == "test_document.pdf"
        assert row["content_with_weight"] == "This is test content"
        assert row["available_int"] == 1

    def test_convert_with_vector(self):
        """验证带向量嵌入的文档可被正确转换。"""
        converter = RAGFlowDataConverter()

        embedding = [0.1] * 768
        es_doc = {
            "_id": "vec-doc-001",
            "_source": {
                "id": "vec-doc-001",
                "kb_id": "kb-001",
                "q_768_vec": embedding,
            },
        }

        row = converter.convert_document(es_doc)

        assert row["id"] == "vec-doc-001"
        assert row["q_768_vec"] == embedding
        assert "q_768_vec" in converter.vector_fields

    def test_convert_array_fields(self):
        """验证数组字段的转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "array-doc",
            "_source": {
                "id": "array-doc",
                "kb_id": "kb-001",
                "important_kwd": ["keyword1", "keyword2", "keyword3"],
                "question_kwd": ["What is this?", "How does it work?"],
                "tag_kwd": ["tag1", "tag2"],
            },
        }

        row = converter.convert_document(es_doc)

        # 数组字段应被转换成 JSON 字符串。
        assert isinstance(row["important_kwd"], str)
        parsed = json.loads(row["important_kwd"])
        assert parsed == ["keyword1", "keyword2", "keyword3"]

    def test_convert_json_fields(self):
        """验证 JSON 字段的转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "json-doc",
            "_source": {
                "id": "json-doc",
                "kb_id": "kb-001",
                "tag_feas": {"tag1": 0.8, "tag2": 0.5},
                "metadata": {"author": "John", "date": "2024-01-01"},
            },
        }

        row = converter.convert_document(es_doc)

        # JSON 字段应被转换成 JSON 字符串。
        assert isinstance(row["tag_feas"], str)
        assert isinstance(row["metadata"], str)

        tag_feas = json.loads(row["tag_feas"])
        assert tag_feas == {"tag1": 0.8, "tag2": 0.5}

    def test_convert_unknown_fields_to_extra(self):
        """验证未知字段会被写入 `extra`。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "extra-doc",
            "_source": {
                "id": "extra-doc",
                "kb_id": "kb-001",
                "custom_field": "custom_value",
                "another_custom": 123,
            },
        }

        row = converter.convert_document(es_doc)

        assert "extra" in row
        extra = json.loads(row["extra"])
        assert extra["custom_field"] == "custom_value"
        assert extra["another_custom"] == 123

    def test_convert_kb_id_list(self):
        """验证 `kb_id` 为列表时的转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "kb-list-doc",
            "_source": {
                "id": "kb-list-doc",
                "kb_id": ["kb-001", "kb-002"],  # 某些 ES 文档中的 `kb_id` 会是列表。
            },
        }

        row = converter.convert_document(es_doc)

        # 应当取列表中的第一个元素。
        assert row["kb_id"] == "kb-001"

    def test_convert_content_with_weight_dict(self):
        """验证 `content_with_weight` 为字典时的转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "content-dict-doc",
            "_source": {
                "id": "content-dict-doc",
                "kb_id": "kb-001",
                "content_with_weight": {
                    "text": "Some content",
                    "weight": 1.0,
                },
            },
        }

        row = converter.convert_document(es_doc)

        # 字典应被序列化为 JSON 字符串。
        assert isinstance(row["content_with_weight"], str)
        parsed = json.loads(row["content_with_weight"])
        assert parsed["text"] == "Some content"

    def test_convert_batch(self):
        """验证批量转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_docs = [{"_id": f"doc-{i}", "_source": {"id": f"doc-{i}", "kb_id": "kb-001"}} for i in range(5)]

        rows = converter.convert_batch(es_docs)

        assert len(rows) == 5
        for i, row in enumerate(rows):
            assert row["id"] == f"doc-{i}"


class TestVectorFieldPattern:
    """验证向量字段命名模式匹配。"""

    def test_valid_patterns(self):
        """验证合法的向量字段名可以匹配。"""
        valid_names = [
            "q_768_vec",
            "q_1024_vec",
            "q_1536_vec",
            "q_3072_vec",
        ]

        for name in valid_names:
            match = VECTOR_FIELD_PATTERN.match(name)
            assert match is not None, f"Should match: {name}"

    def test_invalid_patterns(self):
        """验证非法的向量字段名不会匹配。"""
        invalid_names = [
            "q_vec",
            "768_vec",
            "q_768",
            "vector_768",
            "content_with_weight",
        ]

        for name in invalid_names:
            match = VECTOR_FIELD_PATTERN.match(name)
            assert match is None, f"Should not match: {name}"

    def test_extract_dimension(self):
        """验证可以从字段名中提取向量维度。"""
        match = VECTOR_FIELD_PATTERN.match("q_1536_vec")
        assert match is not None
        assert int(match.group("vector_size")) == 1536


class TestConstants:
    """验证 Schema 常量定义。"""

    def test_array_columns(self):
        """验证 `ARRAY_COLUMNS` 列表内容。"""
        expected = ["important_kwd", "question_kwd", "tag_kwd", "source_id", "entities_kwd", "position_int", "page_num_int", "top_int"]

        for col in expected:
            assert col in ARRAY_COLUMNS, f"Missing array column: {col}"

    def test_json_columns(self):
        """验证 `JSON_COLUMNS` 列表内容。"""
        expected = ["tag_feas", "metadata", "extra"]

        for col in expected:
            assert col in JSON_COLUMNS, f"Missing JSON column: {col}"

    def test_ragflow_columns_completeness(self):
        """验证 `RAGFLOW_COLUMNS` 包含必需字段。"""
        required_fields = [
            "id",
            "kb_id",
            "doc_id",
            "content_with_weight",
            "available_int",
            "metadata",
            "extra",
        ]

        for field in required_fields:
            assert field in RAGFLOW_COLUMNS, f"Missing required field: {field}"

    def test_fts_columns(self):
        """验证全文检索列定义。"""
        assert "content_with_weight" in FTS_COLUMNS_ORIGIN
        assert "content_ltks" in FTS_COLUMNS_TKS

    def test_ragflow_columns_types(self):
        """验证列类型与属性定义。"""
        # 主键列。
        assert RAGFLOW_COLUMNS["id"]["is_primary"] is True
        assert RAGFLOW_COLUMNS["id"]["nullable"] is False

        # 建索引的列。
        assert RAGFLOW_COLUMNS["kb_id"]["index"] is True
        assert RAGFLOW_COLUMNS["doc_id"]["index"] is True

        # 数组列。
        assert RAGFLOW_COLUMNS["important_kwd"]["is_array"] is True
        assert RAGFLOW_COLUMNS["question_kwd"]["is_array"] is True

        # JSON 列。
        assert RAGFLOW_COLUMNS["metadata"]["is_json"] is True
        assert RAGFLOW_COLUMNS["extra"]["is_json"] is True


class TestRAGFlowSchemaConverterEdgeCases:
    """验证 `RAGFlowSchemaConverter` 的边界场景。"""

    def test_empty_mapping(self):
        """验证空 Mapping 的分析结果。"""
        converter = RAGFlowSchemaConverter()

        analysis = converter.analyze_es_mapping({})

        assert analysis["known_fields"] == []
        assert analysis["vector_fields"] == []
        assert analysis["unknown_fields"] == []

    def test_mapping_without_properties(self):
        """验证缺少 `properties` 键时的行为。"""
        converter = RAGFlowSchemaConverter()

        analysis = converter.analyze_es_mapping({"some_other_key": {}})

        assert analysis["known_fields"] == []

    def test_multiple_vector_fields(self):
        """验证可以识别多个向量字段。"""
        converter = RAGFlowSchemaConverter()

        es_mapping = {
            "properties": {
                "q_768_vec": {"type": "dense_vector", "dims": 768},
                "q_1024_vec": {"type": "dense_vector", "dims": 1024},
            }
        }

        analysis = converter.analyze_es_mapping(es_mapping)

        assert len(analysis["vector_fields"]) == 2
        # 检测到的第一个维度会被记录下来。
        assert converter.detected_vector_size in [768, 1024]

    def test_get_column_definitions_without_analysis(self):
        """验证未先分析 Mapping 时也能获取列定义。"""
        converter = RAGFlowSchemaConverter()

        columns = converter.get_column_definitions()

        # 此时应只有 RAGFlow 标准列，不包含向量列。
        column_names = [c["name"] for c in columns]
        assert "id" in column_names
        assert "kb_id" in column_names

    def test_get_vector_fields(self):
        """验证可以读取已识别的向量字段列表。"""
        converter = RAGFlowSchemaConverter()

        es_mapping = {
            "properties": {
                "q_1536_vec": {"type": "dense_vector", "dims": 1536},
            }
        }
        converter.analyze_es_mapping(es_mapping)

        vec_fields = converter.get_vector_fields()

        assert len(vec_fields) == 1
        assert vec_fields[0]["name"] == "q_1536_vec"
        assert vec_fields[0]["dimension"] == 1536


class TestRAGFlowDataConverterEdgeCases:
    """验证 `RAGFlowDataConverter` 的边界场景。"""

    def test_convert_empty_document(self):
        """验证空文档也能被转换。"""
        converter = RAGFlowDataConverter()

        es_doc = {"_id": "empty_doc", "_source": {}}
        row = converter.convert_document(es_doc)

        assert row["id"] == "empty_doc"

    def test_convert_document_without_source(self):
        """验证缺少 `_source` 时的转换行为。"""
        converter = RAGFlowDataConverter()

        es_doc = {"_id": "no_source", "id": "no_source", "kb_id": "kb_001"}
        row = converter.convert_document(es_doc)

        assert row["id"] == "no_source"
        assert row["kb_id"] == "kb_001"

    def test_convert_boolean_to_integer(self):
        """验证布尔值会被转换为整数。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "bool_doc",
            "_source": {
                "id": "bool_doc",
                "kb_id": "kb_001",
                "available_int": True,
            },
        }

        row = converter.convert_document(es_doc)

        assert row["available_int"] == 1

    def test_convert_invalid_integer(self):
        """验证非法整数输入会返回空值。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "invalid_int",
            "_source": {
                "id": "invalid_int",
                "kb_id": "kb_001",
                "available_int": "not_a_number",
            },
        }

        row = converter.convert_document(es_doc)

        assert row["available_int"] is None

    def test_convert_float_field(self):
        """验证浮点字段的转换逻辑。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "float_doc",
            "_source": {
                "id": "float_doc",
                "kb_id": "kb_001",
                "weight_flt": 0.85,
                "rank_flt": "0.95",  # 字符串形式的数值应被转成浮点数。
            },
        }

        row = converter.convert_document(es_doc)

        assert row["weight_flt"] == 0.85
        assert row["rank_flt"] == 0.95

    def test_convert_array_with_special_characters(self):
        """验证带特殊字符的数组字段转换。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "special_array",
            "_source": {
                "id": "special_array",
                "kb_id": "kb_001",
                "important_kwd": ["key\nwith\nnewlines", "key\twith\ttabs"],
            },
        }

        row = converter.convert_document(es_doc)

        # 结果应是包含转义字符的 JSON 字符串。
        assert isinstance(row["important_kwd"], str)
        parsed = json.loads(row["important_kwd"])
        assert len(parsed) == 2

    def test_convert_already_json_array(self):
        """验证已是 JSON 字符串的数组不会被重复处理。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "json_array",
            "_source": {
                "id": "json_array",
                "kb_id": "kb_001",
                "important_kwd": '["already", "json"]',
            },
        }

        row = converter.convert_document(es_doc)

        assert row["important_kwd"] == '["already", "json"]'

    def test_convert_single_value_to_array(self):
        """验证单值会被包装成数组。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "single_to_array",
            "_source": {
                "id": "single_to_array",
                "kb_id": "kb_001",
                "important_kwd": "single_keyword",
            },
        }

        row = converter.convert_document(es_doc)

        parsed = json.loads(row["important_kwd"])
        assert parsed == ["single_keyword"]

    def test_detect_vector_fields_from_document(self):
        """验证可从文档中识别向量字段。"""
        converter = RAGFlowDataConverter()

        doc = {
            "q_768_vec": [0.1] * 768,
            "q_1024_vec": [0.2] * 1024,
        }

        converter.detect_vector_fields(doc)

        assert "q_768_vec" in converter.vector_fields
        assert "q_1024_vec" in converter.vector_fields

    def test_convert_with_default_values(self):
        """验证转换时会补充默认值。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "default_test",
            "_source": {
                "id": "default_test",
                "kb_id": "kb_001",
                # 未提供 `available_int`，应回落到默认值。
            },
        }

        row = converter.convert_document(es_doc)

        # `available_int` 的默认值应为 1。
        assert row.get("available_int") == 1

    def test_convert_list_content(self):
        """验证列表内容会被转换为 JSON 字符串。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "list_content",
            "_source": {
                "id": "list_content",
                "kb_id": "kb_001",
                "content_with_weight": ["part1", "part2", "part3"],
            },
        }

        row = converter.convert_document(es_doc)

        assert isinstance(row["content_with_weight"], str)
        parsed = json.loads(row["content_with_weight"])
        assert parsed == ["part1", "part2", "part3"]

    def test_convert_batch_empty(self):
        """验证空列表批量转换结果为空。"""
        converter = RAGFlowDataConverter()

        rows = converter.convert_batch([])

        assert rows == []

    def test_existing_extra_field_merged(self):
        """验证已有 `extra` 字段会与未知字段合并。"""
        converter = RAGFlowDataConverter()

        es_doc = {
            "_id": "merge_extra",
            "_source": {
                "id": "merge_extra",
                "kb_id": "kb_001",
                "extra": {"existing_key": "existing_value"},
                "custom_field": "custom_value",
            },
        }

        row = converter.convert_document(es_doc)

        # `extra` 中应同时包含原有字段和新增未知字段。
        extra = json.loads(row["extra"])
        assert "custom_field" in extra
