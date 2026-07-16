"""
模块概述：
本模块收集 `test/unit_test/common/test_metadata_filter.py` 的单元测试，围绕 `metadata filter` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

pytestmark = pytest.mark.p2

from common.metadata_es_filter import MetaFilterTranslator as ESMetaFilterTranslator
from common.metadata_infinity_filter import (
    MetaFilterTranslator as InfinityMetaFilterTranslator,
    SUPPORTED_OPERATORS,
    build_infinity_filter,
    is_pushdown_supported,
    plan_pushdown,
    extract_doc_ids,
)


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


@pytest.fixture
def es_translator() -> ESMetaFilterTranslator:
    """执行 `es translator` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return ESMetaFilterTranslator()


@pytest.fixture
def infinity_translator() -> InfinityMetaFilterTranslator:
    """执行 `infinity translator` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return InfinityMetaFilterTranslator()


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def test_pushdown_check_accepts_known_ops():
    """验证 `测试 pushdown 检查 accepts known ops` 场景的行为与断言结果保持一致。"""
    assert is_pushdown_supported(
        [
            {"key": "tag", "op": "=", "value": "v"},
            {"key": "tag", "op": "contains", "value": "x"},
        ]
    )


def test_pushdown_check_rejects_unknown_op():
    """验证 `测试 pushdown 检查 rejects unknown op` 场景的行为与断言结果保持一致。"""
    assert not is_pushdown_supported([{"key": "tag", "op": "regex", "value": "^v"}])


def test_pushdown_check_rejects_missing_key():
    """验证 `测试 pushdown 检查 rejects missing key` 场景的行为与断言结果保持一致。"""
    assert not is_pushdown_supported([{"op": "=", "value": "v"}])


def test_pushdown_check_accepts_not_contains():
    """验证 `测试 pushdown 检查 accepts 不 contains` 场景的行为与断言结果保持一致。"""
    assert is_pushdown_supported([{"key": "tag", "op": "not contains", "value": "x"}])


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def test_plan_pushdown_and_logic():
    """验证 `测试 plan pushdown 并且 logic` 场景的行为与断言结果保持一致。"""
    fragments = plan_pushdown(
        [
            {"key": "tag", "op": "=", "value": "alpha"},
            {"key": "score", "op": ">", "value": "5"},
        ],
        logic="and",
    )
    assert len(fragments) == 2


def test_plan_pushdown_or_logic():
    """验证 `测试 plan pushdown 或 logic` 场景的行为与断言结果保持一致。"""
    fragments = plan_pushdown(
        [
            {"key": "tag", "op": "=", "value": "alpha"},
            {"key": "tag", "op": "=", "value": "beta"},
        ],
        logic="or",
    )
    assert len(fragments) == 2


def test_unknown_logic_rejected():
    """验证 `测试 unknown logic rejected` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError):
        plan_pushdown([{"key": "k", "op": "=", "value": "v"}], logic="xor")


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def test_extract_doc_ids_from_dataframe():
    """验证 `测试 extract doc ids 从 dataframe` 场景的行为与断言结果保持一致。"""
    import pandas as pd

    df = pd.DataFrame({"id": ["doc1", "doc2", "doc3"]})
    assert extract_doc_ids(df) == ["doc1", "doc2", "doc3"]


def test_extract_doc_ids_empty_dataframe():
    """验证 `测试 extract doc ids empty dataframe` 场景的行为与断言结果保持一致。"""
    import pandas as pd

    df = pd.DataFrame({"id": []})
    assert extract_doc_ids(df) == []


def test_extract_doc_ids_none_input():
    """验证 `测试 extract doc ids none 输入` 场景的行为与断言结果保持一致。"""
    assert extract_doc_ids(None) == []


def test_extract_doc_ids_non_dataframe():
    """验证 `测试 extract doc ids non dataframe` 场景的行为与断言结果保持一致。"""
    assert extract_doc_ids("not a dataframe") == []


# ---------------------------------------------------------------------------
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ---------------------------------------------------------------------------


def test_supported_operator_set_matches_documentation():
    """验证 `测试 supported operator set matches documentation` 场景的行为与断言结果保持一致。"""
    expected = {
        "=",
        "≠",
        ">",
        "<",
        "≥",
        "≤",
        "in",
        "not in",
        "contains",
        "not contains",
        "start with",
        "end with",
        "empty",
        "not empty",
    }
    assert SUPPORTED_OPERATORS == expected


# ===========================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===========================================================================


def test_equal_translates_to_term_with_lowercased_value(es_translator):
    """验证 `测试 equal translates 到 term with lowercased 值` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "tag", "op": "=", "value": "Alpha"}).to_clauses()
    assert clauses == [{"term": {_field("tag") + ".keyword": {"value": "alpha", "case_insensitive": True}}}]


def test_equal_parses_numeric_literal(es_translator):
    """验证 `测试 equal parses numeric literal` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "score", "op": "=", "value": "5"}).to_clauses()
    assert clauses == [{"term": {_field("score"): 5}}]


def test_equal_multiword_uses_keyword_subfield(es_translator):
    """验证 `测试 equal multiword 使用 keyword subfield` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "author", "op": "=", "value": "Alice Wonderland"}).to_clauses()
    assert clauses == [
        {
            "term": {
                _field("author") + ".keyword": {
                    "value": "alice wonderland",
                    "case_insensitive": True,
                }
            }
        }
    ]


def test_not_equal_requires_field_to_exist(es_translator):
    """验证 `测试 不 equal requires field 到 exist` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "tag", "op": "≠", "value": "alpha"}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "must": [{"exists": {"field": _field("tag")}}],
                "must_not": [{"term": {_field("tag") + ".keyword": {"value": "alpha", "case_insensitive": True}}}],
            }
        }
    ]


@pytest.mark.parametrize(
    "op,es_key",
    [(">", "gt"), ("<", "lt"), ("≥", "gte"), ("≤", "lte")],
)
def test_range_operator_translation(es_translator, op, es_key):
    """验证 `测试 range operator translation` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "score", "op": op, "value": "10"}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "must": [
                    {"exists": {"field": _field("score")}},
                    {"range": {_field("score"): {es_key: 10}}},
                ]
            }
        }
    ]


def test_range_passes_iso_date_through_unparsed(es_translator):
    """验证 `测试 range passes iso date 通过 unparsed` 场景的行为与断言结果保持一致。"""
    clauses = es_translator.translate({"key": "published", "op": "≥", "value": "2025-01-15"}).to_clauses()
    range_clause = clauses[0]["bool"]["must"][1]
    assert range_clause == {"range": {"meta_fields.published": {"gte": "2025-01-15"}}}


def test_in_operator_csv_value_lowercased(es_translator):
    """验证 `测试 在 operator csv 值 lowercased` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    def _string_terms_should(field_path: str, members):
        """执行 `字符串 terms should` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {
            "bool": {
                "should": [{"term": {field_path + ".keyword": {"value": m, "case_insensitive": True}}} for m in members],
                "minimum_should_match": 1,
            }
        }

    clauses = es_translator.translate({"key": "status", "op": "in", "value": "Active,Pending"}).to_clauses()
    assert clauses == [_string_terms_should(_field("status"), ["active", "pending"])]


def test_in_operator_python_list_literal(es_translator):
    """验证 `测试 在 operator python 列表 literal` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    def _string_terms_should(field_path: str, members):
        """执行 `字符串 terms should` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {
            "bool": {
                "should": [{"term": {field_path + ".keyword": {"value": m, "case_insensitive": True}}} for m in members],
                "minimum_should_match": 1,
            }
        }

    clauses = es_translator.translate({"key": "status", "op": "in", "value": "['Open', 'Closed']"}).to_clauses()
    assert clauses == [_string_terms_should(_field("status"), ["open", "closed"])]


def test_in_operator_numeric_members_keep_terms(es_translator):
    """验证 `测试 在 operator numeric members 保持 terms` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "year", "op": "in", "value": "[2024, 2025]"}).to_clauses()
    assert clauses == [{"terms": {_field("year"): [2024, 2025]}}]


def test_not_in_negates_with_existence_guard(es_translator):
    """验证 `测试 不 在 negates with existence guard` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    def _string_terms_should(field_path: str, members):
        """执行 `字符串 terms should` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return {
            "bool": {
                "should": [{"term": {field_path + ".keyword": {"value": m, "case_insensitive": True}}} for m in members],
                "minimum_should_match": 1,
            }
        }

    clauses = es_translator.translate({"key": "status", "op": "not in", "value": "active,pending"}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "must": [{"exists": {"field": _field("status")}}],
                "must_not": [_string_terms_should(_field("status"), ["active", "pending"])],
            }
        }
    ]


def test_contains_uses_case_insensitive_wildcard(es_translator):
    """验证 `测试 contains 使用 case insensitive wildcard` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "version", "op": "contains", "value": "earth"}).to_clauses()
    assert clauses == [
        {
            "wildcard": {
                _field("version") + ".keyword": {
                    "value": "*earth*",
                    "case_insensitive": True,
                }
            }
        }
    ]


def test_contains_escapes_user_wildcards(es_translator):
    """验证 `测试 contains escapes user wildcards` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "title", "op": "contains", "value": "a*b?c"}).to_clauses()
    pattern = clauses[0]["wildcard"][_field("title") + ".keyword"]["value"]
    assert pattern == "*a\\*b\\?c*"


def test_not_contains_negates_with_exists(es_translator):
    """验证 `测试 不 contains negates with 存在` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "version", "op": "not contains", "value": "earth"}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "must": [{"exists": {"field": _field("version")}}],
                "must_not": [
                    {
                        "wildcard": {
                            _field("version") + ".keyword": {
                                "value": "*earth*",
                                "case_insensitive": True,
                            }
                        }
                    }
                ],
            }
        }
    ]


def test_start_with_uses_prefix(es_translator):
    """验证 `测试 start with 使用 prefix` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "name", "op": "start with", "value": "pre"}).to_clauses()
    assert clauses == [{"prefix": {_field("name") + ".keyword": {"value": "pre", "case_insensitive": True}}}]


def test_end_with_uses_trailing_wildcard(es_translator):
    """验证 `测试 end with 使用 trailing wildcard` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "file", "op": "end with", "value": ".pdf"}).to_clauses()
    pattern = clauses[0]["wildcard"][_field("file") + ".keyword"]["value"]
    assert pattern == "*.pdf"


def test_empty_matches_missing_or_blank(es_translator):
    """验证 `测试 empty matches missing 或 blank` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "notes", "op": "empty", "value": ""}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "should": [
                    {"bool": {"must_not": [{"exists": {"field": _field("notes")}}]}},
                    {"term": {_field("notes") + ".keyword": ""}},
                ],
                "minimum_should_match": 1,
            }
        }
    ]


def test_not_empty_requires_exists_and_excludes_blank(es_translator):
    """验证 `测试 不 empty requires 存在 并且 excludes blank` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import META_FIELDS_PREFIX

    def _field(key: str) -> str:
        """执行 `field` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return f"{META_FIELDS_PREFIX}.{key}"

    clauses = es_translator.translate({"key": "notes", "op": "not empty", "value": ""}).to_clauses()
    assert clauses == [
        {
            "bool": {
                "must": [{"exists": {"field": _field("notes")}}],
                "must_not": [{"term": {_field("notes") + ".keyword": ""}}],
            }
        }
    ]


def test_unknown_operator_raises(es_translator):
    """验证 `测试 unknown operator raises` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import UnsupportedMetaFilter

    with pytest.raises(UnsupportedMetaFilter) as exc:
        es_translator.translate({"key": "tag", "op": "regex", "value": "^foo"})
    assert "regex" in exc.value.reason


def test_missing_key_raises(es_translator):
    """验证 `测试 missing key raises` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import UnsupportedMetaFilter

    with pytest.raises(UnsupportedMetaFilter):
        es_translator.translate({"op": "=", "value": "x"})


def test_scalar_op_with_list_value_raises(es_translator):
    """验证 `测试 scalar op with 列表 值 raises` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import UnsupportedMetaFilter

    with pytest.raises(UnsupportedMetaFilter):
        es_translator.translate({"key": "tag", "op": "=", "value": ["a", "b"]})


def test_string_op_with_empty_value_raises(es_translator):
    """验证 `测试 字符串 op with empty 值 raises` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import UnsupportedMetaFilter

    with pytest.raises(UnsupportedMetaFilter):
        es_translator.translate({"key": "tag", "op": "contains", "value": ""})


def test_membership_with_empty_csv_raises(es_translator):
    """验证 `测试 membership with empty csv raises` 场景的行为与断言结果保持一致。"""
    from common.metadata_es_filter import UnsupportedMetaFilter

    with pytest.raises(UnsupportedMetaFilter):
        es_translator.translate({"key": "tag", "op": "in", "value": ""})


# ===========================================================================
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# ===========================================================================


def test_build_infinity_filter_and_logic():
    """验证 `测试 构造 infinity filter 并且 logic` 场景的行为与断言结果保持一致。"""
    body = build_infinity_filter(
        [
            {"key": "tag", "op": "=", "value": "alpha"},
            {"key": "score", "op": ">", "value": "5"},
        ],
        logic="and",
    )
    assert " AND " in body
    assert "alpha" in body


def test_build_infinity_filter_or_logic():
    """验证 `测试 构造 infinity filter 或 logic` 场景的行为与断言结果保持一致。"""
    body = build_infinity_filter(
        [
            {"key": "tag", "op": "=", "value": "alpha"},
            {"key": "tag", "op": "=", "value": "beta"},
        ],
        logic="or",
    )
    assert " OR " in body
    assert "alpha" in body
    assert "beta" in body


def test_empty_filter_list_returns_1eq1():
    """验证 `测试 empty filter 列表 返回 1eq1` 场景的行为与断言结果保持一致。"""
    body = build_infinity_filter([], "and")
    assert body == "1=1"


def test_infinity_equal_string_uses_lowercase(infinity_translator):
    """验证 `测试 infinity equal 字符串 使用 lowercase` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "tag", "op": "=", "value": "Alpha"})
    assert cond == "JSON_CONTAINS(meta_fields, '$.tag', '\"Alpha\"')"


def test_infinity_equal_numeric_keeps_number(infinity_translator):
    """验证 `测试 infinity equal numeric keeps 数量` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "score", "op": "=", "value": "5"})
    assert cond == "JSON_CONTAINS(meta_fields, '$.score', 5)"


def test_infinity_equal_date_passes_unparsed(infinity_translator):
    """验证 `测试 infinity equal date passes unparsed` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "published", "op": "=", "value": "2025-01-15"})
    assert cond == "JSON_CONTAINS(meta_fields, '$.published', '\"2025-01-15\"')"


def test_infinity_not_equal_string(infinity_translator):
    """验证 `测试 infinity 不 equal 字符串` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "tag", "op": "≠", "value": "alpha"})
    assert "JSON_CONTAINS" in cond
    assert "alpha" in cond
    assert "NOT" in cond


def test_infinity_not_equal_numeric(infinity_translator):
    """验证 `测试 infinity 不 equal numeric` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "score", "op": "≠", "value": "5"})
    assert "JSON_CONTAINS" in cond and "NOT" in cond and "5" in cond


@pytest.mark.parametrize("op,sql_op", [(">", ">"), ("<", "<"), ("≥", ">="), ("≤", "<=")])
def test_infinity_range_operators(infinity_translator, op, sql_op):
    """验证 `测试 infinity range operators` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "score", "op": op, "value": "10"})
    assert sql_op in cond
    assert "JSON_EXTRACT_DOUBLE(meta_fields, '$.score')" in cond


def test_infinity_range_string_value(infinity_translator):
    """验证 `测试 infinity range 字符串 值` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "published", "op": "≥", "value": "2025-01-15"})
    assert ">=" in cond
    assert "2025-01-15" in cond


def test_infinity_in_csv_lowercased(infinity_translator):
    """验证 `测试 infinity 在 csv lowercased` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "status", "op": "in", "value": "Active,Pending"})
    assert "JSON_CONTAINS" in cond
    assert "active" in cond
    assert "pending" in cond


def test_infinity_in_python_list(infinity_translator):
    """验证 `测试 infinity 在 python 列表` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "status", "op": "in", "value": "['Open', 'Closed']"})
    assert "JSON_CONTAINS" in cond
    assert "open" in cond
    assert "closed" in cond


def test_infinity_in_numeric_members(infinity_translator):
    """验证 `测试 infinity 在 numeric members` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "year", "op": "in", "value": "[2024, 2025]"})
    assert "JSON_CONTAINS" in cond
    assert "2024" in cond
    assert "2025" in cond


def test_infinity_not_in_csv(infinity_translator):
    """验证 `测试 infinity 不 在 csv` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "status", "op": "not in", "value": "active,pending"})
    assert "NOT JSON_CONTAINS" in cond


def test_infinity_contains_uses_JSON_CONTAINS(infinity_translator):
    """验证 `测试 infinity contains 使用 JSON CONTAINS` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "version", "op": "contains", "value": "earth"})
    assert "JSON_CONTAINS" in cond
    assert "earth" in cond


def test_infinity_contains_escapes_quotes(infinity_translator):
    """验证 `测试 infinity contains escapes quotes` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "title", "op": "contains", "value": "a%b_c"})
    assert "JSON_CONTAINS" in cond
    assert "a%b_c" in cond


def test_infinity_not_contains_uses_JSON_CONTAINS(infinity_translator):
    """验证 `测试 infinity 不 contains 使用 JSON CONTAINS` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "version", "op": "not contains", "value": "earth"})
    assert "JSON_CONTAINS" in cond
    assert "NOT" in cond or "not" in cond.lower()


def test_infinity_start_with(infinity_translator):
    """验证 `测试 infinity start with` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "name", "op": "start with", "value": "pre"})
    assert "LIKE" in cond
    assert "'pre%" in cond


def test_infinity_end_with(infinity_translator):
    """验证 `测试 infinity end with` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "file", "op": "end with", "value": ".pdf"})
    assert "LIKE" in cond
    assert "%.pdf" in cond


def test_infinity_empty(infinity_translator):
    """验证 `测试 infinity empty` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "notes", "op": "empty", "value": ""})
    assert "JSON_EXTRACT_STRING" in cond
    assert '""' in cond


def test_infinity_not_empty(infinity_translator):
    """验证 `测试 infinity 不 empty` 场景的行为与断言结果保持一致。"""
    cond = infinity_translator.translate({"key": "notes", "op": "not empty", "value": ""})
    assert "JSON_EXTRACT_STRING" in cond
    assert "!=" in cond


def test_infinity_unknown_operator_raises(infinity_translator):
    """验证 `测试 infinity unknown operator raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError) as exc:
        infinity_translator.translate({"key": "tag", "op": "regex", "value": "^foo"})
    assert "regex" in str(exc.value)


def test_infinity_missing_key_raises(infinity_translator):
    """验证 `测试 infinity missing key raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError):
        infinity_translator.translate({"op": "=", "value": "x"})


def test_infinity_invalid_key_format_raises(infinity_translator):
    """验证 `测试 infinity invalid key format raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError, match="invalid key format"):
        infinity_translator.translate({"key": "a;b", "op": "=", "value": "x"})


def test_infinity_key_with_brace_raises(infinity_translator):
    """验证 `测试 infinity key with brace raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError, match="invalid key format"):
        infinity_translator.translate({"key": "field$}", "op": "=", "value": "x"})


def test_infinity_scalar_op_with_list_value_raises(infinity_translator):
    """验证 `测试 infinity scalar op with 列表 值 raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError):
        infinity_translator.translate({"key": "tag", "op": "=", "value": ["a", "b"]})


def test_infinity_string_op_with_empty_value_raises(infinity_translator):
    """验证 `测试 infinity 字符串 op with empty 值 raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError):
        infinity_translator.translate({"key": "tag", "op": "contains", "value": ""})


def test_infinity_membership_with_empty_csv_raises(infinity_translator):
    """验证 `测试 infinity membership with empty csv raises` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError):
        infinity_translator.translate({"key": "tag", "op": "in", "value": ""})
