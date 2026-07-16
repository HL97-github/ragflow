"""
模块概述：
本模块收集 `test/unit_test/common/test_metadata_filter_operators.py` 的单元测试，围绕 `metadata filter operators` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from common.metadata_utils import meta_filter


def test_contains():
    # 返回 分块 where metadata contains 值
    """验证 `测试 contains` 场景的行为与断言结果保持一致。"""
    metas = {"version": {"hello earth": ["doc1"], "hello mars": ["doc2"]}}
    filters = [{"key": "version", "op": "contains", "value": "earth"}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_not_contains():
    # 返回 分块 where metadata 会 不 contain 值
    """验证 `测试 不 contains` 场景的行为与断言结果保持一致。"""
    metas = {"version": {"hello earth": ["doc1"], "hello mars": ["doc2"]}}
    filters = [{"key": "version", "op": "not contains", "value": "earth"}]

    assert meta_filter(metas, filters) == ["doc2"]


def test_in_operator():
    # 返回 分块 是 在 值
    """验证 `测试 在 operator` 场景的行为与断言结果保持一致。"""
    metas = {"status": {"active": ["doc1"], "pending": ["doc2"], "done": ["doc3"]}}
    filters = [{"key": "status", "op": "in", "value": "active,pending"}]

    assert set(meta_filter(metas, filters)) == {"doc1", "doc2"}


def test_not_in_operator():
    # 返回 分块 是 不 在 值
    """验证 `测试 不 在 operator` 场景的行为与断言结果保持一致。"""
    metas = {"status": {"active": ["doc1"], "pending": ["doc2"], "done": ["doc3"]}}
    filters = [{"key": "status", "op": "not in", "value": "active,pending"}]

    assert meta_filter(metas, filters) == ["doc3"]


def test_in_operator_with_list_value_is_case_insensitive():
    """验证 `测试 在 operator with 列表 值 是 case insensitive` 场景的行为与断言结果保持一致。"""
    metas = {"product": {"F2": ["doc1"], "F11": ["doc2"], "G1": ["doc3"]}}
    filters = [{"key": "product", "op": "in", "value": ["F2", "F11"]}]

    assert set(meta_filter(metas, filters)) == {"doc1", "doc2"}


def test_not_in_operator_with_list_value_is_case_insensitive():
    """验证 `测试 不 在 operator with 列表 值 是 case insensitive` 场景的行为与断言结果保持一致。"""
    metas = {"product": {"F2": ["doc1"], "F11": ["doc2"], "G1": ["doc3"]}}
    filters = [{"key": "product", "op": "not in", "value": ["F2", "F11"]}]

    assert meta_filter(metas, filters) == ["doc3"]


def test_start_with():
    # 返回 分块 值
    """验证 `测试 start with` 场景的行为与断言结果保持一致。"""
    metas = {"name": {"prefix_value": ["doc1"], "other": ["doc2"]}}
    filters = [{"key": "name", "op": "start with", "value": "pre"}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_end_with():
    # 返回 分块 值
    """验证 `测试 end with` 场景的行为与断言结果保持一致。"""
    metas = {"file": {"report.pdf": ["doc1"], "image.png": ["doc2"]}}
    filters = [{"key": "file", "op": "end with", "value": ".pdf"}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_empty():
    # 返回 分块 是
    """验证 `测试 empty` 场景的行为与断言结果保持一致。"""
    metas = {"notes": {"": ["doc1"], "non-empty": ["doc2"]}}
    filters = [{"key": "notes", "op": "empty", "value": ""}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_not_empty():
    # 返回 分块 是 不
    """验证 `测试 不 empty` 场景的行为与断言结果保持一致。"""
    metas = {"notes": {"": ["doc1"], "non-empty": ["doc2"]}}
    filters = [{"key": "notes", "op": "not empty", "value": ""}]

    assert meta_filter(metas, filters) == ["doc2"]


def test_equal():
    # 返回 分块 是 到 值
    """验证 `测试 equal` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"5": ["doc1"], "6": ["doc2"]}}
    filters = [{"key": "score", "op": "=", "value": "5"}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_not_equal():
    # 返回 分块 是 不 到 值
    """验证 `测试 不 equal` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"5": ["doc1"], "6": ["doc2"]}}
    filters = [{"key": "score", "op": "≠", "value": "5"}]

    assert meta_filter(metas, filters) == ["doc2"]


def test_greater_than():
    # 返回 分块 是 值
    """验证 `测试 greater than` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"10": ["doc1"], "2": ["doc2"]}}
    filters = [{"key": "score", "op": ">", "value": "5"}]

    assert meta_filter(metas, filters) == ["doc1"]


def test_less_than():
    # 返回 分块 是 值
    """验证 `测试 less than` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"10": ["doc1"], "2": ["doc2"]}}
    filters = [{"key": "score", "op": "<", "value": "5"}]

    assert meta_filter(metas, filters) == ["doc2"]


def test_greater_than_or_equal():
    # 返回 分块 是 或 到 值
    """验证 `测试 greater than 或 equal` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"5": ["doc1"], "6": ["doc2"], "4": ["doc3"]}}
    filters = [{"key": "score", "op": "≥", "value": "5"}]

    assert set(meta_filter(metas, filters)) == {"doc1", "doc2"}


def test_less_than_or_equal():
    # 返回 分块 是 或 到 值
    """验证 `测试 less than 或 equal` 场景的行为与断言结果保持一致。"""
    metas = {"score": {"5": ["doc1"], "6": ["doc2"], "4": ["doc3"]}}
    filters = [{"key": "score", "op": "≤", "value": "5"}]

    assert set(meta_filter(metas, filters)) == {"doc1", "doc3"}


def test_and_logic_returns_empty_when_first_condition_matches_nothing():
    """验证 `测试 并且 logic 返回 empty when first condition matches nothing` 场景的行为与断言结果保持一致。"""
    metas = {
        "author": {"Alice": ["doc1"]},
        "page_count": {"40": ["doc2"], "10": ["doc3"]},
    }
    filters = [
        {"key": "author", "op": "contains", "value": "Toby"},
        {"key": "page_count", "op": ">", "value": "30"},
    ]

    assert meta_filter(metas, filters, logic="and") == []


def test_and_logic_intersects_matching_conditions():
    """验证 `测试 并且 logic intersects matching conditions` 场景的行为与断言结果保持一致。"""
    metas = {
        "author": {"Toby Jones": ["doc1"], "Alice": ["doc2"]},
        "page_count": {"40": ["doc1"], "10": ["doc2"]},
    }
    filters = [
        {"key": "author", "op": "contains", "value": "Toby"},
        {"key": "page_count", "op": ">", "value": "30"},
    ]

    assert meta_filter(metas, filters, logic="and") == ["doc1"]


def test_or_logic_still_unions_after_empty_first_condition():
    """验证 `测试 或 logic 仍然 unions 之后 empty first condition` 场景的行为与断言结果保持一致。"""
    metas = {
        "author": {"Alice": ["doc1"]},
        "page_count": {"40": ["doc2"], "10": ["doc3"]},
    }
    filters = [
        {"key": "author", "op": "contains", "value": "Toby"},
        {"key": "page_count", "op": ">", "value": "30"},
    ]

    assert set(meta_filter(metas, filters, logic="or")) == {"doc2"}
