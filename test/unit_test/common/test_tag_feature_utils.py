"""
模块概述：
本模块收集 `test/unit_test/common/test_tag_feature_utils.py` 的单元测试，围绕 `tag feature utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from common.tag_feature_utils import parse_tag_features, validate_tag_features


def test_validate_tag_features_accepts_numeric_dict():
    """验证 `测试 validate tag features accepts numeric dict` 场景的行为与断言结果保持一致。"""
    assert validate_tag_features({"apple": 1, "banana": 2.5}) == {
        "apple": 1.0,
        "banana": 2.5,
    }


def test_validate_tag_features_rejects_string_payload():
    """验证 `测试 validate tag features rejects 字符串 载荷` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError, match="object mapping string tags"):
        validate_tag_features('{"apple": 1.0}')


def test_validate_tag_features_rejects_non_finite_or_non_numeric_values():
    """验证 `测试 validate tag features rejects non finite 或 non numeric values` 场景的行为与断言结果保持一致。"""
    with pytest.raises(ValueError, match="finite numbers"):
        validate_tag_features({"apple": float("inf")})

    with pytest.raises(ValueError, match="finite numbers"):
        validate_tag_features({"apple": "1.0"})


def test_parse_tag_features_supports_legacy_python_literal_strings():
    """验证 `测试 parse tag features supports legacy python literal strings` 场景的行为与断言结果保持一致。"""
    assert parse_tag_features("{'apple': 2.0}", allow_python_literal=True) == {"apple": 2.0}


def test_parse_tag_features_ignores_executable_strings():
    """验证 `测试 parse tag features ignores executable strings` 场景的行为与断言结果保持一致。"""
    payload = '{"apple": (__import__("time").sleep(1) or 1.0)}'
    assert parse_tag_features(payload, allow_python_literal=True) == {}
