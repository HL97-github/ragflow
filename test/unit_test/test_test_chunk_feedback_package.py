"""
模块概述：
本模块收集 `test/unit_test/test_test_chunk_feedback_package.py` 的单元测试，围绕 `分块 feedback package` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import importlib
import sys
from types import ModuleType

import pytest

pytestmark = pytest.mark.p2


def test_chunk_feedback_package_import_is_safe_when_common_is_shadowed(monkeypatch):
    """验证 `测试 分块 feedback package 导入 是 safe when 通用 是 shadowed` 场景的行为与断言结果保持一致。"""
    shadow_common = ModuleType("common")
    monkeypatch.setitem(sys.modules, "common", shadow_common)
    monkeypatch.delitem(
        sys.modules,
        "test.testcases.test_web_api.test_chunk_feedback",
        raising=False,
    )

    module = importlib.import_module("test.testcases.test_web_api.test_chunk_feedback")

    assert module is not None
