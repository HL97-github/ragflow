#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

"""
模块概述：
本模块收集 `test/unit_test/agent/component/test_deepl.py` 的单元测试，围绕 `deepl` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import patch

import pytest

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
pytest.importorskip("deepl")

from agent.tools.deepl import DeepL, DeepLParam  # noqa: E402


class _Canvas:
    """定义 `Canvas` 相关的测试辅助类型，服务当前单元测试。"""
    def is_canceled(self):
        """执行 `是 已取消` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return False


def _deepl(param=None):
    """执行 `deepl` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cpn = DeepL.__new__(DeepL)
    cpn._canvas = _Canvas()
    cpn._param = param or DeepLParam()
    return cpn


def test_check_passes_with_defaults():
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    """验证 `测试 检查 passes with defaults` 场景的行为与断言结果保持一致。"""
    DeepLParam().check()


def test_check_rejects_invalid_source_lang():
    """验证 `测试 检查 rejects invalid source lang` 场景的行为与断言结果保持一致。"""
    param = DeepLParam()
    param.source_lang = "XX"
    with pytest.raises(ValueError):
        param.check()


def test_check_rejects_invalid_target_lang():
    """验证 `测试 检查 rejects invalid target lang` 场景的行为与断言结果保持一致。"""
    param = DeepLParam()
    param.target_lang = "XX"
    with pytest.raises(ValueError):
        param.check()


@pytest.mark.p1
def test_run_returns_error_on_translation_failure():
    """验证 `测试 运行 返回 错误 on translation failure` 场景的行为与断言结果保持一致。"""
    cpn = _deepl()
    cpn._param.inputs = {"content": {"value": ["hello"]}}

    with patch.object(DeepL, "get_input", return_value={"content": ["hello"]}):
        with patch("agent.tools.deepl.deepl.Translator") as translator_cls:
            translator_cls.return_value.translate_text.side_effect = RuntimeError("boom")
            result = cpn._run([])

    assert "**Error**:boom" in result.iloc[0]["content"]
