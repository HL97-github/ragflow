#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
本模块收集 `test/unit_test/rag/llm/test_clean_conf_whitelist.py` 的单元测试，围绕 `干净 conf whitelist` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
from unittest.mock import MagicMock

import pytest

if isinstance(sys.modules.get("rag.llm.chat_model"), MagicMock):
    del sys.modules["rag.llm.chat_model"]

from rag.llm import SupportedLiteLLMProvider
from rag.llm.chat_model import (
    ALLOWED_GEN_CONF_KEYS,
    LITELLM_ALLOWED_GEN_CONF_KEYS,
    Base,
    LiteLLMBase,
)


class _ConcreteBase(Base):
    """定义 `ConcreteBase` 相关的测试辅助类型，服务当前单元测试。"""


class _ConcreteLiteLLM(LiteLLMBase):
    """定义 `ConcreteLiteLLM` 相关的测试辅助类型，服务当前单元测试。"""


def _make_base(model_name="gpt-4o"):
    """构造 `make base` 所需的测试数据或替身对象，便于复用场景搭建。"""
    inst = _ConcreteBase.__new__(_ConcreteBase)
    inst.model_name = model_name
    return inst


def _make_litellm(model_name="gpt-4o", provider=""):
    """构造 `make litellm` 所需的测试数据或替身对象，便于复用场景搭建。"""
    inst = _ConcreteLiteLLM.__new__(_ConcreteLiteLLM)
    inst.model_name = model_name
    inst.provider = provider
    return inst


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
def test_litellm_drops_model_type():
    """验证 `测试 litellm drops model 类型` 场景的行为与断言结果保持一致。"""
    cleaned = _make_litellm()._clean_conf({"temperature": 0.5, "model_type": "chat"})
    assert "model_type" not in cleaned
    assert cleaned["temperature"] == 0.5


def test_base_drops_model_type():
    """验证 `测试 base drops model 类型` 场景的行为与断言结果保持一致。"""
    cleaned = _make_base()._clean_conf({"temperature": 0.5, "model_type": "chat"})
    assert "model_type" not in cleaned
    assert cleaned["temperature"] == 0.5


def test_base_drops_litellm_reasoning_controls():
    """验证 `测试 base drops litellm reasoning controls` 场景的行为与断言结果保持一致。"""
    cleaned = _make_base()._clean_conf({"temperature": 0.5, "thinking": {"type": "enabled"}, "enable_thinking": True})
    assert "thinking" not in cleaned
    assert "enable_thinking" not in cleaned
    assert cleaned["temperature"] == 0.5


@pytest.mark.parametrize("stray_key", ["model_type", "llm_id", "parameter", "icon", "foo"])
def test_litellm_drops_arbitrary_internal_keys(stray_key):
    """验证 `测试 litellm drops arbitrary internal keys` 场景的行为与断言结果保持一致。"""
    cleaned = _make_litellm()._clean_conf({stray_key: "x", "top_p": 0.9})
    assert stray_key not in cleaned
    assert cleaned["top_p"] == 0.9


# --------------------------------------------------------------------------- #
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# --------------------------------------------------------------------------- #
def test_litellm_preserves_known_generation_params():
    """验证 `测试 litellm preserves known generation params` 场景的行为与断言结果保持一致。"""
    gen_conf = {
        "temperature": 0.7,
        "top_p": 0.95,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
    }
    cleaned = _make_litellm()._clean_conf(dict(gen_conf))
    assert cleaned == gen_conf


def test_litellm_preserves_thinking_param():
    """验证 `测试 litellm preserves thinking param` 场景的行为与断言结果保持一致。"""
    cleaned = _make_litellm()._clean_conf({"thinking": {"type": "enabled"}, "temperature": 1.0})
    assert cleaned["thinking"] == {"type": "enabled"}


def test_litellm_preserves_provider_mapped_thinking_param():
    """验证 `测试 litellm preserves 提供方 mapped thinking param` 场景的行为与断言结果保持一致。"""
    cleaned = _make_litellm(
        "kimi-k2.6-preview",
        SupportedLiteLLMProvider.Moonshot,
    )._clean_conf({"thinking": {"type": "enabled"}, "temperature": 1.0})
    assert cleaned["thinking"] == {"type": "enabled"}


def test_max_tokens_is_dropped_on_both_backends():
    """验证 `测试 max token 是 dropped on both backends` 场景的行为与断言结果保持一致。"""
    assert "max_tokens" not in _make_litellm()._clean_conf({"max_tokens": 100, "temperature": 0.3})
    assert "max_tokens" not in _make_base()._clean_conf({"max_tokens": 100, "temperature": 0.3})


# --------------------------------------------------------------------------- #
# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
# --------------------------------------------------------------------------- #
def test_litellm_whitelist_is_superset_of_base():
    """验证 `测试 litellm whitelist 是 superset 的 base` 场景的行为与断言结果保持一致。"""
    assert ALLOWED_GEN_CONF_KEYS <= LITELLM_ALLOWED_GEN_CONF_KEYS


def test_model_type_not_whitelisted_anywhere():
    """验证 `测试 model 类型 不 whitelisted anywhere` 场景的行为与断言结果保持一致。"""
    assert "model_type" not in ALLOWED_GEN_CONF_KEYS
    assert "model_type" not in LITELLM_ALLOWED_GEN_CONF_KEYS
