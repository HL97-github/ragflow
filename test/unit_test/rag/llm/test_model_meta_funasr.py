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
本模块收集 `test/unit_test/rag/llm/test_model_meta_funasr.py` 的单元测试，围绕 `model meta funasr` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from common.constants import LLMType
from rag.llm.model_meta import FunASR


pytestmark = pytest.mark.p2


def test_funasr_formats_server_models_as_speech_to_text():
    """验证 `测试 funasr formats 服务端 models 作为 speech 到 文本` 场景的行为与断言结果保持一致。"""
    provider = FunASR(api_key="", base_url="http://localhost:8000/v1")

    models = provider._format_model_list(
        {
            "object": "list",
            "data": [
                {"id": "fun-asr-nano", "object": "model"},
                {"id": "sensevoice", "object": "model"},
                {"object": "model"},
            ],
        }
    )

    assert models == [
        {"name": "fun-asr-nano", "model_types": [LLMType.ASR.value], "features": [], "max_tokens": 8192},
        {"name": "sensevoice", "model_types": [LLMType.ASR.value], "features": [], "max_tokens": 8192},
    ]


def test_funasr_rejects_malformed_model_lists():
    """验证 `测试 funasr rejects 格式异常的 model lists` 场景的行为与断言结果保持一致。"""
    provider = FunASR(api_key="", base_url="http://localhost:8000/v1")

    assert provider._format_model_list({}) == []
    assert provider._format_model_list({"data": "sensevoice"}) == []


def test_funasr_uses_openai_compatible_models_endpoint():
    """验证 `测试 funasr 使用 OpenAI compatible models endpoint` 场景的行为与断言结果保持一致。"""
    assert FunASR(api_key="", base_url="http://localhost:8000/v1")._get_model_list_url() == "http://localhost:8000/v1/models"
    assert FunASR(api_key="", base_url="http://localhost:8000")._get_model_list_url() == "http://localhost:8000/v1/models"
