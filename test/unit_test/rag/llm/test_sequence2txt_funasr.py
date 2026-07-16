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
本模块收集 `test/unit_test/rag/llm/test_sequence2txt_funasr.py` 的单元测试，围绕 `sequence2txt funasr` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rag.llm.sequence2txt_model import FunASRSeq2txt


pytestmark = pytest.mark.p2


@patch("rag.llm.sequence2txt_model.OpenAI")
def test_funasr_defaults_to_local_sensevoice(mock_openai):
    """验证 `测试 funasr defaults 到 本地 sensevoice` 场景的行为与断言结果保持一致。"""
    provider = FunASRSeq2txt(key="")

    mock_openai.assert_called_once_with(api_key="funasr", base_url="http://localhost:8000/v1")
    assert provider._FACTORY_NAME == "FunASR"
    assert provider.model_name == "sensevoice"
    assert provider.base_url == "http://localhost:8000/v1"


@patch("rag.llm.sequence2txt_model.OpenAI")
def test_funasr_forwards_custom_connection_settings(mock_openai):
    """验证 `测试 funasr forwards custom connection settings` 场景的行为与断言结果保持一致。"""
    provider = FunASRSeq2txt(
        key="local-secret",
        model_name="paraformer",
        base_url="http://funasr.internal:9000",
    )

    mock_openai.assert_called_once_with(api_key="local-secret", base_url="http://funasr.internal:9000/v1")
    assert provider.model_name == "paraformer"


@patch("rag.llm.sequence2txt_model.OpenAI")
def test_funasr_empty_base_url_uses_local_default(mock_openai):
    """验证 `测试 funasr empty base url 使用 本地 默认` 场景的行为与断言结果保持一致。"""
    FunASRSeq2txt(key=None, base_url="")

    mock_openai.assert_called_once_with(api_key="funasr", base_url="http://localhost:8000/v1")


@patch("rag.llm.sequence2txt_model.OpenAI")
def test_funasr_transcription_uses_openai_compatible_endpoint(mock_openai, tmp_path):
    """验证 `测试 funasr transcription 使用 OpenAI compatible endpoint` 场景的行为与断言结果保持一致。"""
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFF-test-audio")

    client = MagicMock()
    client.audio.transcriptions.create.return_value = SimpleNamespace(text="  hello from FunASR  ")
    mock_openai.return_value = client
    provider = FunASRSeq2txt(key="", model_name="sensevoice")

    with patch("rag.llm.sequence2txt_model.num_tokens_from_string", return_value=4):
        text, token_count = provider.transcription(audio_path)

    assert text == "hello from FunASR"
    assert token_count == 4
    call = client.audio.transcriptions.create.call_args
    assert call.kwargs["model"] == "sensevoice"
    assert call.kwargs["file"].closed
