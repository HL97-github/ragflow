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
本模块收集 `test/unit_test/rag/llm/conftest.py` 的单元测试，围绕 `conftest` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import os
import sys
import types
from enum import StrEnum

# 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
_RAGFLOW_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_RAG_LLM_DIR = os.path.join(_RAGFLOW_ROOT, "rag", "llm")


def _install_rag_llm_stub():
    """执行 `install rag llm 桩对象` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    if "rag.llm" in sys.modules:
        return

    # 创建 一个 桩对象 该 会 不 运行 真实
    llm_pkg = types.ModuleType("rag.llm")
    llm_pkg.__path__ = [_RAG_LLM_DIR]
    llm_pkg.__package__ = "rag.llm"
    # 提供 用于 真实 构造
    llm_pkg.EmbeddingModel = {}
    llm_pkg.ChatModel = {}
    llm_pkg.CvModel = {}
    llm_pkg.RerankModel = {}
    llm_pkg.Seq2txtModel = {}
    llm_pkg.TTSModel = {}
    llm_pkg.OcrModel = {}

    class SupportedLiteLLMProvider(StrEnum):
        """定义 `SupportedLiteLLMProvider` 相关的测试辅助类型，服务当前单元测试。"""
        Tongyi_Qianwen = "Tongyi-Qianwen"
        Dashscope = "Dashscope"
        Moonshot = "Moonshot"
        ZHIPU_AI = "ZHIPU-AI"
        OpenAI = "OpenAI"
        Azure_OpenAI = "Azure-OpenAI"
        HunYuan = "Tencent Hunyuan"

    llm_pkg.SupportedLiteLLMProvider = SupportedLiteLLMProvider
    llm_pkg.FACTORY_DEFAULT_BASE_URL = {}
    llm_pkg.LITELLM_PROVIDER_PREFIX = {}
    sys.modules["rag.llm"] = llm_pkg


_install_rag_llm_stub()
