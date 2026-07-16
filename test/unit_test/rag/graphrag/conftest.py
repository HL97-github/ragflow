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
本模块收集 `test/unit_test/rag/graphrag/conftest.py` 的单元测试，围绕 `conftest` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import sys
from unittest.mock import MagicMock

_modules_to_mock = [
    "quart",
    "common.connection_utils",
    "common.settings",
    "common.doc_store",
    "common.doc_store.doc_store_base",
    "api.db.services",
    "api.db.services.task_service",
    "rag.graphrag.general.leiden",
    "rag.llm.chat_model",
    "rag.nlp",
    "rag.nlp.search",
    "rag.nlp.rag_tokenizer",
    "rag.utils.redis_conn",
]

for mod_name in _modules_to_mock:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

# 中文学习注释：说明当前测试场景或辅助步骤的目的。
sys.modules["common.connection_utils"].timeout = lambda *a, **kw: lambda fn: fn
sys.modules["api.db.services.task_service"].has_canceled = lambda *_a, **_kw: False
sys.modules["rag.graphrag.general.leiden"].run = lambda *_a, **_kw: {}
sys.modules["rag.graphrag.general.leiden"].add_community_info2graph = lambda *_a, **_kw: None
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 中文学习注释：说明当前测试场景或辅助步骤的目的。
# 真实 作为 它 是
if isinstance(sys.modules["rag.llm.chat_model"], MagicMock):
    sys.modules["rag.llm.chat_model"].Base = object
