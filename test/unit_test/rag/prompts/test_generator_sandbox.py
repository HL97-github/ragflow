#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
本模块收集 `test/unit_test/rag/prompts/test_generator_sandbox.py` 的单元测试，围绕 `generator sandbox` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from jinja2.exceptions import SecurityError, UndefinedError
from jinja2.sandbox import SandboxedEnvironment

from rag.prompts.generator import PROMPT_JINJA_ENV


@pytest.mark.p1
class TestJinjaSandbox:
    """归类 `TestJinjaSandbox` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.p1
    @pytest.mark.parametrize(
        "payload",
        [
            # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
            "{{ self.__class__.__mro__[1].__subclasses__() }}",
            "{{ ''.__class__.__mro__[1].__subclasses__() }}",
            "{{ request.__class__.__mro__[1].__subclasses__() }}",
            # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
            "{{ config.__class__.__init__.__globals__['os'] }}",
        ],
    )
    def test_ssti_payload_blocked(self, payload):
        """验证 `测试 ssti 载荷 blocked` 场景的行为与断言结果保持一致。"""
        assert isinstance(PROMPT_JINJA_ENV, SandboxedEnvironment), "PROMPT_JINJA_ENV must use SandboxedEnvironment to prevent SSTI"
        template = PROMPT_JINJA_ENV.from_string(payload)
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        with pytest.raises((SecurityError, AttributeError, UndefinedError)) as exc_info:
            template.render()
        # 验证
        exc_msg = str(exc_info.value)
        assert any(x in exc_msg.lower() for x in ["unsafe", "security", "__mro__"])

    @pytest.mark.p1
    def test_safe_template_rendering(self):
        """验证 `测试 safe template rendering` 场景的行为与断言结果保持一致。"""
        template = PROMPT_JINJA_ENV.from_string("Hello, {{ name }}!")
        result = template.render(name="World")
        assert result == "Hello, World!"

    @pytest.mark.p1
    def test_loop_and_conditional_rendering(self):
        """验证 `测试 loop 并且 conditional rendering` 场景的行为与断言结果保持一致。"""
        template = PROMPT_JINJA_ENV.from_string("{% for item in items %}{{ item }}{% endfor %}")
        result = template.render(items=["a", "b", "c"])
        assert result == "abc"
