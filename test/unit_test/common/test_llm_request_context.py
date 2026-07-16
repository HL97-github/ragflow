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
本模块收集 `test/unit_test/common/test_llm_request_context.py` 的单元测试，围绕 `llm 请求 上下文` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import types

import pytest

from common.llm_request_context import (
    current_llm_user,
    llm_request_context,
    reset_llm_request_context,
    set_llm_request_context,
)


@pytest.fixture(autouse=True)
def _isolate_context():
    """执行 `isolate 上下文` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    token = llm_request_context.set(None)
    yield
    try:
        llm_request_context.reset(token)
    except ValueError:
        llm_request_context.set(None)


@pytest.mark.p2
class TestCurrentLlmUser:
    """归类 `TestCurrentLlmUser` 相关的测试场景，便于集中阅读断言意图。"""
    def test_no_active_context_returns_none(self):
        """验证 `测试 没有 active 上下文 返回 none` 场景的行为与断言结果保持一致。"""
        assert current_llm_user() is None

    def test_session_id_preferred_over_user_id(self):
        """验证 `测试 session id preferred over user id` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="sess-1", user_id="user-1")
        try:
            assert current_llm_user() == "sess-1"
        finally:
            reset_llm_request_context(token)

    def test_falls_back_to_user_id_without_session(self):
        """验证 `测试 falls back 到 user id 不依赖 session` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id=None, user_id="user-1")
        try:
            assert current_llm_user() == "user-1"
        finally:
            reset_llm_request_context(token)

    def test_empty_identifiers_return_none(self):
        """验证 `测试 empty identifiers 返回 none` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id=None, user_id=None)
        try:
            assert current_llm_user() is None
        finally:
            reset_llm_request_context(token)

    def test_identifier_is_truncated_to_128_chars(self):
        """验证 `测试 identifier 是 truncated 到 128 chars` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="s" * 200)
        try:
            assert current_llm_user() == "s" * 128
        finally:
            reset_llm_request_context(token)


@pytest.mark.p2
class TestSetResetLifecycle:
    """归类 `TestSetResetLifecycle` 相关的测试场景，便于集中阅读断言意图。"""
    def test_reset_restores_previous_context(self):
        """验证 `测试 重置 restores previous 上下文` 场景的行为与断言结果保持一致。"""
        outer = set_llm_request_context(session_id="outer")
        try:
            inner = set_llm_request_context(session_id="inner")
            assert current_llm_user() == "inner"
            reset_llm_request_context(inner)
            assert current_llm_user() == "outer"
        finally:
            reset_llm_request_context(outer)

    def test_reset_with_stale_token_does_not_raise(self):
        """验证 `测试 重置 with stale token 会 不 raise` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="x")
        reset_llm_request_context(token)
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        reset_llm_request_context(token)
        assert current_llm_user() is None


@pytest.mark.p2
class TestCompletionArgsUserPrecedence:
    """归类 `TestCompletionArgsUserPrecedence` 相关的测试场景，便于集中阅读断言意图。"""

    def _construct(self, **kwargs):
        """执行 `construct` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        chat_model = pytest.importorskip("rag.llm.chat_model")
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        fake = types.SimpleNamespace(model_name="m", api_key="k", max_retries=0, provider="")
        return chat_model.LiteLLMBase._construct_completion_args(fake, [], False, False, **kwargs)

    def test_context_user_applied_when_caller_omits_it(self):
        """验证 `测试 上下文 user applied when caller omits 它` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="sess-9", user_id="user-9")
        try:
            args = self._construct()
            assert args["user"] == "sess-9"
        finally:
            reset_llm_request_context(token)

    def test_caller_user_overrides_context(self):
        """验证 `测试 caller user overrides 上下文` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="sess-9")
        try:
            args = self._construct(user="explicit-caller")
            assert args["user"] == "explicit-caller"
        finally:
            reset_llm_request_context(token)

    def test_caller_empty_user_suppresses_forwarding(self):
        """验证 `测试 caller empty user suppresses forwarding` 场景的行为与断言结果保持一致。"""
        token = set_llm_request_context(session_id="sess-9")
        try:
            args = self._construct(user="")
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            assert args["user"] == ""
        finally:
            reset_llm_request_context(token)

    def test_no_context_leaves_user_unset(self):
        """验证 `测试 没有 上下文 leaves user unset` 场景的行为与断言结果保持一致。"""
        args = self._construct()
        assert "user" not in args
