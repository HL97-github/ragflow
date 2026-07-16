"""
模块概述：
本模块收集 `test/unit_test/agent/component/test_llm_prompt.py` 的单元测试，围绕 `llm prompt` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest

from agent.component.llm import LLM, LLMParam


def _llm(prompts=None):
    """执行 `llm` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    cpn = LLM.__new__(LLM)
    cpn._param = LLMParam()
    cpn._param.prompts = prompts or [{"role": "user", "content": "User query: {sys.query}"}]
    return cpn


@pytest.mark.p1
def test_sys_prompt_and_msg_replaces_trailing_user_instead_of_skipping():
    """验证 `测试 sys prompt 并且 msg replaces trailing user instead 的 skipping` 场景的行为与断言结果保持一致。"""
    cpn = _llm()
    msg, _ = cpn._sys_prompt_and_msg([{"role": "user", "content": ""}], {"sys.query": "test"})
    assert msg == [{"role": "user", "content": "User query: test"}]


@pytest.mark.p1
def test_sys_prompt_and_msg_keeps_consecutive_configured_prompts():
    """验证 `测试 sys prompt 并且 msg keeps consecutive 已配置 prompts` 场景的行为与断言结果保持一致。"""
    cpn = _llm(
        [
            {"role": "user", "content": "Context: {sys.query}"},
            {"role": "user", "content": "User query: {sys.query}"},
        ]
    )
    msg, _ = cpn._sys_prompt_and_msg([], {"sys.query": "test"})
    assert msg == [
        {"role": "user", "content": "Context: test"},
        {"role": "user", "content": "User query: test"},
    ]


@pytest.mark.p1
def test_validate_fitted_messages_requires_trailing_user():
    """验证 `测试 validate fitted messages requires trailing user` 场景的行为与断言结果保持一致。"""
    err = LLM.validate_fitted_messages(
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "still here"},
            {"role": "assistant", "content": "reply"},
        ]
    )
    assert err and "empty" in err.lower()


@pytest.mark.p1
def test_validate_fitted_messages_rejects_empty_user():
    """验证 `测试 validate fitted messages rejects empty user` 场景的行为与断言结果保持一致。"""
    err = LLM.validate_fitted_messages([{"role": "system", "content": "system"}, {"role": "user", "content": ""}])
    assert err and "empty" in err.lower()


@pytest.mark.p1
def test_fit_messages_uses_default_context_when_max_length_zero():
    """验证 `测试 fit messages 使用 默认 上下文 when max length zero` 场景的行为与断言结果保持一致。"""
    msg_fit, err = LLM.fit_messages(
        "s" * 845,
        [{"role": "user", "content": "User query: test"}],
        0,
    )
    assert err is None
    assert msg_fit[-1]["content"] == "User query: test"


@pytest.mark.p1
def test_gen_conf_includes_zero_temperature_when_enabled():
    """验证 `测试 gen conf includes zero temperature when enabled` 场景的行为与断言结果保持一致。"""
    param = LLMParam()
    param.temperature = 0
    param.temperatureEnabled = True

    assert param.gen_conf()["temperature"] == 0
