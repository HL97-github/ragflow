"""
模块说明：
    覆盖认证表单必填校验提示的 Playwright 用例。

核心对象：
    包含分步操作函数与最终测试函数，用于覆盖认证相关交互流程。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

import pytest
from playwright.sync_api import expect

from test.playwright.helpers.auth_selectors import EMAIL_INPUT, SUBMIT_BUTTON
from test.playwright.helpers.flow_steps import flow_params, require


def step_01_open_login(flow_page, flow_state, login_url, active_auth_context, step, snap, auth_click):
    """执行步骤：打开登录页。"""
    page = flow_page
    with step("open login page"):
        page.goto(login_url, wait_until="domcontentloaded")
    flow_state["login_opened"] = True
    snap("open")


def step_02_submit_empty(flow_page, flow_state, login_url, active_auth_context, step, snap, auth_click):
    """执行步骤：提交空表单。"""
    require(flow_state, "login_opened")
    form, _ = active_auth_context()
    expect(form.locator(EMAIL_INPUT)).to_have_count(1)

    with step("submit empty login form"):
        submit_button = form.locator(SUBMIT_BUTTON)
        expect(submit_button).to_have_count(1)
        auth_click(submit_button, "submit_validation")
    flow_state["submitted_empty"] = True
    snap("submitted_empty")


def step_03_assert_validation(flow_page, flow_state, login_url, active_auth_context, step, snap, auth_click):
    """执行步骤：断言校验提示出现。"""
    require(flow_state, "login_opened", "submitted_empty")
    form, _ = active_auth_context()
    invalid_inputs = form.locator("input[aria-invalid='true']")
    error_messages = form.locator("p[id$='-form-item-message']")

    try:
        expect(invalid_inputs).not_to_have_count(0, timeout=2000)
        snap("validation_visible")
        return
    except AssertionError:
        pass

    try:
        expect(error_messages).not_to_have_count(0, timeout=1000)
        snap("validation_visible")
        return
    except AssertionError:
        pass

    raise AssertionError("No validation feedback detected after submitting an empty login form. Expected aria-invalid inputs or visible error containers. See artifacts for DOM evidence.")


STEPS = [
    ("01_open_login", step_01_open_login),
    ("02_submit_empty", step_02_submit_empty),
    ("03_assert_validation", step_03_assert_validation),
]


@pytest.mark.p1
@pytest.mark.auth
@pytest.mark.parametrize("step_fn", flow_params(STEPS))
def test_validation_presence_flow(step_fn, flow_page, flow_state, login_url, active_auth_context, step, snap, auth_click):
    """验证校验提示存在性。"""
    step_fn(flow_page, flow_state, login_url, active_auth_context, step, snap, auth_click)
