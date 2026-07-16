"""
模块说明：
    覆盖可选 SSO 入口展示与跳转行为的 Playwright 用例。

核心对象：
    包含分步操作函数与最终测试函数，用于覆盖认证相关交互流程。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

import re

import pytest

from test.playwright.helpers.flow_steps import flow_params, require


def step_01_open_login(flow_page, flow_state, login_url, active_auth_context, step, snap):
    """执行步骤：打开登录页。"""
    with step("open login page"):
        flow_page.goto(login_url, wait_until="domcontentloaded")
    flow_state["login_opened"] = True
    snap("open")


def step_02_initiate_sso(flow_page, flow_state, login_url, active_auth_context, step, snap):
    """执行步骤：触发单点登录入口。"""
    require(flow_state, "login_opened")
    page = flow_page
    form, _ = active_auth_context()
    sso_buttons = form.locator("button:has-text('Sign in with')")
    if sso_buttons.count() == 0:
        pytest.skip("No SSO providers rendered on the login page")

    with step("initiate SSO navigation"):
        clicked = False
        for handle in sso_buttons.element_handles():
            if handle.is_visible() and handle.is_enabled():
                handle.click()
                clicked = True
                break
        if not clicked:
            pytest.skip("SSO buttons were present but not interactable")

        page.wait_for_url(re.compile(r".*/api/v1/auth/login/"), timeout=5000)
    flow_state["sso_clicked"] = True
    snap("sso_clicked")


STEPS = [
    ("01_open_login", step_01_open_login),
    ("02_initiate_sso", step_02_initiate_sso),
]


@pytest.mark.p1
@pytest.mark.auth
@pytest.mark.parametrize("step_fn", flow_params(STEPS))
def test_sso_optional_flow(step_fn, flow_page, flow_state, login_url, active_auth_context, step, snap):
    """验证可选单点登录入口流程。"""
    step_fn(flow_page, flow_state, login_url, active_auth_context, step, snap)
