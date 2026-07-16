"""
模块说明：
    集中维护认证页面中稳定的测试选择器常量。

核心对象：
    只包含认证表单、输入框、切换按钮与状态标记对应的选择器常量。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

AUTH_FORM = "form[data-testid='auth-form']"
AUTH_ACTIVE_FORM = "form[data-testid='auth-form'][data-active='true']"

EMAIL_INPUT = "input[data-testid='auth-email'], [data-testid='auth-email'] input"
PASSWORD_INPUT = "input[data-testid='auth-password'], [data-testid='auth-password'] input"
NICKNAME_INPUT = "input[data-testid='auth-nickname'], [data-testid='auth-nickname'] input"

SUBMIT_BUTTON = "button[data-testid='auth-submit'], [data-testid='auth-submit'] button, [data-testid='auth-submit']"

REGISTER_TAB = "[data-testid='auth-toggle-register']"
LOGIN_TAB = "[data-testid='auth-toggle-login']"
AUTH_STATUS = "[data-testid='auth-status']"
