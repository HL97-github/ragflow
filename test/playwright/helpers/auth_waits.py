"""
模块说明：
    提供登录完成后的页面状态等待逻辑。

核心对象：
    包含可被多个 Playwright 用例复用的页面交互、等待或诊断辅助函数。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

try:
    from test.playwright.helpers._next_apps_helpers import (
        RESULT_TIMEOUT_MS as DEFAULT_TIMEOUT_MS,
    )
except Exception:
    DEFAULT_TIMEOUT_MS = 15000


def wait_for_login_complete(page, timeout_ms: int | None = None) -> None:
    """等待页面离开登录页并写入认证令牌。"""
    if timeout_ms is None:
        timeout_ms = DEFAULT_TIMEOUT_MS
    wait_js = """
        () => {
          const path = window.location.pathname || '';
          if (path.includes('/login')) return false;
          const token = localStorage.getItem('Token');
          const auth = localStorage.getItem('Authorization');
          return Boolean((token && token.length) || (auth && auth.length));
        }
        """
    try:
        page.wait_for_function(wait_js, timeout=timeout_ms)
    except PlaywrightTimeoutError as exc:
        url = page.url
        testids = []
        try:
            testids = page.evaluate(
                """
                () => Array.from(document.querySelectorAll('[data-testid]'))
                  .map((el) => el.getAttribute('data-testid'))
                  .filter((val) => val && /auth/i.test(val))
                  .slice(0, 30)
                """
            )
        except Exception:
            testids = []
        raise AssertionError(f"Login did not complete within {timeout_ms}ms. url={url} auth_testids={testids}") from exc
