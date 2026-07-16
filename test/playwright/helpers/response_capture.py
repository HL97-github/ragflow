"""
模块说明：
    提供网络响应捕获与 JSON 解析辅助函数。

核心对象：
    包含可被多个 Playwright 用例复用的页面交互、等待或诊断辅助函数。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

try:
    from test.playwright.helpers._auth_helpers import RESULT_TIMEOUT_MS as DEFAULT_TIMEOUT_MS
except Exception:
    # Fallback for standalone usage when helper constants are unavailable.
    DEFAULT_TIMEOUT_MS = 30_000


def capture_response(page, trigger, predicate, timeout_ms: int = DEFAULT_TIMEOUT_MS):
    """围绕触发动作捕获满足条件的网络响应。"""
    if hasattr(page, "expect_response"):
        with page.expect_response(predicate, timeout=timeout_ms) as response_info:
            trigger()
        return response_info.value
    if hasattr(page, "expect_event"):
        with page.expect_event("response", predicate=predicate, timeout=timeout_ms) as response_info:
            trigger()
        return response_info.value
    if hasattr(page, "wait_for_event"):
        trigger()
        return page.wait_for_event("response", predicate=predicate, timeout=timeout_ms)
    raise RuntimeError("Playwright Page lacks expect_response/expect_event/wait_for_event.")


def capture_response_json(page, trigger, predicate, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> dict:
    """捕获网络响应并解析其中的 JSON 数据。"""
    response = capture_response(page, trigger, predicate, timeout_ms)
    info: dict = {"__url__": response.url, "__status__": response.status}
    try:
        data = response.json()
        if isinstance(data, dict):
            info.update(data)
        else:
            info["__parse_error__"] = "non-dict response body"
    except Exception as exc:
        info["__parse_error__"] = str(exc)
    return info
