"""
模块说明：
    提供按环境变量开关输出调试信息的辅助函数。

核心对象：
    包含可被多个 Playwright 用例复用的页面交互、等待或诊断辅助函数。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

from test.playwright.helpers.env_utils import env_bool


def debug(msg: str) -> None:
    """在开启调试开关时输出辅助日志。"""
    if env_bool("PW_DEBUG_DUMP"):
        print(msg, flush=True)
