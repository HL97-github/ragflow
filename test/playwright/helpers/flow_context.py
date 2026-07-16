"""
模块说明：
    定义分步流程测试共享的上下文数据结构。

核心对象：
    包含可被多个 Playwright 用例复用的页面交互、等待或诊断辅助函数。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class FlowContext:
    """承载分步流程测试共享页面、状态与登录上下文。"""
    page: Any
    state: dict
    base_url: str
    login_url: str
    smoke_login_url: str | None = None
    active_auth_context: Any | None = None
    auth_click: Any | None = None
    seeded_user_credentials: Any | None = None
