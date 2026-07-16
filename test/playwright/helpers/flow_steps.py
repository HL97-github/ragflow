"""
模块说明：
    提供分步流程测试的参数展开与状态校验辅助函数。

核心对象：
    包含可被多个 Playwright 用例复用的页面交互、等待或诊断辅助函数。

阅读提示：
    建议结合共享夹具、helper 模块与页面 testid 一起阅读交互步骤。

注意事项：
    这里只补充学习性中文注释，不修改任何选择器、等待条件或断言逻辑。
"""

from __future__ import annotations

from typing import Callable, Sequence

import pytest

StepFn = Callable[..., None]
Steps = Sequence[tuple[str, StepFn]]


def flow_params(steps: Steps):
    """把步骤列表转换为 `pytest.mark.parametrize` 参数。"""
    return [pytest.param(step_fn, id=step_id) for step_id, step_fn in steps]


def require(flow_state: dict, *keys: str) -> None:
    """断言流程状态中已经写入指定键。"""
    missing = [key for key in keys if not flow_state.get(key)]
    if missing:
        pytest.skip(f"Missing prerequisite: {', '.join(missing)}")
