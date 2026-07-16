"""
模块说明：
    定义聊天与检索采样结果及统计汇总方法。

核心对象：
    包含采样数据结构、延迟属性和分位数统计函数。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

import math
from dataclasses import dataclass
from typing import Any, List, Optional


@dataclass
class ChatSample:
    """表示一次流式聊天采样的时间点、错误与响应文本。"""
    t0: float
    t1: Optional[float]
    t2: Optional[float]
    error: Optional[str] = None
    response_text: Optional[str] = None

    @property
    def first_token_latency(self) -> Optional[float]:
        """返回首个有效内容到达时的延迟。"""
        if self.t1 is None:
            return None
        return self.t1 - self.t0

    @property
    def total_latency(self) -> Optional[float]:
        """返回整个流式响应完成时的总延迟。"""
        if self.t2 is None:
            return None
        return self.t2 - self.t0


@dataclass
class RetrievalSample:
    """表示一次检索请求采样的时间点、错误与响应载荷。"""
    t0: float
    t1: Optional[float]
    error: Optional[str] = None
    response: Optional[Any] = None

    @property
    def latency(self) -> Optional[float]:
        """返回检索请求的总耗时。"""
        if self.t1 is None:
            return None
        return self.t1 - self.t0


def _percentile(sorted_values: List[float], p: float) -> Optional[float]:
    """按升序样本计算指定分位点的值。"""
    if not sorted_values:
        return None
    n = len(sorted_values)
    k = max(0, math.ceil((p / 100.0) * n) - 1)
    return sorted_values[k]


def summarize(values: List[float]) -> dict:
    """汇总样本数量、均值、最小值和常用分位数。"""
    if not values:
        return {
            "count": 0,
            "avg": None,
            "min": None,
            "p50": None,
            "p90": None,
            "p95": None,
        }
    sorted_vals = sorted(values)
    return {
        "count": len(values),
        "avg": sum(values) / len(values),
        "min": sorted_vals[0],
        "p50": _percentile(sorted_vals, 50),
        "p90": _percentile(sorted_vals, 90),
        "p95": _percentile(sorted_vals, 95),
    }
