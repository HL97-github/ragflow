"""
模块说明：
    负责把基准测试统计结果整理为可读报告文本。

核心对象：
    包含时延格式化函数以及聊天、检索报告渲染逻辑。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

from typing import Dict, List, Optional


def _fmt_seconds(value: Optional[float]) -> str:
    """把秒级耗时格式化为固定小数文本。"""
    if value is None:
        return "n/a"
    return f"{value:.4f}s"


def _fmt_ms(value: Optional[float]) -> str:
    """把秒级耗时转换并格式化为毫秒文本。"""
    if value is None:
        return "n/a"
    return f"{value * 1000.0:.2f}ms"


def _fmt_qps(qps: Optional[float]) -> str:
    """把吞吐量格式化为每秒请求数文本。"""
    if qps is None or qps <= 0:
        return "n/a"
    return f"{qps:.2f}"


def _calc_qps(total_duration_s: Optional[float], total_requests: int) -> Optional[float]:
    """根据总耗时与请求数计算吞吐量。"""
    if total_duration_s is None or total_duration_s <= 0:
        return None
    return total_requests / total_duration_s


def render_report(lines: List[str]) -> str:
    """按行拼接最终报告文本。"""
    return "\n".join(lines).strip() + "\n"


def chat_report(
    *,
    interface: str,
    concurrency: int,
    total_duration_s: Optional[float],
    iterations: int,
    success: int,
    failure: int,
    model: str,
    total_stats: Dict[str, Optional[float]],
    first_token_stats: Dict[str, Optional[float]],
    errors: List[str],
    created: Dict[str, str],
) -> str:
    """生成聊天基准测试的人类可读报告。"""
    lines = [
        f"Interface: {interface}",
        f"Concurrency: {concurrency}",
        f"Iterations: {iterations}",
        f"Success: {success}",
        f"Failure: {failure}",
        f"Model: {model}",
    ]
    for key, value in created.items():
        lines.append(f"{key}: {value}")
    lines.extend(
        [
            "Latency (total): "
            f"avg={_fmt_ms(total_stats['avg'])}, min={_fmt_ms(total_stats['min'])}, "
            f"p50={_fmt_ms(total_stats['p50'])}, p90={_fmt_ms(total_stats['p90'])}, p95={_fmt_ms(total_stats['p95'])}",
            "Latency (first token): "
            f"avg={_fmt_ms(first_token_stats['avg'])}, min={_fmt_ms(first_token_stats['min'])}, "
            f"p50={_fmt_ms(first_token_stats['p50'])}, p90={_fmt_ms(first_token_stats['p90'])}, p95={_fmt_ms(first_token_stats['p95'])}",
            f"Total Duration: {_fmt_seconds(total_duration_s)}",
            f"QPS (requests / total duration): {_fmt_qps(_calc_qps(total_duration_s, iterations))}",
        ]
    )
    if errors:
        lines.append("Errors: " + "; ".join(errors[:5]))
    return render_report(lines)


def retrieval_report(
    *,
    interface: str,
    concurrency: int,
    total_duration_s: Optional[float],
    iterations: int,
    success: int,
    failure: int,
    stats: Dict[str, Optional[float]],
    errors: List[str],
    created: Dict[str, str],
) -> str:
    """生成检索基准测试的人类可读报告。"""
    lines = [
        f"Interface: {interface}",
        f"Concurrency: {concurrency}",
        f"Iterations: {iterations}",
        f"Success: {success}",
        f"Failure: {failure}",
    ]
    for key, value in created.items():
        lines.append(f"{key}: {value}")
    lines.extend(
        [
            f"Latency: avg={_fmt_ms(stats['avg'])}, min={_fmt_ms(stats['min'])}, p50={_fmt_ms(stats['p50'])}, p90={_fmt_ms(stats['p90'])}, p95={_fmt_ms(stats['p95'])}",
            f"Total Duration: {_fmt_seconds(total_duration_s)}",
            f"QPS (requests / total duration): {_fmt_qps(_calc_qps(total_duration_s, iterations))}",
        ]
    )
    if errors:
        lines.append("Errors: " + "; ".join(errors[:5]))
    return render_report(lines)
