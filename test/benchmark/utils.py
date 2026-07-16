"""
模块说明：
    提供基准测试命令行复用的小型工具函数。

核心对象：
    包含标准错误输出、JSON 参数读取、CSV 拆分和唯一名生成。

阅读提示：
    建议结合 `test/benchmark/cli.py` 或对应调用方一起阅读完整链路。

注意事项：
    这里只补充学习性中文注释，不改变任何基准测试行为或输出格式。
"""

import json
import sys
import time
from pathlib import Path


def eprint(*args, **kwargs):
    """把信息输出到标准错误流。"""
    print(*args, file=sys.stderr, **kwargs)


def load_json_arg(value, name):
    """读取内联 JSON 字符串或 `@文件` 形式的参数值。"""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.startswith("@"):
        path = Path(value[1:])
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to read {name} from {path}: {exc}") from exc
    try:
        return json.loads(value)
    except Exception as exc:
        raise ValueError(f"Invalid JSON for {name}: {exc}") from exc


def split_csv(value):
    """把逗号分隔字符串拆分为去空白后的列表。"""
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",")]
        return [item for item in items if item]
    return [value]


def unique_name(prefix):
    """生成带时间戳的唯一名称。"""
    return f"{prefix}_{int(time.time() * 1000)}"
