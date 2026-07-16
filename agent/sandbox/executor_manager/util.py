#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
【这个文件是干什么的？】
这个文件提供 executor_manager 会反复用到的小工具函数，主要负责解析布尔型环境变量、校验内存限制字符串，以及在字符串和秒数之间转换超时配置。

【在项目中的角色】
它是配置层和容器层都会依赖的基础工具模块，帮助其他模块把环境变量里的文本配置转换成程序能直接使用的值。

【几个初学者需要知道的概念】
1. 环境变量：服务启动时从操作系统读取的配置字符串，通常都需要手动解析。
2. Docker 内存限制：像 `256m`、`1g` 这样的字符串，表示容器最大可用内存。
3. 超时配置：这里支持 `90s`、`2m`、`1m30s` 这类更适合人阅读的写法。
4. 工具函数：不持有状态，只做单一的小转换逻辑，方便复用。

【谁调用它？】
`core.config` 会用它解析全局超时，`core.container` 会用它判断布尔开关和内存限制是否合法，其他模块也可以按需复用这些函数。
"""
import os
import re


def is_enabled(value: str) -> bool:
    """判断 `enabled` 是否满足条件。"""
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def env_setting_enabled(env_key: str, default: str = "false") -> bool:
    """处理 `env_setting_enabled` 相关逻辑。"""
    value = os.getenv(env_key, default)
    return is_enabled(value)


def is_valid_memory_limit(mem: str | None) -> bool:
    """
    判断输入字符串是否是合法的 Docker 内存限制，例如 `256m` 或 `1g`。
    允许的单位只有 `b`、`k`、`m`、`g`，并且数值必须是正整数。
    """
    if not mem or not isinstance(mem, str):
        return False

    mem = mem.strip().lower()

    return re.fullmatch(r"[1-9]\d*(b|k|m|g)", mem) is not None


def parse_timeout_duration(timeout: str | None, default_seconds: int = 10) -> int:
    """
    把 `90s`、`2m`、`1m30s` 这样的字符串解析成总秒数。
    只支持分钟 `m` 和秒 `s`，如果格式不合法，就回退到默认值。
    例如：`1m30s` 会被解析成 `90`。
    """
    if not timeout or not isinstance(timeout, str):
        return default_seconds

    timeout = timeout.strip().lower()

    pattern = r"^(?:(\d+)m)?(?:(\d+)s)?$"
    match = re.fullmatch(pattern, timeout)
    if not match:
        return default_seconds

    minutes = int(match.group(1)) if match.group(1) else 0
    seconds = int(match.group(2)) if match.group(2) else 0
    total = minutes * 60 + seconds

    return total if total > 0 else default_seconds


def format_timeout_duration(seconds: int) -> str:
    """
    把秒数格式化回更适合阅读的字符串，例如 `90` 会变成 `1m30s`。
    这样日志里展示的超时配置会比纯数字更直观。
    """
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if sec == 0:
        return f"{minutes}m"
    return f"{minutes}m{sec}s"
