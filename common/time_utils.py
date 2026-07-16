#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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

"""
================================================================================
时间处理工具（时间戳、日期字符串、ISO 时间互转）
================================================================================

【这个文件是干什么的？】
  提供当前时间戳获取、时间戳与日期字符串互转、ISO 8601 格式转换等常用函数。

【在项目中的角色】
  - 给日志、任务状态、数据库字段、接口返回等场景提供统一的时间格式化方式。
  - 避免各处手写时间转换逻辑，导致格式不一致。

【几个初学者需要知道的概念】
  - Unix 时间戳通常是从 1970-01-01 00:00:00 UTC 起累计的秒或毫秒数。
  - ISO 8601 是常见的跨系统时间字符串格式，例如 `2024-01-01T12:00:00Z`。
  - 微秒（microsecond）经常会让日志或展示不整齐，所以这里有“去微秒”的规范化函数。

【谁调用它？】
  - 需要生成时间戳、打印时间、比较时间间隔或解析外部时间字段的模块。
================================================================================
"""

import datetime
import logging
import time


def current_timestamp():
    """
    获取当前 Unix 时间戳（毫秒）。

    返回值是 13 位整数，适合前后端接口和数据库字段使用。
    """
    return int(time.time() * 1000)


def timestamp_to_date(timestamp, format_string="%Y-%m-%d %H:%M:%S"):
    """把毫秒级时间戳转换成格式化日期字符串。"""
    if timestamp is None or timestamp == "":
        timestamp = current_timestamp()
        logging.debug("timestamp_to_date received empty timestamp; using current_timestamp() fallback")
    timestamp = int(timestamp) / 1000
    time_array = time.localtime(timestamp)
    str_date = time.strftime(format_string, time_array)
    return str_date


def date_string_to_timestamp(time_str, format_string="%Y-%m-%d %H:%M:%S"):
    """把日期字符串转换成毫秒级时间戳。"""
    time_array = time.strptime(time_str, format_string)
    time_stamp = int(time.mktime(time_array) * 1000)
    return time_stamp


def datetime_format(date_time: datetime.datetime) -> datetime.datetime:
    """
    规范化 `datetime` 对象，去掉微秒部分。

    返回一个新的 `datetime`，只保留年、月、日、时、分、秒。
    """
    return datetime.datetime(date_time.year, date_time.month, date_time.day, date_time.hour, date_time.minute, date_time.second)


def get_format_time() -> datetime.datetime:
    """获取当前时间，并去掉微秒部分。"""
    return datetime_format(datetime.datetime.now())


def delta_seconds(date_string: str):
    """计算给定日期字符串距离当前时刻已经过去了多少秒。"""
    dt = datetime.datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S")
    return (datetime.datetime.now() - dt).total_seconds()


def format_iso_8601_to_ymd_hms(time_str: str) -> str:
    """把 ISO 8601 时间字符串转成 `YYYY-MM-DD HH:MM:SS` 形式。"""
    from dateutil import parser

    try:
        dt = parser.isoparse(time_str)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        logging.error(str(e))
        return time_str
