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
================================================================================
日志初始化工具（根日志器、分包级别、异常打印）
================================================================================

【这个文件是干什么的？】
  负责初始化根日志器、配置日志文件轮转、动态设置包级日志级别，并提供异常打印辅助函数。

【在项目中的角色】
  - 启动阶段统一配置日志输出到文件和标准输出。
  - 让不同第三方包或内部包可以按环境变量单独设置日志级别。

【几个初学者需要知道的概念】
  - root logger 是 Python logging 的根日志器，很多模块默认都会往它上面打日志。
  - `RotatingFileHandler` 会在日志文件达到指定大小后自动轮转。
  - 日志级别既可以全局控制，也可以对单个包单独控制。

【谁调用它？】
  - 服务启动脚本、后台任务进程，以及需要动态调日志级别的运维接口或调试逻辑。
================================================================================
"""

import logging
import os
import os.path
from logging.handlers import RotatingFileHandler

from common.file_utils import get_project_base_directory

initialized_root_logger = False
pkg_levels = {}  # 记录每个包的日志级别，允许运行时修改。


def init_root_logger(logfile_basename: str, log_format: str = "%(asctime)-15s %(levelname)-8s %(process)d %(message)s"):
    """初始化根日志器，并配置文件输出、控制台输出和包级日志级别。"""
    global initialized_root_logger, pkg_levels
    if initialized_root_logger:
        return
    initialized_root_logger = True

    logger = logging.getLogger()
    logger.handlers.clear()
    log_path = os.path.abspath(os.path.join(get_project_base_directory(), "logs", f"{logfile_basename}.log"))

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    formatter = logging.Formatter(log_format)

    handler1 = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5)
    handler1.setFormatter(formatter)
    logger.addHandler(handler1)

    handler2 = logging.StreamHandler()
    handler2.setFormatter(formatter)
    logger.addHandler(handler2)

    logging.captureWarnings(True)

    LOG_LEVELS = os.environ.get("LOG_LEVELS", "")
    for pkg_name_level in LOG_LEVELS.split(","):
        terms = pkg_name_level.split("=")
        if len(terms) != 2:
            continue
        pkg_name, pkg_level = terms[0], terms[1]
        pkg_name = pkg_name.strip()
        pkg_level = logging.getLevelName(pkg_level.strip().upper())
        if not isinstance(pkg_level, int):
            pkg_level = logging.INFO
        pkg_levels[pkg_name] = logging.getLevelName(pkg_level)

    # 对噪声较大的第三方包给出默认日志级别。
    for pkg_name in ["peewee", "pdfminer"]:
        if pkg_name not in pkg_levels:
            pkg_levels[pkg_name] = logging.getLevelName(logging.WARNING)
    if "root" not in pkg_levels:
        pkg_levels["root"] = logging.getLevelName(logging.INFO)

    for pkg_name, pkg_level in pkg_levels.items():
        pkg_logger = logging.getLogger(pkg_name)
        pkg_logger.setLevel(pkg_level)

    msg = f"{logfile_basename} log path: {log_path}, log levels: {pkg_levels}"
    logger.info(msg)


def set_log_level(pkg_name: str, level: str) -> bool:
    """运行时设置某个包的日志级别；成功返回 `True`。"""
    global pkg_levels
    level_value = logging.getLevelName(level.strip().upper())
    if not isinstance(level_value, int):
        return False
    pkg_levels[pkg_name] = logging.getLevelName(level_value)
    pkg_logger = logging.getLogger(pkg_name)
    pkg_logger.setLevel(level_value)
    return True


def get_log_levels() -> dict:
    """返回当前所有已配置包的日志级别快照。"""
    global pkg_levels
    return dict(pkg_levels)


def log_exception(e, *args):
    """
    统一记录异常及附带对象信息，然后重新抛出。

    如果附带参数里带有 `.text` 字段，会优先把它打印出来，方便查看远端响应体。
    """
    logging.exception(e)
    for a in args:
        try:
            text = getattr(a, "text")
        except Exception:
            text = None
        if text is not None:
            logging.error(text)
            raise Exception(text)
        logging.error(str(a))
    raise e
