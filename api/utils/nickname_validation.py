#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
昵称校验工具
================================================================================

【这个文件是干什么的？】
这个模块负责校验用户昵称/显示名是否合法，
包括长度限制、空值检查和允许字符范围检查。

【在项目中的角色】
它是用户资料相关接口会复用的一个小型校验工具，
把昵称规则集中在一起，避免前后端或不同接口出现不一致。

【几个初学者需要知道的概念】
1. 正则表达式会限制昵称只能包含字母、数字、空格以及少量安全符号。
2. 返回值不是抛异常，而是 `(错误消息, 错误码)` 这种接口友好的形式。
3. 这里特意和前端的 `NICKNAME_PATTERN` 保持一致，避免前端通过、后端拒绝的情况。

【谁调用它？】
通常由用户信息更新接口、注册资料校验逻辑等上层 API 代码调用。
================================================================================
"""

import logging
import re

from api.constants import NICKNAME_MAX_LENGTH
from common.constants import RetCode

# 与前端 `NICKNAME_PATTERN` 保持一致：允许字母、数字、空格以及 . _ ' -
_NICKNAME_PATTERN = re.compile(r"^[\w ._'-]+$", re.UNICODE)


def _reject_nickname(message: str) -> tuple[str, int]:
    """记录昵称校验失败日志，并返回统一的错误结构。"""
    logging.warning("Nickname validation failed: %s", message)
    return message, RetCode.ARGUMENT_ERROR


def validate_nickname(nickname: str | None) -> tuple[str | None, int | None]:
    """校验用户昵称/显示名是否合法。

    返回值：
    - 校验失败时返回 ``(错误消息, 错误码)``
    - 校验通过时返回 ``(None, None)``
    """
    if not isinstance(nickname, (str, type(None))):
        return _reject_nickname("Nickname must be a string.")
    if nickname is None:
        return _reject_nickname("Nickname is required.")

    nickname = nickname.strip()
    if not nickname:
        return _reject_nickname("Nickname cannot be empty.")
    if len(nickname) > NICKNAME_MAX_LENGTH:
        return _reject_nickname(f"Nickname must be at most {NICKNAME_MAX_LENGTH} characters.")
    if not _NICKNAME_PATTERN.fullmatch(nickname):
        return _reject_nickname("Nickname contains invalid characters.")
    return None, None
