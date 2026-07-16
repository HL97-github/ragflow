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
#

"""
================================================================================
日志工具占位（api 侧）
================================================================================

【这个文件是干什么的？】
  名字暗示这里会放日志相关封装。当前同样没有实现。

【在项目中的角色】
  - 真正初始化根日志的常见入口是 ``common.log_utils.init_root_logger``，
    由 `api/ragflow_server.py` 在启动时调用。

【几个初学者需要知道的概念】
  - 查「日志怎么打」请跟 `common.log_utils` 与 `logging.getLogger(__name__)` 的用法。
  - 本文件可作为日后 API 层日志辅助（如统一 request id）的落点。

【谁调用它？】
  - 当前空实现，业务不应依赖本文件。
================================================================================
"""
