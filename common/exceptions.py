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

"""
================================================================================
通用异常定义（你可以把它理解成“common 层统一抛出的错误类型”）
================================================================================

【这个文件是干什么的？】
  集中定义 `common/` 层常用的自定义异常类，避免各模块随手抛字符串或杂乱的内置异常。

【在项目中的角色】
  - 为任务取消、参数错误、资源不存在、模型调用失败等场景提供更明确的异常语义。
  - 上层调用方可按异常类型做针对性的捕获、重试或错误翻译。

【几个初学者需要知道的概念】
  - 自定义异常本质上是继承 `Exception` 的类。
  - “异常类型”比“异常消息字符串”更适合做程序分支判断。

【谁调用它？】
  - `common/`、`rag/`、`api/` 等需要表达明确错误语义的模块。
================================================================================
"""


class TaskCanceledException(Exception):
    """表示任务被主动取消。"""

    def __init__(self, msg):
        self.msg = msg


class ArgumentException(Exception):
    """表示输入参数不合法。"""

    def __init__(self, msg):
        self.msg = msg


class NotFoundException(Exception):
    """表示目标资源不存在。"""

    def __init__(self, msg):
        self.msg = msg


class ModelException(Exception):
    """表示模型调用失败，并可携带“是否可重试”标记。"""

    def __init__(self, msg, retryable=False):
        super().__init__(msg)
        self.msg = msg
        self.retryable = retryable
