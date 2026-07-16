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
功能概述：
    提供一个最小测试用例，用于输出当前测试使用的邮箱账号。

主要内容：
    通过 pytest fixture 获取邮箱值，并将其打印到标准输出，便于调试测试环境。

使用方式：
    运行对应测试后，可在测试日志中查看实际使用的邮箱地址。

注意事项：
    本文件主要用于环境确认，不包含业务断言。
"""


def test_get_email(get_email):
    """打印当前测试会话使用的邮箱地址。"""
    print("\nEmail account:", flush=True)
    print(f"{get_email}\n", flush=True)
