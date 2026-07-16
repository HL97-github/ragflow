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
字节 / 字符串转换 与 128 位哈希
================================================================================

【这个文件是干什么的？】
  提供最基础的字符串↔字节转换，以及用 xxhash 算 128 位十六进制摘要。
  很多地方序列化、缓存键、内容去重会用到这些小函数。

【在项目中的角色】
  - 被 configs.py、json_encode.py 等工具模块复用，避免各处手写 encode/decode。

【几个初学者需要知道的概念】
  - str 与 bytes：文本 vs 二进制；网络/文件 IO、加密库多用 bytes。
  - xxhash：极快的非密码学哈希；hash128 输出 32 个十六进制字符（128 bit）。
  - 非密码学哈希不适合做密码存储（密码请用专门的慢哈希，如 werkzeug 的 generate_password_hash）。

【谁调用它？】
  - API 工具层其他模块；业务代码也可直接 import。
================================================================================
"""
import xxhash


def string_to_bytes(string):
    """若已是 bytes 则原样返回，否则按 utf-8 encode。"""
    return string if isinstance(
        string, bytes) else string.encode(encoding="utf-8")


def bytes_to_string(byte):
    """把 bytes 按 utf-8 解码为 str。"""
    return byte.decode(encoding="utf-8")


# 128 bit = 32 character
def hash128(data: str) -> str:
    """计算字符串的 xxHash128，返回 32 位十六进制摘要。"""
    return xxhash.xxh128(data).hexdigest()
