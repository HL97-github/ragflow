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
字符串 Base64 编码小工具
================================================================================

【这个文件是干什么的？】
  把普通 UTF-8 字符串编码成 Base64 字符串。例如注册/改密时，有的流程会先
  对明文密码做 Base64，再去做哈希（具体业务见 UserService / CLI 命令）。

【在项目中的角色】
  - 属于 `api/common/` 公共小工具：无数据库、无 HTTP，只做数据变换。

【几个初学者需要知道的概念】
  - Base64：用 64 种可打印字符表示任意二进制；常用于「把二进制塞进 JSON/文本」。
  - `b64encode` 返回的是 bytes；若业务要存字符串，需再 `.decode('utf-8')`。
  - 编码顺序：先 `str.encode('utf-8')` 得到字节，再 Base64，再解回 str。

【谁调用它？】
  - 需要「字符串 ↔ Base64 字符串」的 API/服务代码；不要和 pickle 序列化用的
    `api/utils/configs.py` 搞混——那个会先 pickle 再 Base64。
================================================================================
"""

import base64


def encode_to_base64(input_string):
    """
    将普通字符串编码为 Base64 文本。

    参数:
        input_string: 原始 Unicode 字符串（会先按 utf-8 编码成字节）。
    返回:
        Base64 编码后的 str（不是 bytes）。
    """
    # b64encode 需要 bytes；最后再 decode 成便于 JSON/DB 存储的 str
    base64_encoded = base64.b64encode(input_string.encode('utf-8'))
    return base64_encoded.decode('utf-8')
