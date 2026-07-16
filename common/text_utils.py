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
阿拉伯文本规范化工具
================================================================================

【这个文件是干什么的？】
  提供面向阿拉伯语文本的规范化函数，主要处理阿拉伯数字和 presentation forms。

【在项目中的角色】
  - 在文档解析、检索、文本比对前，把不同编码形式的阿拉伯文本统一起来。
  - 减少“看起来相同、编码却不同”导致的匹配偏差。

【几个初学者需要知道的概念】
  - Arabic-Indic digits 是阿拉伯语环境常见的数字字符，需要转成 ASCII 数字。
  - Unicode NFKC 规范化会把兼容字符折叠成更标准的表示。

【谁调用它？】
  - 需要做跨语言文本清洗、索引或匹配的文本处理链路。
================================================================================
"""

from __future__ import annotations

import re
import unicodedata


ARABIC_PRESENTATION_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")


def normalize_arabic_digits(text: str | None) -> str | None:
    """把阿拉伯数字字符统一转换为 ASCII 数字。"""
    if text is None or not isinstance(text, str):
        return text

    out = []
    for ch in text:
        code = ord(ch)
        if 0x0660 <= code <= 0x0669:
            out.append(chr(code - 0x0660 + 0x30))
        elif 0x06F0 <= code <= 0x06F9:
            out.append(chr(code - 0x06F0 + 0x30))
        else:
            out.append(ch)
    return "".join(out)


def normalize_arabic_presentation_forms(text: str | None) -> str | None:
    """若文本中包含阿拉伯 presentation forms，则规范化为标准文本。"""
    if text is None or not isinstance(text, str):
        return text
    if not ARABIC_PRESENTATION_FORMS_RE.search(text):
        return text
    return unicodedata.normalize("NFKC", text)
