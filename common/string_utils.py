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
字符串清洗工具（空格整理、Markdown 代码块剥离）
================================================================================

【这个文件是干什么的？】
  提供一些轻量的字符串清洗函数，例如删除多余空格、去掉 Markdown 代码块包裹、判断内容是否为空。

【在项目中的角色】
  - 给提示词处理、文本格式化、模型输出后处理提供统一小工具。
  - 避免在各处重复写零散的正则表达式。

【几个初学者需要知道的概念】
  - 正则表达式适合做文本模式替换，但要尽量把用途写清楚，否则后面很难维护。
  - “冗余空格”并不等于“所有空格”，要保留真正有意义的单词间距。

【谁调用它？】
  - 需要清洗模型输出、用户输入、Markdown 片段的文本处理流程。
================================================================================
"""

import re


def remove_redundant_spaces(txt: str):
    """
    去掉标点附近多余的空格，同时尽量保留有意义的单词间距。

    主要做两步：
    1. 去掉左边界字符后的多余空格，例如 `( test` -> `(test`
    2. 去掉右边界字符前的多余空格，例如 `world !` -> `world!`
    """
    # 第一遍：去掉左边界字符后的空格。
    txt = re.sub(r"([^a-z0-9.,\)>]) +([^ ])", r"\1\2", txt, flags=re.IGNORECASE)

    # 第二遍：去掉右边界字符前的空格。
    return re.sub(r"([^ ]) +([^a-z0-9.,\(<])", r"\1\2", txt, flags=re.IGNORECASE)


def clean_markdown_block(text):
    """
    去掉文本首尾的 Markdown 代码块包裹。

    例如把：
    ```markdown
    hello
    ```
    清理成 `hello`。
    """
    # 去掉开头的 ```markdown 标签及其后可能跟随的空白。
    text = re.sub(r"^\s*```markdown\s*\n?", "", text)

    # 去掉结尾的 ``` 标签及其附近空白。
    text = re.sub(r"\n?\s*```\s*$", "", text)

    return text.strip()


def is_content_empty(content: str) -> bool:
    """判断内容是否为空或仅包含空白字符。"""
    return content is None or not str(content).strip()
