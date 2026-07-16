"""
【这个文件是干什么的？】
对底层分词器做项目内封装，并补充若干基础判定函数。

=====
【在项目中的角色】
它是 RAGFlow 文本标准化与分词能力的轻量适配层，让上层统一调用项目约定的 tokenizer 接口。

=====
【几个初学者需要知道的概念】
1. 分词器通常会同时处理大小写、繁简转换和词元切分。
2. 中文、数字、字母在检索阶段常常要走不同规则。
3. 最简单的切分函数也很重要，常用于兜底或调试。

=====
【谁调用它？】
`rag.nlp`、`rag.prompts`、检索与切块流程中的文本处理逻辑都会调用它。
"""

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

import infinity.rag_tokenizer


class RagTokenizer(infinity.rag_tokenizer.RagTokenizer):
    """
    做什么：
    - 封装 `RagTokenizer` 相关职责，并向外提供可复用的方法集合。

    关键参数：
    - 主要构造参数请结合 `__init__` 的 docstring 阅读。
    - 该类内部通常会保存模型配置、服务地址、缓存或运行时状态。

    返回：
    - 类定义本身不直接返回业务结果，通常通过实例方法向外提供能力。
    """
    def tokenize(self, line: str) -> str:
        """
        做什么：
        - 执行 `tokenize` 对应的文本处理或检索辅助逻辑。

        关键参数：
        - `line`：参数 `line`，供当前函数内部逻辑使用。 类型提示为 `str`。

        返回：
        - 返回 `str` 类型结果，具体内容由实现逻辑决定。
        """
        from common import settings  # moved from the top of the file to avoid circular import

        if settings.DOC_ENGINE_INFINITY:
            return line
        else:
            return super().tokenize(line)

    def fine_grained_tokenize(self, tks: str) -> str:
        """
        做什么：
        - 执行 `fine_grained_tokenize` 对应的文本处理或检索辅助逻辑。

        关键参数：
        - `tks`：参数 `tks`，供当前函数内部逻辑使用。 类型提示为 `str`。

        返回：
        - 返回 `str` 类型结果，具体内容由实现逻辑决定。
        """
        from common import settings  # moved from the top of the file to avoid circular import

        if settings.DOC_ENGINE_INFINITY:
            return tks
        else:
            return super().fine_grained_tokenize(tks)


def is_chinese(s):
    """
    做什么：
    - 判断 `is_chinese` 对应的条件是否成立。

    关键参数：
    - `s`：参数 `s`，供当前函数内部逻辑使用。

    返回：
    - 返回布尔值，用来表示条件是否满足。
    """
    return infinity.rag_tokenizer.is_chinese(s)


def is_number(s):
    """
    做什么：
    - 判断 `is_number` 对应的条件是否成立。

    关键参数：
    - `s`：参数 `s`，供当前函数内部逻辑使用。

    返回：
    - 返回布尔值，用来表示条件是否满足。
    """
    return infinity.rag_tokenizer.is_number(s)


def is_alphabet(s):
    """
    做什么：
    - 判断 `is_alphabet` 对应的条件是否成立。

    关键参数：
    - `s`：参数 `s`，供当前函数内部逻辑使用。

    返回：
    - 返回布尔值，用来表示条件是否满足。
    """
    return infinity.rag_tokenizer.is_alphabet(s)


def naive_qie(txt):
    """
    做什么：
    - 执行 `naive_qie` 对应的文本处理或检索辅助逻辑。

    关键参数：
    - `txt`：待处理的文本内容。

    返回：
    - 返回当前步骤产出的结果，具体结构以实现逻辑为准。
    """
    return infinity.rag_tokenizer.naive_qie(txt)


tokenizer = RagTokenizer()
tokenize = tokenizer.tokenize
fine_grained_tokenize = tokenizer.fine_grained_tokenize
tag = tokenizer.tag
freq = tokenizer.freq
tradi2simp = tokenizer._tradi2simp
strQ2B = tokenizer._strQ2B
