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
查询基类工具（你可以把它理解成“查询构造器的公共底座”）
================================================================================

【这个文件是干什么的？】
  定义抽象基类 `QueryBase`，并提供若干查询文本清洗、语言粗判、特殊字符转义的静态工具。

【在项目中的角色】
  - 不同检索引擎或查询构造器可以继承它，复用相同的文本预处理逻辑。
  - 让“问题字符串如何被清洗后再送入搜索系统”这类规则集中在一起。

【几个初学者需要知道的概念】
  - 抽象基类（ABC）用于约束子类必须实现某些方法。
  - Lucene / Infinity 一类查询语法里，某些字符有特殊含义，不能直接裸传。
  - 中英文混排文本常需要先补空格、去口语停用词，才能提高检索质量。

【谁调用它？】
  - 需要构造搜索查询对象的下游检索组件或查询解析器。
================================================================================
"""

import re
from abc import ABC, abstractmethod


class QueryBase(ABC):
    """查询构造器基类，封装公共文本预处理能力。"""

    @staticmethod
    def is_chinese(line):
        """粗略判断一行文本是否更偏中文表达。"""
        arr = re.split(r"[ \t]+", line)
        if len(arr) <= 3:
            return True
        e = 0
        for t in arr:
            if not re.match(r"[a-zA-Z]+$", t):
                e += 1
        return e * 1.0 / len(arr) >= 0.7

    @staticmethod
    def sub_special_char(line):
        """
        转义查询语法中的特殊字符。

        这里会先去掉单引号，避免 Infinity 的词法分析器把它误判成字符串定界符，
        再转义其余 Infinity / Lucene 特殊字符。
        """
        return re.sub(r"([:\{\}/\[\]\-\*\?\"\(\)\|\+~\^])", r"\\\1", line.replace("'", "")).strip()

    @staticmethod
    def rmWWW(txt):
        """去掉常见中英文口语疑问词，让查询更聚焦到核心实体。"""
        patts = [
            (
                r"是*(怎么办|什么样的|哪家|一下|那家|请问|啥样|咋样了|什么时候|何时|何地|何人|是否|是不是|多少|哪里|怎么|哪儿|怎么样|如何|哪些|是啥|啥是|啊|吗|呢|吧|咋|什么|有没有|呀|谁|哪位|哪个)是*",
                "",
            ),
            (r"(^| )(what|who|how|which|where|why)('re|'s)? ", " "),
            (
                r"(^| )('s|'re|is|are|were|was|do|does|did|don't|doesn't|didn't|has|have|be|there|you|me|your|my|mine|just|please|may|i|should|would|wouldn't|will|won't|done|go|for|with|so|the|a|an|by|i'm|it's|he's|she's|they|they're|you're|as|by|on|in|at|up|out|down|of|to|or|and|if) ",
                " ",
            ),
        ]
        otxt = txt
        for r, p in patts:
            txt = re.sub(r, p, txt, flags=re.IGNORECASE)
        if not txt:
            txt = otxt
        return txt

    @staticmethod
    def add_space_between_eng_zh(txt):
        """给中英文混排文本补空格，减少分词或匹配时的粘连问题。"""
        # 英文 / 英文+数字 后面接中文。
        txt = re.sub(r"([A-Za-z]+[0-9]+)([\u4e00-\u9fa5]+)", r"\1 \2", txt)
        txt = re.sub(r"([A-Za-z])([\u4e00-\u9fa5]+)", r"\1 \2", txt)
        # 中文后面接英文 / 英文+数字。
        txt = re.sub(r"([\u4e00-\u9fa5]+)([A-Za-z]+[0-9]+)", r"\1 \2", txt)
        txt = re.sub(r"([\u4e00-\u9fa5]+)([A-Za-z])", r"\1 \2", txt)
        return txt

    @abstractmethod
    def question(self, text, tbl, min_match):
        """根据输入文本、表结构和最小匹配要求，返回具体的查询对象。"""
        raise NotImplementedError("Not implemented")
