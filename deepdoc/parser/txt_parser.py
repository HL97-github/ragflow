#
#  Copyright 2025 The InfiniFlow Authors. 保留所有权利。
#
#  本文件遵循 Apache License 2.0（以下简称“许可证”）。
#  除非遵守该许可证，否则你不得使用本文件。
#  你可以在下列地址获取许可证副本：
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  除非适用法律要求或书面同意，否则本软件
#  按“原样”基础分发，不附带任何保证，
#  无论明示还是默示，均不提供任何形式的担保或条件。
#  关于权限与限制的具体条款，请参见许可证正文。
#  本文件受该许可证约束。
#

"""
【这个文件是干什么的？】
这个文件实现纯文本解析器，负责读取 TXT 或其他可直接解码的文本内容，
并按照分隔符与 token 数量切成适合下游处理的小块。
=====
【在项目中的角色】
它是 DeepDOC 中最轻量的解析器之一，主要服务于已经接近纯文本形态的输入。
=====
【几个初学者需要知道的概念】
1. delimiter：控制切分边界的字符或模式。
2. token budget：单个文本块允许的近似长度上限。
3. parser_txt：解析器的核心逻辑，既可被文件调用，也可被纯文本直接调用。
=====
【谁调用它？】
纯文本解析流程、其他把内容先转成字符串的模块，以及知识库入库预处理都会调用这里。
"""

import re

from deepdoc.parser.utils import get_text
from common.token_utils import num_tokens_from_string


class RAGFlowTxtParser:
    """
    做什么：纯文本解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __call__(self, fnm, binary=None, chunk_token_num=128, delimiter="\n!?;。；！？"):
        """
        做什么：读取文件内容并按分隔符切分成文本块。
        关键参数：重点关注 `fnm`、`binary`、`chunk_token_num`、`delimiter`。
        返回：解析或处理后的结果对象。
        """
        txt = get_text(fnm, binary)
        return self.parser_txt(txt, chunk_token_num, delimiter)

    @classmethod
    def parser_txt(cls, txt, chunk_token_num=128, delimiter="\n!?;。；！？"):
        """
        做什么：直接对字符串执行分块逻辑。
        关键参数：重点关注 `txt`、`chunk_token_num`、`delimiter`。
        返回：解析或处理后的结果对象。
        """
        if not isinstance(txt, str):
            raise TypeError("txt type should be str!")
        cks = [""]
        tk_nums = [0]
        delimiter = delimiter.encode("utf-8").decode("unicode_escape").encode("latin1").decode("utf-8")

        def add_chunk(t):
            """
            做什么：执行 `add_chunk` 对应的内部处理逻辑。
            关键参数：重点关注 `t`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            nonlocal cks, tk_nums, delimiter
            tnum = num_tokens_from_string(t)
            if tk_nums[-1] > chunk_token_num:
                cks.append(t)
                tk_nums.append(tnum)
            else:
                if cks[-1]:
                    cks[-1] += "\n" + t
                else:
                    cks[-1] += t
                tk_nums[-1] += tnum

        dels = []
        s = 0
        for m in re.finditer(r"`([^`]+)`", delimiter, re.I):
            f, t = m.span()
            dels.append(m.group(1))
            dels.extend(list(delimiter[s:f]))
            s = t
        if s < len(delimiter):
            dels.extend(list(delimiter[s:]))
        dels = [re.escape(d) for d in dels if d]
        dels = [d for d in dels if d]
        dels = "|".join(dels)
        secs = re.split(r"(%s)" % dels, txt)
        for sec in secs:
            if re.match(f"^{dels}$", sec):
                continue
            add_chunk(sec)

        return [[c, ""] for c in cks]
