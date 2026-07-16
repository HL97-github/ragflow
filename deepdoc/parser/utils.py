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
这个文件提供解析器通用辅助函数，例如读取文本文件内容、提取 PDF 目录书签等。
=====
【在项目中的角色】
它是 `deepdoc.parser` 内部的轻量工具模块，给多个解析器提供可复用的小能力，
避免把这些辅助逻辑重复散落到各个主解析器文件里。
=====
【几个初学者需要知道的概念】
1. codec detection：根据二进制内容猜测文本编码。
2. PDF outline：PDF 里的目录/书签结构，常用于章节定位。
3. BytesIO：把二进制内容包装成类文件对象，便于第三方库读取。
=====
【谁调用它？】
TXT、PDF 等解析器会直接调用这里的工具函数。
"""

from io import BytesIO

from pypdf import PdfReader as pdf2_read

from rag.nlp import find_codec


def get_text(fnm: str, binary=None) -> str:
    """
    做什么：读取文本文件或二进制内容，并返回字符串。
    关键参数：重点关注 `fnm`、`binary`。
    返回：提取、转换或整理后的结果。
    """
    txt = ""
    if binary is not None:
        encoding = find_codec(binary)
        txt = binary.decode(encoding, errors="ignore")
    else:
        with open(fnm, "r") as f:
            while True:
                line = f.readline()
                if not line:
                    break
                txt += line
    return txt


def extract_pdf_outlines(source):
    """
    做什么：提取 PDF 目录书签信息。
    关键参数：重点关注 `source`。
    返回：提取、转换或整理后的结果。
    """
    try:
        with pdf2_read(source if isinstance(source, str) else BytesIO(source)) as pdf:
            outlines = []

            def dfs(nodes, depth):
                """
                做什么：递归遍历 PDF 书签树，并把标题、层级和页码收集到结果列表。
                关键参数：重点关注 `nodes`、`depth`。
                返回：无，结果直接写入外层 `outlines`。
                """
                for node in nodes:
                    if isinstance(node, list):
                        dfs(node, depth + 1)
                    else:
                        outlines.append((node["/Title"], depth, pdf.get_destination_page_number(node) + 1))

            dfs(pdf.outline, 0)
            return outlines
    except Exception:
        return []
