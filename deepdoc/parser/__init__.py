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
DeepDOC 解析器聚合入口。它把不同格式文档的解析器统一导出，
让外部代码可以通过一个稳定入口拿到 PDF、DOCX、Excel、HTML、Markdown、JSON、TXT、PPT、EPUB 等解析能力。
=====
【在项目中的角色】
这是 `deepdoc.parser` 子包的门面模块。
它不负责真正的解析算法，而是负责整理和暴露主解析器类型，降低上层调用方的导入复杂度。
=====
【几个初学者需要知道的概念】
1. 解析器聚合：把多个子模块中的类集中导出。
2. 别名导出：例如把 `RAGFlowPdfParser` 暴露成更短的 `PdfParser`。
3. 主解析器文件：真正的实现主要分布在 `pdf_parser.py`、`docx_parser.py` 等文件中。
=====
【谁调用它？】
上层服务、测试代码、管理脚本或其他模块通常会通过 `deepdoc.parser` 直接导入这些解析器。
"""

from .docx_parser import RAGFlowDocxParser as DocxParser
from .epub_parser import RAGFlowEpubParser as EpubParser
from .excel_parser import RAGFlowExcelParser as ExcelParser
from .html_parser import RAGFlowHtmlParser as HtmlParser
from .json_parser import RAGFlowJsonParser as JsonParser
from .markdown_parser import MarkdownElementExtractor
from .markdown_parser import RAGFlowMarkdownParser as MarkdownParser
from .pdf_parser import PlainParser
from .pdf_parser import RAGFlowPdfParser as PdfParser
from .ppt_parser import RAGFlowPptParser as PptParser
from .txt_parser import RAGFlowTxtParser as TxtParser

__all__ = [
    "PdfParser",
    "PlainParser",
    "DocxParser",
    "EpubParser",
    "ExcelParser",
    "PptParser",
    "HtmlParser",
    "JsonParser",
    "MarkdownParser",
    "TxtParser",
    "MarkdownElementExtractor",
]
