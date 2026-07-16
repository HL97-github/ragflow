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
这个文件实现 PowerPoint 解析器，负责遍历幻灯片中的文本框、项目符号、表格与分组图形，
并按阅读顺序产出每页的文本结果。
=====
【在项目中的角色】
它是 DeepDOC 在演示文稿场景中的基础解析器。
对于结构相对规整的 PPT/PPTX，它通过文档对象模型而不是 OCR 来恢复主要文本内容。
=====
【几个初学者需要知道的概念】
1. shape：PPT 页面中的图形对象，可以是文本框、表格、分组等。
2. bullet level：项目符号层级，决定缩进与结构感。
3. group shape：组合图形，需要递归展开内部子元素。
=====
【谁调用它？】
演示文稿上传解析流程，以及需要把 PPT 内容转换成可检索文本的上层逻辑会调用这里。
"""

import logging
from io import BytesIO
from pptx import Presentation


class RAGFlowPptParser:
    """
    做什么：PPT 主解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __init__(self):
        """
        做什么：初始化 PPT 解析器及其形状缓存。
        关键参数：无明显业务参数。
        返回：无，主要初始化实例状态。
        """
        super().__init__()
        self._shape_cache = {}

    def __sort_shapes(self, shapes):
        """
        做什么：按页面阅读顺序对图形对象排序。
        关键参数：重点关注 `shapes`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        cache_key = id(shapes)
        if cache_key not in self._shape_cache:
            self._shape_cache[cache_key] = sorted(shapes, key=lambda x: ((x.top if x.top is not None else 0) // 10, x.left if x.left is not None else 0))
        return self._shape_cache[cache_key]

    def __get_bulleted_text(self, paragraph):
        """
        做什么：提取段落文本，并尽量保留项目符号层级。
        关键参数：重点关注 `paragraph`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        is_bulleted = bool(paragraph._p.xpath("./a:pPr/a:buChar")) or bool(paragraph._p.xpath("./a:pPr/a:buAutoNum")) or bool(paragraph._p.xpath("./a:pPr/a:buBlip"))
        if is_bulleted:
            return f"{'  ' * paragraph.level}.{paragraph.text}"
        else:
            return paragraph.text

    def __extract(self, shape):
        """
        做什么：从单个图形中提取文本或表格内容。
        关键参数：重点关注 `shape`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        try:
            # First try to get text content
            if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                text_frame = shape.text_frame
                texts = []
                for paragraph in text_frame.paragraphs:
                    if paragraph.text.strip():
                        texts.append(self.__get_bulleted_text(paragraph))
                return "\n".join(texts)

            # Safely get shape_type
            try:
                shape_type = shape.shape_type
            except NotImplementedError:
                # If shape_type is not available, try to get text content
                if hasattr(shape, "text"):
                    return shape.text.strip()
                return ""

            # Handle table
            if shape_type == 19:
                tb = shape.table
                rows = []
                for i in range(1, len(tb.rows)):
                    rows.append("; ".join([tb.cell(0, j).text + ": " + tb.cell(i, j).text for j in range(len(tb.columns)) if tb.cell(i, j)]))
                return "\n".join(rows)

            # Handle group shape
            if shape_type == 6:
                texts = []
                for p in self.__sort_shapes(shape.shapes):
                    t = self.__extract(p)
                    if t:
                        texts.append(t)
                return "\n".join(texts)

            return ""

        except Exception as e:
            logging.error(f"Error processing shape: {str(e)}")
            return ""

    def __call__(self, fnm, from_page, to_page, callback=None):
        """
        做什么：解析 PPT 文件指定页范围内的文本。
        关键参数：重点关注 `fnm`、`from_page`、`to_page`、`callback`。
        返回：解析或处理后的结果对象。
        """
        ppt = Presentation(fnm) if isinstance(fnm, str) else Presentation(BytesIO(fnm))
        txts = []
        self.total_page = len(ppt.slides)
        for i, slide in enumerate(ppt.slides):
            if i < from_page:
                continue
            if i >= to_page:
                break
            texts = []
            for shape in self.__sort_shapes(slide.shapes):
                txt = self.__extract(shape)
                if txt:
                    texts.append(txt)
            txts.append("\n".join(texts))

        return txts
