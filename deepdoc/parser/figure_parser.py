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
这个文件实现图片与图表增强解析逻辑，负责把 DOCX、PDF、Excel 等解析阶段提取出的图片对象，
交给视觉模型补充描述，并把增强后的结果重新拼回 DeepDOC 的输出结构。
=====
【在项目中的角色】
它不是主文档解析器，而是 DeepDOC 在“图像补充理解”这一环节上的能力补丁。
主解析器先拿到图片位置与原始说明，这里再用视觉模型把图片转成更有语义的文字描述。
=====
【几个初学者需要知道的概念】
1. vision model：多模态/视觉大模型，用于理解图片内容。
2. figure context：图片上下文文字，可辅助模型生成更准确的描述。
3. wrapper：面向不同文档格式的适配函数，用来统一调用 `VisionFigureParser`。
4. positions：图片在原文档中的位置坐标，用于回溯来源。
=====
【谁调用它？】
PDF、DOCX、Excel 等解析后的增强流程，以及需要把图像内容补充为文字的上层服务会调用这里。
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

from PIL import Image

from common.constants import LLMType
from api.db.services.llm_service import LLMBundle
from api.db.joint_services.tenant_model_service import get_tenant_default_model_by_type
from common.connection_utils import timeout
from rag.app.picture import vision_llm_chunk as picture_vision_llm_chunk
from rag.prompts.generator import vision_llm_figure_describe_prompt, vision_llm_figure_describe_prompt_with_context
from rag.nlp import append_context2table_image4pdf
from rag.utils.lazy_image import ensure_pil_image, open_image_for_processing, is_image_like


# 这里是提交前应清理的临时适配代码说明。
def vision_figure_parser_figure_data_wrapper(figures_data_without_positions):
    """
    做什么：把无位置信息的图片数据包装成统一的视觉解析输入格式。
    关键参数：重点关注 `figures_data_without_positions`。
    返回：处理结果；具体类型取决于调用上下文。
    """
    if not figures_data_without_positions:
        return []
    res = []
    for figure_data in figures_data_without_positions:
        img = ensure_pil_image(figure_data[1])
        if not isinstance(img, Image.Image):
            continue
        res.append(
            (
                (img, [figure_data[0]]),
                [(0, 0, 0, 0, 0)],
            )
        )
    return res


def vision_figure_parser_docx_wrapper(sections, tbls, callback=None, **kwargs):
    """
    做什么：对 DOCX 提取出的图片执行视觉增强，并把结果并回表格列表。
    关键参数：重点关注 `sections`、`tbls`、`callback`、`**kwargs`。
    返回：处理结果；具体类型取决于调用上下文。
    """
    if not sections:
        return tbls
    try:
        vision_model_config = get_tenant_default_model_by_type(kwargs["tenant_id"], LLMType.VISION)
        vision_model = LLMBundle(kwargs["tenant_id"], vision_model_config)
        callback(0.7, "Visual model detected. Attempting to enhance figure extraction...")
    except Exception:
        vision_model = None
    if vision_model:
        figures_data = vision_figure_parser_figure_data_wrapper(sections)
        try:
            docx_vision_parser = VisionFigureParser(vision_model=vision_model, figures_data=figures_data, **kwargs)
            boosted_figures = docx_vision_parser(callback=callback)
            tbls.extend(boosted_figures)
        except Exception as e:
            callback(0.8, f"Visual model error: {e}. Skipping figure parsing enhancement.")
    return tbls


def vision_figure_parser_figure_xlsx_wrapper(images, callback=None, **kwargs):
    """
    做什么：对 Excel 工作表图片执行视觉增强。
    关键参数：重点关注 `images`、`callback`、`**kwargs`。
    返回：处理结果；具体类型取决于调用上下文。
    """
    tbls = []
    if not images:
        return []
    try:
        vision_model_config = get_tenant_default_model_by_type(kwargs["tenant_id"], LLMType.VISION)
        vision_model = LLMBundle(kwargs["tenant_id"], vision_model_config)
        callback(0.2, "Visual model detected. Attempting to enhance Excel image extraction...")
    except Exception:
        vision_model = None
    if vision_model:
        figures_data = [
            (
                (
                    img["image"],  # Image.Image or LazyImage (converted by ensure_pil_image)
                    [img["image_description"]],  # description list (must be list)
                ),
                [
                    (0, 0, 0, 0, 0)  # dummy position
                ],
            )
            for img in images
        ]
        try:
            parser = VisionFigureParser(vision_model=vision_model, figures_data=figures_data, **kwargs)
            callback(0.22, "Parsing images...")
            boosted_figures = parser(callback=callback)
            tbls.extend(boosted_figures)
        except Exception as e:
            callback(0.25, f"Excel visual model error: {e}. Skipping vision enhancement.")
    return tbls


def vision_figure_parser_pdf_wrapper(tbls, callback=None, **kwargs):
    """
    做什么：对 PDF 中抽出的图片项执行视觉增强。
    关键参数：重点关注 `tbls`、`callback`、`**kwargs`。
    返回：处理结果；具体类型取决于调用上下文。
    """
    if not tbls:
        return []
    sections = kwargs.get("sections")
    parser_config = kwargs.get("parser_config", {})
    context_size = max(0, int(parser_config.get("image_context_size", 0) or 0))
    try:
        vision_model_config = get_tenant_default_model_by_type(kwargs["tenant_id"], LLMType.VISION)
        vision_model = LLMBundle(kwargs["tenant_id"], vision_model_config)
        callback(0.7, "Visual model detected. Attempting to enhance figure extraction...")
    except Exception:
        vision_model = None
    if vision_model:

        def is_figure_item(item):
            """
            做什么：判断当前 PDF 提取条目是否属于图片型结果。
            关键参数：重点关注 `item`。
            返回：布尔值。
            """
            return is_image_like(item[0][0]) and isinstance(item[0][1], list)

        figures_data = [item for item in tbls if is_figure_item(item)]
        figure_contexts = []
        if sections and figures_data and context_size > 0:
            figure_contexts = append_context2table_image4pdf(
                sections,
                figures_data,
                context_size,
                return_context=True,
            )
        try:
            docx_vision_parser = VisionFigureParser(
                vision_model=vision_model,
                figures_data=figures_data,
                figure_contexts=figure_contexts,
                context_size=context_size,
                **kwargs,
            )
            boosted_figures = docx_vision_parser(callback=callback)
            tbls = [item for item in tbls if not is_figure_item(item)]
            tbls.extend(boosted_figures)
        except Exception as e:
            callback(0.8, f"Visual model error: {e}. Skipping figure parsing enhancement.")
    return tbls


def vision_figure_parser_docx_wrapper_naive(chunks, idx_lst, callback=None, **kwargs):
    """
    做什么：用较直接的方式为文档图片补充视觉描述。
    关键参数：重点关注 `chunks`、`idx_lst`、`callback`、`**kwargs`。
    返回：处理结果；具体类型取决于调用上下文。
    """
    if not chunks:
        return []
    try:
        vision_model_config = get_tenant_default_model_by_type(kwargs["tenant_id"], LLMType.VISION)
        vision_model = LLMBundle(kwargs["tenant_id"], vision_model_config)
        callback(0.7, "Visual model detected. Attempting to enhance figure extraction...")
    except Exception:
        vision_model = None
    if vision_model:

        @timeout(30, 3)
        def worker(idx, ck):
            """
            做什么：调用视觉模型处理单张图片，并返回索引与生成描述。
            关键参数：重点关注 `idx`、`ck`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            img, close_after = open_image_for_processing(ck.get("image"), allow_bytes=True)
            if not isinstance(img, Image.Image):
                return idx, ""
            context_above = ck.get("context_above", "")
            context_below = ck.get("context_below", "")
            if context_above or context_below:
                prompt = vision_llm_figure_describe_prompt_with_context(
                    # 这里会把上文上下文与可能存在的标题一起交给视觉模型。
                    context_above=ck.get("context_above") + ck.get("text", ""),
                    context_below=ck.get("context_below"),
                )
                logging.info(f"[VisionFigureParser] figure={idx} context_above_len={len(context_above)} context_below_len={len(context_below)} prompt=with_context")
                logging.info(f"[VisionFigureParser] figure={idx} context_above_snippet={context_above[:512]}")
                logging.info(f"[VisionFigureParser] figure={idx} context_below_snippet={context_below[:512]}")
            else:
                prompt = vision_llm_figure_describe_prompt()
                logging.info(f"[VisionFigureParser] figure={idx} context_len=0 prompt=default")

            try:
                description_text = picture_vision_llm_chunk(
                    binary=img,
                    vision_model=vision_model,
                    prompt=prompt,
                    callback=callback,
                )
                return idx, description_text
            finally:
                if close_after and isinstance(img, Image.Image):
                    try:
                        img.close()
                    except Exception:
                        pass

        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(worker, idx, chunks[idx]) for idx in idx_lst]

            for future in as_completed(futures):
                idx, description = future.result()
                chunks[idx]["text"] += description


shared_executor = ThreadPoolExecutor(max_workers=10)


class VisionFigureParser:
    """
    做什么：统一的视觉图片增强解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __init__(self, vision_model, figures_data, *args, **kwargs):
        """
        做什么：初始化视觉模型与图片数据，并拆解输入结构。
        关键参数：重点关注 `vision_model`、`figures_data`、`*args`、`**kwargs`。
        返回：无，主要初始化实例状态。
        """
        self.vision_model = vision_model
        self.figure_contexts = kwargs.get("figure_contexts") or []
        self.context_size = max(0, int(kwargs.get("context_size", 0) or 0))
        self._extract_figures_info(figures_data)
        assert len(self.figures) == len(self.descriptions)
        assert not self.positions or (len(self.figures) == len(self.positions))

    def _extract_figures_info(self, figures_data):
        """
        做什么：从多种输入格式中抽取图片、描述与位置信息。
        关键参数：重点关注 `figures_data`。
        返回：提取、转换或整理后的结果。
        """
        self.figures = []
        self.descriptions = []
        self.positions = []

        for item in figures_data:
            # position
            if len(item) == 2 and isinstance(item[0], tuple) and len(item[0]) == 2 and isinstance(item[1], list) and isinstance(item[1][0], tuple) and len(item[1][0]) == 5:
                img_desc = item[0]
                img = ensure_pil_image(img_desc[0])
                if img is None:
                    continue
                assert len(img_desc) == 2 and isinstance(img_desc[1], list), "Should be (figure, [description])"
                self.figures.append(img)
                self.descriptions.append(img_desc[1])
                self.positions.append(item[1])
            else:
                img = ensure_pil_image(item[0])
                if img is None:
                    continue
                assert len(item) == 2 and isinstance(item[1], list), f"Unexpected form of figure data: get {len(item)=}, {item=}"
                self.figures.append(img)
                self.descriptions.append(item[1])

    def _assemble(self):
        """
        做什么：把增强后的图片、描述和位置信息重新组装成输出结构。
        关键参数：无明显业务参数。
        返回：处理结果；具体类型取决于调用上下文。
        """
        self.assembled = []
        self.has_positions = len(self.positions) != 0
        for i in range(len(self.figures)):
            figure = self.figures[i]
            desc = self.descriptions[i]
            pos = self.positions[i] if self.has_positions else None

            figure_desc = (figure, desc)

            if pos is not None:
                self.assembled.append((figure_desc, pos))
            else:
                self.assembled.append((figure_desc,))

        return self.assembled

    def __call__(self, **kwargs):
        """
        做什么：并发调用视觉模型，为全部图片生成增强描述。
        关键参数：重点关注 `**kwargs`。
        返回：解析或处理后的结果对象。
        """
        callback = kwargs.get("callback", lambda prog, msg: None)

        @timeout(30, 3)
        def process(figure_idx, figure_binary):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `figure_idx`、`figure_binary`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            context_above = ""
            context_below = ""
            if figure_idx < len(self.figure_contexts):
                context_above, context_below = self.figure_contexts[figure_idx]
            if context_above or context_below:
                prompt = vision_llm_figure_describe_prompt_with_context(
                    context_above=context_above,
                    context_below=context_below,
                )
                logging.info(
                    f"[VisionFigureParser] figure={figure_idx} context_size={self.context_size} context_above_len={len(context_above)} context_below_len={len(context_below)} prompt=with_context"
                )
                logging.info(f"[VisionFigureParser] figure={figure_idx} context_above_snippet={context_above[:512]}")
                logging.info(f"[VisionFigureParser] figure={figure_idx} context_below_snippet={context_below[:512]}")
            else:
                prompt = vision_llm_figure_describe_prompt()
                logging.info(f"[VisionFigureParser] figure={figure_idx} context_size={self.context_size} context_len=0 prompt=default")
            description_text = picture_vision_llm_chunk(
                binary=figure_binary,
                vision_model=self.vision_model,
                prompt=prompt,
                callback=callback,
            )
            return figure_idx, description_text

        futures = []
        for idx, img_binary in enumerate(self.figures or []):
            futures.append(shared_executor.submit(process, idx, img_binary))

        for future in as_completed(futures):
            figure_num, txt = future.result()
            if txt:
                self.descriptions[figure_num] = txt + "\n".join(self.descriptions[figure_num])

        self._assemble()

        return self.assembled
