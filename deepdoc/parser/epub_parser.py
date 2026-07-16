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
这个文件实现 EPUB 解析器，负责从电子书压缩包中找到 OPF 清单与 spine 阅读顺序，
再读取其中的 XHTML/HTML 页面并交给 HTML 解析器继续分块。
=====
【在项目中的角色】
它是 DeepDOC 在电子书场景中的桥接解析器，负责 EPUB 容器层面的文件组织解析，
并把具体正文抽取工作委托给 `html_parser.py`。
=====
【几个初学者需要知道的概念】
1. container.xml：EPUB 中声明 OPF 主清单位置的入口文件。
2. OPF manifest：列出电子书内资源文件的清单。
3. spine：定义正文阅读顺序的节点序列。
4. fallback：当元数据损坏时，退回到按文件名顺序扫描 XHTML。
=====
【谁调用它？】
电子书导入解析流程，以及任何需要把 EPUB 转成 RAG 文本块的代码都会调用这里。
"""

import logging
import warnings
import zipfile
from io import BytesIO
from xml.etree import ElementTree

from .html_parser import RAGFlowHtmlParser

# OPF 文件使用的 XML 命名空间。
_OPF_NS = "http://www.idpf.org/2007/opf"
_CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"

# 包含可读 XHTML 正文的媒体类型。
_XHTML_MEDIA_TYPES = {"application/xhtml+xml", "text/html", "text/xml"}

logger = logging.getLogger(__name__)


class RAGFlowEpubParser:
    """
    做什么：EPUB 主解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """

    def __call__(self, fnm, binary=None, chunk_token_num=512):
        """
        做什么：打开 EPUB 压缩包，按阅读顺序抽取正文片段。
        关键参数：重点关注 `fnm`、`binary`、`chunk_token_num`。
        返回：解析或处理后的结果对象。
        """
        if binary is not None:
            if not binary:
                logger.warning(
                    "RAGFlowEpubParser received an empty EPUB binary payload for %r",
                    fnm,
                )
                raise ValueError("Empty EPUB binary payload")
            zf = zipfile.ZipFile(BytesIO(binary))
        else:
            zf = zipfile.ZipFile(fnm)

        try:
            content_items = self._get_spine_items(zf)
            all_sections = []
            html_parser = RAGFlowHtmlParser()

            for item_path in content_items:
                try:
                    html_bytes = zf.read(item_path)
                except KeyError:
                    continue
                if not html_bytes:
                    logger.debug("Skipping empty EPUB content item: %s", item_path)
                    continue
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    sections = html_parser(item_path, binary=html_bytes, chunk_token_num=chunk_token_num)
                all_sections.extend(sections)

            return all_sections
        finally:
            zf.close()

    @staticmethod
    def _get_spine_items(zf):
        """
        做什么：读取 OPF 与 spine，返回正文文件路径顺序。
        关键参数：重点关注 `zf`。
        返回：提取、转换或整理后的结果。
        """
        # 1. Find the OPF file path from META-INF/container.xml
        try:
            container_xml = zf.read("META-INF/container.xml")
        except KeyError:
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        try:
            container_root = ElementTree.fromstring(container_xml)
        except ElementTree.ParseError:
            logger.warning("Failed to parse META-INF/container.xml; falling back to XHTML order.")
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        rootfile_el = container_root.find(f".//{{{_CONTAINER_NS}}}rootfile")
        if rootfile_el is None:
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        opf_path = rootfile_el.get("full-path", "")
        if not opf_path:
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        # Base directory of the OPF file (content paths are relative to it)
        opf_dir = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""

        # 2. Parse the OPF file
        try:
            opf_xml = zf.read(opf_path)
        except KeyError:
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        try:
            opf_root = ElementTree.fromstring(opf_xml)
        except ElementTree.ParseError:
            logger.warning("Failed to parse OPF file '%s'; falling back to XHTML order.", opf_path)
            return RAGFlowEpubParser._fallback_xhtml_order(zf)

        # 3. Build id->href+mediatype map from <manifest>
        manifest = {}
        for item in opf_root.findall(f".//{{{_OPF_NS}}}item"):
            item_id = item.get("id", "")
            href = item.get("href", "")
            media_type = item.get("media-type", "")
            if item_id and href:
                manifest[item_id] = (href, media_type)

        # 4. Walk <spine> to get reading order
        spine_items = []
        for itemref in opf_root.findall(f".//{{{_OPF_NS}}}itemref"):
            idref = itemref.get("idref", "")
            if idref not in manifest:
                continue
            href, media_type = manifest[idref]
            if media_type not in _XHTML_MEDIA_TYPES:
                continue
            spine_items.append(opf_dir + href)

        return spine_items if spine_items else RAGFlowEpubParser._fallback_xhtml_order(zf)

    @staticmethod
    def _fallback_xhtml_order(zf):
        """
        做什么：在元数据不可用时，退回到按文件名排序的 XHTML 顺序。
        关键参数：重点关注 `zf`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        return sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")) and not n.startswith("META-INF/"))
