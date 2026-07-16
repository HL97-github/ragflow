"""
================================================================================
提供 HTML 清洗、结构化遍历和转纯文本的公共工具。
================================================================================

【这个文件是干什么的？】
  提供 HTML 清洗、结构化遍历和转纯文本的公共工具。

【在项目中的角色】
  它让网页类 Connector 可以把杂乱的 HTML 页面整理成更适合索引的文本内容。

【几个初学者需要知道的概念】
  - HTML 转文本不是简单去标签，还要处理标题、列表、表格和链接。
  - 清洗阶段会移除导航栏、页脚等噪声元素。
  - 某些场景会优先使用 `trafilatura`，失败时再回退到 `BeautifulSoup`。

【谁调用它？】
  网页类 Connector、Confluence/Notion 等 HTML 内容处理逻辑，以及后续文本抽取流程。
================================================================================
"""

import logging
import re
from copy import copy
from dataclasses import dataclass
from io import BytesIO
from typing import IO

import bs4

from common.data_source.config import (
    HTML_BASED_CONNECTOR_TRANSFORM_LINKS_STRATEGY,
    HtmlBasedConnectorTransformLinksStrategy,
    WEB_CONNECTOR_IGNORED_CLASSES,
    WEB_CONNECTOR_IGNORED_ELEMENTS,
    PARSE_WITH_TRAFILATURA,
)

MINTLIFY_UNWANTED = ["sticky", "hidden"]


@dataclass
class ParsedHTML:
    title: str | None
    cleaned_text: str


def strip_excessive_newlines_and_spaces(document: str) -> str:
    # 把连续空格压缩为一个。
    document = re.sub(r" +", " ", document)
    # 去掉行尾空格。
    document = re.sub(r" +[\n\r]", "\n", document)
    # 去掉重复换行。
    document = re.sub(r"[\n\r]+", "\n", document)
    return document.strip()


def strip_newlines(document: str) -> str:
    # HTML 中的换行在浏览器里往往只是空白，需要规整。
    return re.sub(r"[\n\r]+", " ", document)


def format_element_text(element_text: str, link_href: str | None) -> str:
    element_text_no_newlines = strip_newlines(element_text)

    if not link_href or HTML_BASED_CONNECTOR_TRANSFORM_LINKS_STRATEGY == HtmlBasedConnectorTransformLinksStrategy.STRIP:
        return element_text_no_newlines

    return f"[{element_text_no_newlines}]({link_href})"


def parse_html_with_trafilatura(html_content: str) -> str:
    """使用 trafilatura 解析 HTML 内容。"""
    import trafilatura  # type: ignore
    from trafilatura.settings import use_config  # type: ignore

    config = use_config()
    config.set("DEFAULT", "include_links", "True")
    config.set("DEFAULT", "include_tables", "True")
    config.set("DEFAULT", "include_images", "True")
    config.set("DEFAULT", "include_formatting", "True")

    extracted_text = trafilatura.extract(html_content, config=config)
    return strip_excessive_newlines_and_spaces(extracted_text) if extracted_text else ""


def format_document_soup(document: bs4.BeautifulSoup, table_cell_separator: str = "\t") -> str:
    """把 HTML 格式化为扁平纯文本。

    目标如下：
    - Newlines from within the HTML are removed (as browser would ignore them as well).
    - Repeated newlines/spaces are removed (as browsers would ignore them).
    - Newlines only before and after headlines and paragraphs or when explicit (br or pre tag)
    - Table columns/rows are separated by newline
    - List elements are separated by newline and start with a hyphen
    """
    text = ""
    list_element_start = False
    verbatim_output = 0
    in_table = False
    last_added_newline = False
    link_href: str | None = None

    for e in document.descendants:
        verbatim_output -= 1
        if isinstance(e, bs4.element.NavigableString):
            if isinstance(e, (bs4.element.Comment, bs4.element.Doctype)):
                continue
            element_text = e.text
            if in_table:
                # 表格会被表达成自然语言文本，行与行之间用换行分隔。
                # 因此单元格内部不能再保留原始换行。
                element_text = element_text.replace("\n", " ").strip()

            # 有些标签会先被翻译为空格，但在后续逻辑里又会被转成换行。
            # 例如 `br` 在浏览器中应表现为换行。
            # 这里的判断用于避免换行后出现不该有的空格。
            if last_added_newline and element_text.startswith(" "):
                element_text = element_text[1:]
                last_added_newline = False

            if element_text:
                content_to_add = element_text if verbatim_output > 0 else format_element_text(element_text, link_href)

                # 不要把相邻元素直接硬拼在一起。
                if (text and not text[-1].isspace()) and (content_to_add and not content_to_add[0].isspace()):
                    text += " "

                text += content_to_add

                list_element_start = False
        elif isinstance(e, bs4.element.Tag):
            # `table` 是标准 HTML 表格元素。
            if e.name == "table":
                in_table = True
            # `tr` 代表表格行。
            elif e.name == "tr" and in_table:
                text += "\n"
            # `td` 是数据单元格，`th` 是表头单元格。
            elif e.name in ["td", "th"] and in_table:
                text += table_cell_separator
            elif e.name == "/table":
                in_table = False
            elif in_table:
                # don't handle other cases while in table
                pass
            elif e.name == "a":
                href_value = e.get("href", None)
                # 主要是为了类型兼容；合法 HTML 中不应该出现多个 href。
                link_href = href_value[0] if isinstance(href_value, list) else href_value
            elif e.name == "/a":
                link_href = None
            elif e.name in ["p", "div"]:
                if not list_element_start:
                    text += "\n"
            elif e.name in ["h1", "h2", "h3", "h4"]:
                text += "\n"
                list_element_start = False
                last_added_newline = True
            elif e.name == "br":
                text += "\n"
                list_element_start = False
                last_added_newline = True
            elif e.name == "li":
                text += "\n- "
                list_element_start = True
            elif e.name == "pre":
                if verbatim_output <= 0:
                    verbatim_output = len(list(e.childGenerator()))
    return strip_excessive_newlines_and_spaces(text)


def parse_html_page_basic(text: str | BytesIO | IO[bytes]) -> str:
    soup = bs4.BeautifulSoup(text, "html.parser")
    return format_document_soup(soup)


def web_html_cleanup(
    page_content: str | bs4.BeautifulSoup,
    mintlify_cleanup_enabled: bool = True,
    additional_element_types_to_discard: list[str] | None = None,
) -> ParsedHTML:
    if isinstance(page_content, str):
        soup = bs4.BeautifulSoup(page_content, "html.parser")
    else:
        soup = page_content

    title_tag = soup.find("title")
    title = None
    if title_tag and title_tag.text:
        title = title_tag.text
        title_tag.extract()

    # 基于 CSS class 的启发式清洗。
    unwanted_classes = copy(WEB_CONNECTOR_IGNORED_CLASSES)
    if mintlify_cleanup_enabled:
        unwanted_classes.extend(MINTLIFY_UNWANTED)
    for undesired_element in unwanted_classes:
        [tag.extract() for tag in soup.find_all(class_=lambda x: x and undesired_element in x.split())]

    for undesired_tag in WEB_CONNECTOR_IGNORED_ELEMENTS:
        [tag.extract() for tag in soup.find_all(undesired_tag)]

    if additional_element_types_to_discard:
        for undesired_tag in additional_element_types_to_discard:
            [tag.extract() for tag in soup.find_all(undesired_tag)]

    soup_string = str(soup)
    page_text = ""

    if PARSE_WITH_TRAFILATURA:
        try:
            page_text = parse_html_with_trafilatura(soup_string)
            if not page_text:
                raise ValueError("Empty content returned by trafilatura.")
        except Exception as e:
            logging.info(f"Trafilatura parsing failed: {e}. Falling back on bs4.")
            page_text = format_document_soup(soup)
    else:
        page_text = format_document_soup(soup)

    # `200B` 是零宽空格，这里不需要保留。
    cleaned_text = page_text.replace("\u200b", "")

    return ParsedHTML(title=title, cleaned_text=cleaned_text)
