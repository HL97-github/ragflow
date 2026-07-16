"""
================================================================================
把 Google Docs 文档结构解析成按标题分段的 `TextSection` 列表。
================================================================================

【这个文件是干什么的？】
  把 Google Docs 文档结构解析成按标题分段的 `TextSection` 列表。

【在项目中的角色】
  它负责“结构化抽取正文”，让点击来源链接时可以更精准地跳到对应标题。

【几个初学者需要知道的概念】
  - Google Docs API 返回的是结构化节点树，不是纯文本。
  - 标题、正文、表格、富链接、人员卡片都需要分别处理。
  - `TextSection` 既保存文本，也保存该段在原文档中的可点击链接。

【谁调用它？】
  Google Drive / Google Docs 相关转换流程，以及文档分段抽取逻辑。
================================================================================
"""

from typing import Any

from pydantic import BaseModel

from common.data_source.google_util.resource import GoogleDocsService
from common.data_source.models import TextSection

HEADING_DELIMITER = "\n"


class CurrentHeading(BaseModel):
    id: str | None
    text: str


def get_document_sections(
    docs_service: GoogleDocsService,
    doc_id: str,
) -> list[TextSection]:
    """从 Google Doc 中提取分段，包含标题与正文内容。"""
    # 拉取文档结构
    http_request = docs_service.documents().get(documentId=doc_id)

    # Google Docs API 对 tabs 的支持并不好，参见下列文档。
    # https://cloud.google.com/python/docs/reference/cloudtasks/
    # latest/google.cloud.tasks_v2.types.HttpRequest
    # https://developers.google.com/workspace/docs/api/how-tos/tabs
    # https://developers.google.com/workspace/docs/api/reference/rest/v1/documents/get
    # 这里用了一个“hack”方式，把 REST 文档中提到的参数手工拼进请求。
    # TODO：后续确认能否在 `documents()` 这类构造阶段直接传入。
    http_request.uri += "&includeTabsContent=true"
    doc = http_request.execute()

    # 读取正文内容。
    tabs = doc.get("tabs", {})
    sections: list[TextSection] = []
    for tab in tabs:
        sections.extend(get_tab_sections(tab, doc_id))
    return sections


def _is_heading(paragraph: dict[str, Any]) -> bool:
    """判断一个段落（Google 文档中的文本块）是否为标题。"""
    if not ("paragraphStyle" in paragraph and "namedStyleType" in paragraph["paragraphStyle"]):
        return False

    style = paragraph["paragraphStyle"]["namedStyleType"]
    is_heading = style.startswith("HEADING_")
    is_title = style.startswith("TITLE")
    return is_heading or is_title


def _add_finished_section(
    sections: list[TextSection],
    doc_id: str,
    tab_id: str,
    current_heading: CurrentHeading,
    current_section: list[str],
) -> None:
    """如果当前分段有内容，就把它加入结果列表。
    如果没有新增分段，则继续沿用原列表。
    """
    if not (current_section or current_heading.text):
        return
    # 如果前一个分段已经积累了内容，就先写回结果列表

    # 正常情况下这里很少出问题，但如果文档里有奇怪标题，做下清洗会更稳妥
    header_text = current_heading.text.replace(HEADING_DELIMITER, "")
    section_text = f"{header_text}{HEADING_DELIMITER}" + "\n".join(current_section)
    sections.append(
        TextSection(
            text=section_text.strip(),
            link=_build_gdoc_section_link(doc_id, tab_id, current_heading.id),
        )
    )


def _build_gdoc_section_link(doc_id: str, tab_id: str, heading_id: str | None) -> str:
    """构造可跳转到指定标题的 Google Doc 链接。"""
    # 注意：当前还不支持多 tab 的文档锚点细分；如果后续需要再扩展
    heading_str = f"#heading={heading_id}" if heading_id else ""
    return f"https://docs.google.com/document/d/{doc_id}/edit?tab={tab_id}{heading_str}"


def _extract_id_from_heading(paragraph: dict[str, Any]) -> str:
    """从标题段落元素中提取 heading id。"""
    return paragraph["paragraphStyle"]["headingId"]


def _extract_text_from_paragraph(paragraph: dict[str, Any]) -> str:
    """从段落元素中提取文本内容。"""
    text_elements = []
    for element in paragraph.get("elements", []):
        if "textRun" in element:
            text_elements.append(element["textRun"].get("content", ""))

        # 处理链接。
        if "textStyle" in element and "link" in element["textStyle"]:
            text_elements.append(f"({element['textStyle']['link'].get('url', '')})")

        if "person" in element:
            name = element["person"].get("personProperties", {}).get("name", "")
            email = element["person"].get("personProperties", {}).get("email", "")
            person_str = "<Person|"
            if name:
                person_str += f"name: {name}, "
            if email:
                person_str += f"email: {email}"
            person_str += ">"
            text_elements.append(person_str)

        if "richLink" in element:
            props = element["richLink"].get("richLinkProperties", {})
            title = props.get("title", "")
            uri = props.get("uri", "")
            link_str = f"[{title}]({uri})"
            text_elements.append(link_str)

    return "".join(text_elements)


def _extract_text_from_table(table: dict[str, Any]) -> str:
    """
    从表格元素中提取文本内容。
    """
    row_strs = []

    for row in table.get("tableRows", []):
        cells = row.get("tableCells", [])
        cell_strs = []
        for cell in cells:
            child_elements = cell.get("content", {})
            cell_str = []
            for child_elem in child_elements:
                if "paragraph" not in child_elem:
                    continue
                cell_str.append(_extract_text_from_paragraph(child_elem["paragraph"]))
            cell_strs.append("".join(cell_str))
        row_strs.append(", ".join(cell_strs))
    return "\n".join(row_strs)


def get_tab_sections(tab: dict[str, Any], doc_id: str) -> list[TextSection]:
    tab_id = tab["tabProperties"]["tabId"]
    content = tab.get("documentTab", {}).get("body", {}).get("content", [])

    sections: list[TextSection] = []
    current_section: list[str] = []
    current_heading = CurrentHeading(id=None, text="")

    for element in content:
        if "paragraph" in element:
            paragraph = element["paragraph"]

            # 如果这不是标题，就把内容追加到当前分段
            if not _is_heading(paragraph):
                text = _extract_text_from_paragraph(paragraph)
                if text.strip():
                    current_section.append(text)
                continue

            _add_finished_section(sections, doc_id, tab_id, current_heading, current_section)

            current_section = []

            # 开始新的标题分段
            heading_id = _extract_id_from_heading(paragraph)
            heading_text = _extract_text_from_paragraph(paragraph)
            current_heading = CurrentHeading(
                id=heading_id,
                text=heading_text,
            )
        elif "table" in element:
            text = _extract_text_from_table(element["table"])
            if text.strip():
                current_section.append(text)

    # 别忘了把最后一个分段也补进结果。
    _add_finished_section(sections, doc_id, tab_id, current_heading, current_section)

    return sections
