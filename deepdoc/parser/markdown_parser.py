# -*- coding: utf-8 -*-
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
这个文件实现 Markdown 解析与元素提取逻辑，负责识别表格、标题、代码块、列表、引用和普通段落，
并根据分隔符或块级结构把 Markdown 拆成更适合后续处理的片段。
=====
【在项目中的角色】
它是 DeepDOC 在 Markdown 场景下的核心工具，也会被其他解析器复用来处理 Markdown 形式的中间结果。
=====
【几个初学者需要知道的概念】
1. fenced code block：由 ``` 或 ~~~ 包围的代码块。
2. protected range：提取分隔片段时不应被错误切开的区域，例如代码块与表格。
3. include_meta：是否把起止行号等辅助信息一并返回。
4. Markdown table：既可能是标准管道表格，也可能是 HTML table。
=====
【谁调用它？】
Markdown 文档解析流程，以及需要把 Markdown 再切成更小结构单元的其他模块会调用这里。
"""

import logging
import re

from markdown import markdown


class RAGFlowMarkdownParser:
    """
    做什么：Markdown 主解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __init__(self, chunk_token_num=128):
        """
        做什么：初始化 Markdown 解析器，并记录默认切块大小。
        关键参数：重点关注 `chunk_token_num`。
        返回：无，主要初始化实例状态。
        """
        self.chunk_token_num = int(chunk_token_num)

    def extract_tables_and_remainder(self, markdown_text, separate_tables=True):
        """
        做什么：提取 Markdown/HTML 表格，并返回剩余正文。
        关键参数：重点关注 `markdown_text`、`separate_tables`。
        返回：提取、转换或整理后的结果。
        """
        tables = []
        working_text = markdown_text

        def replace_tables_with_rendered_html(pattern, table_list, render=True):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `pattern`、`table_list`、`render`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            new_text = ""
            last_end = 0
            for match in pattern.finditer(working_text):
                raw_table = match.group()
                table_list.append(raw_table)
                if separate_tables:
                    # Skip this match (i.e., remove it)
                    new_text += working_text[last_end : match.start()] + "\n\n"
                else:
                    # Replace with rendered HTML
                    html_table = markdown(raw_table, extensions=["markdown.extensions.tables"]) if render else raw_table
                    new_text += working_text[last_end : match.start()] + html_table + "\n\n"
                last_end = match.end()
            new_text += working_text[last_end:]
            return new_text

        if "|" in markdown_text:  # for optimize performance
            # Standard Markdown table
            border_table_pattern = re.compile(
                r"""
                (?:\n|^)
                (?:\|.*?\|.*?\|.*?\n)
                (?:\|(?:\s*[:-]+[-| :]*\s*)\|.*?\n)
                (?:\|.*?\|.*?\|.*?\n)+
            """,
                re.VERBOSE,
            )
            working_text = replace_tables_with_rendered_html(border_table_pattern, tables, render=separate_tables)

            # Borderless Markdown table
            no_border_table_pattern = re.compile(
                r"""
                (?:\n|^)
                (?:\S.*?\|.*?\n)
                (?:(?:\s*[:-]+[-| :]*\s*).*?\n)
                (?:\S.*?\|.*?\n)+
                """,
                re.VERBOSE,
            )
            working_text = replace_tables_with_rendered_html(no_border_table_pattern, tables, render=separate_tables)

        # Replace any TAGS e.g. <table ...> to <table>
        TAGS = ["table", "td", "tr", "th", "tbody", "thead", "div"]
        table_with_attributes_pattern = re.compile(rf"<(?:{'|'.join(TAGS)})[^>]*>", re.IGNORECASE)

        def replace_tag(m):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `m`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            tag_name = re.match(r"<(\w+)", m.group()).group(1)
            return "<{}>".format(tag_name)

        working_text = re.sub(table_with_attributes_pattern, replace_tag, working_text)

        if "<table>" in working_text.lower():  # for optimize performance
            # HTML table extraction - handle possible html/body wrapper tags
            html_table_pattern = re.compile(
                r"""
            (?:\n|^)
            \s*
            (?:
                # case1: <html><body><table>...</table></body></html>
                (?:<html[^>]*>\s*<body[^>]*>\s*<table[^>]*>.*?</table>\s*</body>\s*</html>)
                |
                # case2: <body><table>...</table></body>
                (?:<body[^>]*>\s*<table[^>]*>.*?</table>\s*</body>)
                |
                # case3: only<table>...</table>
                (?:<table[^>]*>.*?</table>)
            )
            \s*
            (?=\n|$)
            """,
                re.VERBOSE | re.DOTALL | re.IGNORECASE,
            )

            def replace_html_tables():
                """
                做什么：扫描正文中的 HTML 表格，并把它们从正文中剥离出来。
                关键参数：无明显业务参数。
                返回：无，结果直接更新外层变量 `working_text` 与 `tables`。
                """
                nonlocal working_text
                new_text = ""
                last_end = 0
                for match in html_table_pattern.finditer(working_text):
                    raw_table = match.group()
                    tables.append(raw_table)
                    if separate_tables:
                        new_text += working_text[last_end : match.start()] + "\n\n"
                    else:
                        new_text += working_text[last_end : match.start()] + raw_table + "\n\n"
                    last_end = match.end()
                new_text += working_text[last_end:]
                working_text = new_text

            replace_html_tables()

        return working_text, tables


class MarkdownElementExtractor:
    """
    做什么：Markdown 结构元素提取器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    def __init__(self, markdown_content):
        """
        做什么：初始化元素提取器，并缓存原始内容与按行切分结果。
        关键参数：重点关注 `markdown_content`。
        返回：无，主要初始化实例状态。
        """
        self.markdown_content = markdown_content
        self.lines = markdown_content.split("\n")

    def get_delimiters(self, delimiters):
        """
        做什么：根据输入数据执行 `get_delimiters` 对应的提取、清理或裁剪工作。
        关键参数：重点关注 `delimiters`。
        返回：提取、转换或整理后的结果。
        """
        toks = re.findall(r"`([^`]+)`", delimiters)
        toks = sorted(set(toks), key=lambda x: -len(x))
        return "|".join(re.escape(t) for t in toks if t)

    def _get_fence_marker(self, line):
        """
        做什么：执行 `_get_fence_marker` 对应的内部处理逻辑。
        关键参数：重点关注 `line`。
        返回：提取、转换或整理后的结果。
        """
        match = re.match(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})(?:.*)$", line)
        if not match:
            return None
        fence = match.group("fence")
        return fence[0], len(fence)

    def _is_closing_fence(self, line, fence_char, fence_len):
        """
        做什么：判断输入是否满足 `_is_closing_fence` 所表达的条件。
        关键参数：重点关注 `line`、`fence_char`、`fence_len`。
        返回：布尔值。
        """
        pattern = r"^[ \t]{0,3}" + re.escape(fence_char) + r"{" + str(fence_len) + r",}\s*$"
        return re.match(pattern, line) is not None

    def _line_start_offsets(self, text):
        """
        做什么：执行 `_line_start_offsets` 对应的内部处理逻辑。
        关键参数：重点关注 `text`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        offsets = []
        offset = 0
        for line in self.lines:
            offsets.append(offset)
            offset += len(line) + 1
        return offsets

    def _fenced_code_ranges(self, text):
        """
        做什么：执行 `_fenced_code_ranges` 对应的内部处理逻辑。
        关键参数：重点关注 `text`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        ranges = []
        line_offsets = self._line_start_offsets(text)

        i = 0
        while i < len(self.lines):
            marker = self._get_fence_marker(self.lines[i])
            if not marker:
                i += 1
                continue

            fence_char, fence_len = marker
            start_pos = line_offsets[i]
            end_line = len(self.lines) - 1
            for j in range(i + 1, len(self.lines)):
                if self._is_closing_fence(self.lines[j], fence_char, fence_len):
                    end_line = j
                    break

            end_pos = min(len(text), line_offsets[end_line] + len(self.lines[end_line]))
            ranges.append((start_pos, end_pos))
            i = end_line + 1

        return ranges

    def _table_cells(self, line):
        """
        做什么：执行 `_table_cells` 对应的内部处理逻辑。
        关键参数：重点关注 `line`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        stripped = line.strip()
        if "|" not in stripped:
            return []
        if stripped.startswith("|"):
            stripped = stripped[1:]
        if stripped.endswith("|"):
            stripped = stripped[:-1]
        return [cell.strip() for cell in stripped.split("|")]

    def _is_table_row(self, line):
        """
        做什么：判断输入是否满足 `_is_table_row` 所表达的条件。
        关键参数：重点关注 `line`。
        返回：布尔值。
        """
        cells = self._table_cells(line)
        return len(cells) >= 2 and any(cell for cell in cells)

    def _is_table_separator_row(self, line):
        """
        做什么：判断输入是否满足 `_is_table_separator_row` 所表达的条件。
        关键参数：重点关注 `line`。
        返回：布尔值。
        """
        cells = self._table_cells(line)
        return len(cells) >= 2 and all(re.match(r"^:?-+:?$", cell.replace(" ", "")) for cell in cells)

    def _markdown_table_ranges(self, text):
        """
        做什么：执行 `_markdown_table_ranges` 对应的内部处理逻辑。
        关键参数：重点关注 `text`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        ranges = []
        line_offsets = self._line_start_offsets(text)

        i = 0
        while i < len(self.lines) - 1:
            if not self._is_table_row(self.lines[i]) or not self._is_table_separator_row(self.lines[i + 1]):
                i += 1
                continue

            end_line = i + 1
            j = i + 2
            while j < len(self.lines) and self._is_table_row(self.lines[j]):
                end_line = j
                j += 1

            end_pos = min(len(text), line_offsets[end_line] + len(self.lines[end_line]))
            ranges.append((line_offsets[i], end_pos))
            i = end_line + 1

        return ranges

    def _html_table_ranges(self, text):
        """
        做什么：执行 `_html_table_ranges` 对应的内部处理逻辑。
        关键参数：重点关注 `text`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        table_pattern = re.compile(
            r"""
            (?:
                (?:<html[^>]*>\s*<body[^>]*>\s*<table[^>]*>.*?</table>\s*</body>\s*</html>)
                |
                (?:<body[^>]*>\s*<table[^>]*>.*?</table>\s*</body>)
                |
                (?:<table[^>]*>.*?</table>)
            )
            """,
            re.VERBOSE | re.DOTALL | re.IGNORECASE,
        )
        return [(match.start(), match.end()) for match in table_pattern.finditer(text)]

    def _merge_ranges(self, ranges):
        """
        做什么：执行 `_merge_ranges` 对应的内部处理逻辑。
        关键参数：重点关注 `ranges`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        if not ranges:
            return []

        merged = []
        for start, end in sorted(ranges):
            if not merged or start > merged[-1][1]:
                merged.append((start, end))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        return merged

    def _protected_ranges(self, text):
        """
        做什么：执行 `_protected_ranges` 对应的内部处理逻辑。
        关键参数：重点关注 `text`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        return self._merge_ranges(self._fenced_code_ranges(text) + self._markdown_table_ranges(text) + self._html_table_ranges(text))

    def _append_delimited_section(self, sections, text, start, end, include_meta):
        """
        做什么：执行 `_append_delimited_section` 对应的内部处理逻辑。
        关键参数：重点关注 `sections`、`text`、`start`、`end` 等。
        返回：处理结果；具体类型取决于调用上下文。
        """
        part = text[start:end]
        if not part or not part.strip():
            return
        if include_meta:
            sections.append(
                {
                    "content": part.strip(),
                    "start_line": text.count("\n", 0, start),
                    "end_line": text.count("\n", 0, end),
                }
            )
        else:
            sections.append(part.strip())

    def _extract_delimited_elements(self, text, delimiters, include_meta=False):
        """
        做什么：执行 `_extract_delimited_elements` 对应的内部处理逻辑。
        关键参数：重点关注 `text`、`delimiters`、`include_meta`。
        返回：提取、转换或整理后的结果。
        """
        sections = []
        pattern = re.compile(delimiters)
        protected_ranges = self._protected_ranges(text)
        if protected_ranges:
            logging.debug("markdown_parser: detected %d protected ranges for delimiter extraction", len(protected_ranges))
        protected_idx = 0
        last_end = 0

        for match in pattern.finditer(text):
            while protected_idx < len(protected_ranges) and protected_ranges[protected_idx][1] <= match.start():
                protected_idx += 1

            if protected_idx < len(protected_ranges):
                start, end = protected_ranges[protected_idx]
                if start <= match.start() < end:
                    logging.debug(
                        "markdown_parser: skipped delimiter match at pos=%d delimiter=%r inside fenced range %s",
                        match.start(),
                        match.group(),
                        (start, end),
                    )
                    continue

            self._append_delimited_section(sections, text, last_end, match.start(), include_meta)
            last_end = match.end()

        self._append_delimited_section(sections, text, last_end, len(text), include_meta)
        return sections

    def extract_elements(self, delimiter=None, include_meta=False):
        """
        做什么：按块级语法或分隔符抽取 Markdown 元素。
        关键参数：重点关注 `delimiter`、`include_meta`。
        返回：提取、转换或整理后的结果。
        """
        sections = []

        i = 0
        dels = ""
        if delimiter:
            dels = self.get_delimiters(delimiter)
        if len(dels) > 0:
            text = "\n".join(self.lines)
            sections = self._extract_delimited_elements(text, dels, include_meta)

            # 把孤立标题并到后续正文里，避免按换行切分后形成无意义的单独标题块。
            def _is_lone_header(section_content):
                """
                做什么：判断当前片段是否是仅占一行的孤立标题。
                关键参数：重点关注 `section_content`。
                返回：布尔值。
                """
                stripped = section_content.strip()
                return bool(re.match(r"^#{1,6}\s+\S", stripped)) and "\n" not in stripped

            def _is_attachable_body(section_content):
                """判断后续片段是否属于可并入标题后的正文，而不是代码块、表格、列表、引用或 HTML 等特殊结构。"""
                stripped = section_content.strip()
                if not stripped:
                    return False
                first_line = stripped.split("\n", 1)[0]
                if self._get_fence_marker(first_line):
                    return False
                if first_line.lstrip().startswith("|"):
                    return False
                if re.match(r"^\S+\s*\|", first_line):
                    return False
                if first_line.lstrip().startswith("<"):
                    return False
                if re.match(r"^\s*[-*+]\s+", first_line) or re.match(r"^\s*\d+\.\s+", first_line):
                    return False
                if first_line.lstrip().startswith(">"):
                    return False
                return True

            merged = []
            merged_header_count = 0
            i = 0
            while i < len(sections):
                content = sections[i]["content"] if include_meta else sections[i]
                if _is_lone_header(content):
                    header_parts = [content.strip()]
                    j = i + 1
                    while j < len(sections):
                        next_content = sections[j]["content"] if include_meta else sections[j]
                        if not _is_lone_header(next_content):
                            break
                        header_parts.append(next_content.strip())
                        j += 1
                    if j < len(sections):
                        body_content = sections[j]["content"] if include_meta else sections[j]
                        if _is_attachable_body(body_content):
                            combined = "\n".join(header_parts) + "\n" + body_content
                            if include_meta:
                                merged.append(
                                    {
                                        **sections[i],
                                        "content": combined,
                                        "end_line": sections[j]["end_line"],
                                    }
                                )
                            else:
                                merged.append(combined)
                            merged_header_count += len(header_parts)
                            i = j + 1
                            continue
                    for k in range(i, j):
                        merged.append(sections[k])
                    i = j
                    continue
                merged.append(sections[i])
                i += 1
            if merged_header_count:
                logging.debug(
                    "markdown_parser: merged %d lone header line(s) into following sections",
                    merged_header_count,
                )
            return merged
        while i < len(self.lines):
            line = self.lines[i]

            if re.match(r"^#{1,6}\s+.*$", line):
                # header
                element = self._extract_header(i)
                sections.append(element if include_meta else element["content"])
                i = element["end_line"] + 1
            elif self._get_fence_marker(line):
                # code block
                element = self._extract_code_block(i)
                sections.append(element if include_meta else element["content"])
                i = element["end_line"] + 1
            elif re.match(r"^\s*[-*+]\s+.*$", line) or re.match(r"^\s*\d+\.\s+.*$", line):
                # list block
                element = self._extract_list_block(i)
                sections.append(element if include_meta else element["content"])
                i = element["end_line"] + 1
            elif line.strip().startswith(">"):
                # blockquote
                element = self._extract_blockquote(i)
                sections.append(element if include_meta else element["content"])
                i = element["end_line"] + 1
            elif line.strip():
                # text block (paragraphs and inline elements until next block element)
                element = self._extract_text_block(i)
                sections.append(element if include_meta else element["content"])
                i = element["end_line"] + 1
            else:
                i += 1

        if include_meta:
            sections = [section for section in sections if section["content"].strip()]
        else:
            sections = [section for section in sections if section.strip()]
        return sections

    def _extract_header(self, start_pos):
        """
        做什么：执行 `_extract_header` 对应的内部处理逻辑。
        关键参数：重点关注 `start_pos`。
        返回：提取、转换或整理后的结果。
        """
        return {
            "type": "header",
            "content": self.lines[start_pos],
            "start_line": start_pos,
            "end_line": start_pos,
        }

    def _extract_code_block(self, start_pos):
        """
        做什么：执行 `_extract_code_block` 对应的内部处理逻辑。
        关键参数：重点关注 `start_pos`。
        返回：提取、转换或整理后的结果。
        """
        end_pos = start_pos
        content_lines = [self.lines[start_pos]]
        fence_char, fence_len = self._get_fence_marker(self.lines[start_pos])

        # Find the end of the code block
        for i in range(start_pos + 1, len(self.lines)):
            content_lines.append(self.lines[i])
            end_pos = i
            if self._is_closing_fence(self.lines[i], fence_char, fence_len):
                break

        return {
            "type": "code_block",
            "content": "\n".join(content_lines),
            "start_line": start_pos,
            "end_line": end_pos,
        }

    def _extract_list_block(self, start_pos):
        """
        做什么：执行 `_extract_list_block` 对应的内部处理逻辑。
        关键参数：重点关注 `start_pos`。
        返回：提取、转换或整理后的结果。
        """
        end_pos = start_pos
        content_lines = []

        i = start_pos
        while i < len(self.lines):
            line = self.lines[i]
            # check if this line is a list item or continuation of a list
            if (
                re.match(r"^\s*[-*+]\s+.*$", line)
                or re.match(r"^\s*\d+\.\s+.*$", line)
                or (i > start_pos and not line.strip())
                or (i > start_pos and re.match(r"^\s{2,}[-*+]\s+.*$", line))
                or (i > start_pos and re.match(r"^\s{2,}\d+\.\s+.*$", line))
                or (i > start_pos and re.match(r"^\s+\w+.*$", line))
            ):
                content_lines.append(line)
                end_pos = i
                i += 1
            else:
                break

        return {
            "type": "list_block",
            "content": "\n".join(content_lines),
            "start_line": start_pos,
            "end_line": end_pos,
        }

    def _extract_blockquote(self, start_pos):
        """
        做什么：执行 `_extract_blockquote` 对应的内部处理逻辑。
        关键参数：重点关注 `start_pos`。
        返回：提取、转换或整理后的结果。
        """
        end_pos = start_pos
        content_lines = []

        i = start_pos
        while i < len(self.lines):
            line = self.lines[i]
            if line.strip().startswith(">") or (i > start_pos and not line.strip()):
                content_lines.append(line)
                end_pos = i
                i += 1
            else:
                break

        return {
            "type": "blockquote",
            "content": "\n".join(content_lines),
            "start_line": start_pos,
            "end_line": end_pos,
        }

    def _extract_text_block(self, start_pos):
        """
        做什么：执行 `_extract_text_block` 对应的内部处理逻辑。
        关键参数：重点关注 `start_pos`。
        返回：提取、转换或整理后的结果。
        """
        end_pos = start_pos
        content_lines = [self.lines[start_pos]]

        i = start_pos + 1
        while i < len(self.lines):
            line = self.lines[i]
            # stop if we encounter a block element
            if re.match(r"^#{1,6}\s+.*$", line) or self._get_fence_marker(line) or re.match(r"^\s*[-*+]\s+.*$", line) or re.match(r"^\s*\d+\.\s+.*$", line) or line.strip().startswith(">"):
                break
            elif not line.strip():
                # check if the next line is a block element
                if i + 1 < len(self.lines) and (
                    re.match(r"^#{1,6}\s+.*$", self.lines[i + 1])
                    or self._get_fence_marker(self.lines[i + 1])
                    or re.match(r"^\s*[-*+]\s+.*$", self.lines[i + 1])
                    or re.match(r"^\s*\d+\.\s+.*$", self.lines[i + 1])
                    or self.lines[i + 1].strip().startswith(">")
                ):
                    break
                else:
                    content_lines.append(line)
                    end_pos = i
                    i += 1
            else:
                content_lines.append(line)
                end_pos = i
                i += 1

        return {
            "type": "text_block",
            "content": "\n".join(content_lines),
            "start_line": start_pos,
            "end_line": end_pos,
        }
