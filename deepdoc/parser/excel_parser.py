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
这个文件实现 Excel 与 CSV 解析器，负责把工作簿、工作表、表格行列以及嵌入图片解析出来，
并根据不同场景输出 HTML、Markdown 或逐行文本结果。
=====
【在项目中的角色】
它是 DeepDOC 在表格型文档场景中的主入口。
当知识库需要理解电子表格结构、把表格行展开为文本，或者提取工作表图片时，都会经过这里。
=====
【几个初学者需要知道的概念】
1. Workbook/Worksheet：工作簿与工作表，是 Excel 的基础数据结构。
2. data_only：读取公式单元格时优先取计算后的值。
3. chunk_rows：把大表按固定行数分块，避免单块内容过大。
4. LazyImage：对工作表图片做惰性包装，便于后续视觉模型补充描述。
=====
【谁调用它？】
文档解析流水线、知识库入库逻辑，以及需要把电子表格转成结构化文本的调用方会使用这里。
"""

import logging
import re
import sys
from io import BytesIO

import pandas as pd
from openpyxl import Workbook, load_workbook

from rag.nlp import find_codec
from rag.utils.lazy_image import LazyImage

# 这里的非法字符正则摘自 `openpyxl/cell/cell.py`。
ILLEGAL_CHARACTERS_RE = re.compile(r"[\000-\010]|[\013-\014]|[\016-\037]")


class RAGFlowExcelParser:
    """
    做什么：Excel 与 CSV 主解析器。
    关键参数：无。
    返回：处理结果；具体类型取决于调用上下文。
    """
    @staticmethod
    def _load_excel_to_workbook(file_like_object):
        """
        做什么：把二进制、Excel 或 CSV 输入统一加载成工作簿对象。
        关键参数：重点关注 `file_like_object`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        if isinstance(file_like_object, bytes):
            file_like_object = BytesIO(file_like_object)

        # 先读取前 4 个字节，用于判断文件类型。
        file_like_object.seek(0)
        file_head = file_like_object.read(4)
        file_like_object.seek(0)

        if not (file_head.startswith(b"PK\x03\x04") or file_head.startswith(b"\xd0\xcf\x11\xe0")):
            logging.info("Not an Excel file, converting CSV to Excel Workbook")

            try:
                file_like_object.seek(0)
                df = pd.read_csv(file_like_object, on_bad_lines="skip")
                return RAGFlowExcelParser._dataframe_to_workbook(df)

            except Exception as e_csv:
                raise Exception(f"Failed to parse CSV and convert to Excel Workbook: {e_csv}")

        try:
            return load_workbook(file_like_object, data_only=True)
        except Exception as e:
            logging.info(f"openpyxl load error: {e}, try pandas instead")
            try:
                file_like_object.seek(0)
                try:
                    dfs = pd.read_excel(file_like_object, sheet_name=None)
                    return RAGFlowExcelParser._dataframe_to_workbook(dfs)
                except Exception as ex:
                    logging.info(f"pandas with default engine load error: {ex}, try calamine instead")
                    file_like_object.seek(0)
                    df = pd.read_excel(file_like_object, engine="calamine")
                    return RAGFlowExcelParser._dataframe_to_workbook(df)
            except Exception as e_pandas:
                raise Exception(f"pandas.read_excel error: {e_pandas}, original openpyxl error: {e}")

    @staticmethod
    def _clean_dataframe(df: pd.DataFrame):
        """
        做什么：清洗 DataFrame 中不合法的字符。
        关键参数：重点关注 `df`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        def clean_string(s):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `s`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            if isinstance(s, str):
                return ILLEGAL_CHARACTERS_RE.sub(" ", s)
            return s

        return df.apply(lambda col: col.map(clean_string))

    @staticmethod
    def _fill_worksheet_from_dataframe(ws, df: pd.DataFrame):
        """
        做什么：把 DataFrame 内容逐格写入工作表。
        关键参数：重点关注 `ws`、`df`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        for col_num, column_name in enumerate(df.columns, 1):
            ws.cell(row=1, column=col_num, value=column_name)
        for row_num, row in enumerate(df.values, 2):
            for col_num, value in enumerate(row, 1):
                ws.cell(row=row_num, column=col_num, value=value)

    @staticmethod
    def _dataframe_to_workbook(df):
        """
        做什么：把单个 DataFrame 封装成工作簿。
        关键参数：重点关注 `df`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        if isinstance(df, dict) and len(df) > 1:
            return RAGFlowExcelParser._dataframes_to_workbook(df)

        df = RAGFlowExcelParser._clean_dataframe(df)
        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        RAGFlowExcelParser._fill_worksheet_from_dataframe(ws, df)
        return wb

    @staticmethod
    def _dataframes_to_workbook(dfs: dict):
        """
        做什么：把多个 DataFrame 封装成多工作表工作簿。
        关键参数：重点关注 `dfs`。
        返回：处理结果；具体类型取决于调用上下文。
        """
        wb = Workbook()
        default_sheet = wb.active
        wb.remove(default_sheet)

        for sheet_name, df in dfs.items():
            df = RAGFlowExcelParser._clean_dataframe(df)
            ws = wb.create_sheet(title=sheet_name)
            RAGFlowExcelParser._fill_worksheet_from_dataframe(ws, df)
        return wb

    @staticmethod
    def _extract_images_from_worksheet(ws, sheetname=None):
        """
        做什么：提取工作表里的嵌入图片及其坐标信息。
        关键参数：重点关注 `ws`、`sheetname`。
        返回：提取、转换或整理后的结果。
        """
        images = getattr(ws, "_images", [])
        if not images:
            return []

        raw_items = []

        for img in images:
            try:
                img_bytes = img._data()
                lazy_img = LazyImage([img_bytes])

                anchor = img.anchor
                if hasattr(anchor, "_from") and hasattr(anchor, "_to"):
                    r1, c1 = anchor._from.row + 1, anchor._from.col + 1
                    r2, c2 = anchor._to.row + 1, anchor._to.col + 1
                    if r1 == r2 and c1 == c2:
                        span = "single_cell"
                    else:
                        span = "multi_cell"
                else:
                    r1, c1 = anchor._from.row + 1, anchor._from.col + 1
                    r2, c2 = r1, c1
                    span = "single_cell"

                item = {
                    "sheet": sheetname or ws.title,
                    "image": lazy_img,
                    "image_description": "",
                    "row_from": r1,
                    "col_from": c1,
                    "row_to": r2,
                    "col_to": c2,
                    "span_type": span,
                }
                raw_items.append(item)
            except Exception:
                continue
        return raw_items

    @staticmethod
    def _get_actual_row_count(ws):
        """
        做什么：估算工作表中真正有数据的行数。
        关键参数：重点关注 `ws`。
        返回：数量或计数结果。
        """
        max_row = ws.max_row
        if not max_row:
            return 0
        if max_row <= 10000:
            return max_row

        max_col = min(ws.max_column or 1, 50)

        def row_has_data(row_idx):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `row_idx`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            for col_idx in range(1, max_col + 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                if cell.value is not None and str(cell.value).strip():
                    return True
            return False

        if not any(row_has_data(i) for i in range(1, min(101, max_row + 1))):
            return 0

        left, right = 1, max_row
        last_data_row = 1

        while left <= right:
            mid = (left + right) // 2
            found = False
            for r in range(mid, min(mid + 10, max_row + 1)):
                if row_has_data(r):
                    found = True
                    last_data_row = max(last_data_row, r)
                    break
            if found:
                left = mid + 1
            else:
                right = mid - 1

        for r in range(last_data_row, min(last_data_row + 500, max_row + 1)):
            if row_has_data(r):
                last_data_row = r

        return last_data_row

    @staticmethod
    def _get_rows_limited(ws):
        """
        做什么：在真实行数范围内读取工作表行对象。
        关键参数：重点关注 `ws`。
        返回：提取、转换或整理后的结果。
        """
        actual_rows = RAGFlowExcelParser._get_actual_row_count(ws)
        if actual_rows == 0:
            return []
        return list(ws.iter_rows(min_row=1, max_row=actual_rows))

    def html(self, fnm, chunk_rows=256):
        """
        做什么：把表格内容转换成按块拆分的 HTML 表格。
        关键参数：重点关注 `fnm`、`chunk_rows`。
        返回：解析或处理后的结果对象。
        """
        from html import escape

        file_like_object = BytesIO(fnm) if not isinstance(fnm, str) else fnm
        wb = RAGFlowExcelParser._load_excel_to_workbook(file_like_object)
        tb_chunks = []

        def _fmt(v):
            """
            做什么：这是内部辅助函数，用于为外层主流程提供局部计算或封装步骤。
            关键参数：重点关注 `v`。
            返回：处理结果；具体类型取决于调用上下文。
            """
            if v is None:
                return ""
            return str(v).strip()

        for sheetname in wb.sheetnames:
            ws = wb[sheetname]
            try:
                rows = RAGFlowExcelParser._get_rows_limited(ws)
            except Exception as e:
                logging.warning(f"Skip sheet '{sheetname}' due to rows access error: {e}")
                continue

            if not rows:
                continue

            tb_rows_0 = "<tr>"
            for t in list(rows[0]):
                tb_rows_0 += f"<th>{escape(_fmt(t.value))}</th>"
            tb_rows_0 += "</tr>"

            # rows[0] is the header; split the remaining data rows into
            # ceil(n_data / chunk_rows) chunks. Using +1 here over-counts by one
            # when the data-row count is an exact multiple of chunk_rows and emits
            # a spurious header-only chunk.
            n_data_rows = len(rows) - 1
            for chunk_i in range((n_data_rows + chunk_rows - 1) // chunk_rows):
                tb = ""
                tb += f"<table><caption>{sheetname}</caption>"
                tb += tb_rows_0
                for r in list(rows[1 + chunk_i * chunk_rows : min(1 + (chunk_i + 1) * chunk_rows, len(rows))]):
                    tb += "<tr>"
                    for i, c in enumerate(r):
                        if c.value is None:
                            tb += "<td></td>"
                        else:
                            tb += f"<td>{escape(_fmt(c.value))}</td>"
                    tb += "</tr>"
                tb += "</table>\n"
                tb_chunks.append(tb)

        return tb_chunks

    def markdown(self, fnm):
        """
        做什么：把电子表格转成 Markdown 表格字符串。
        关键参数：重点关注 `fnm`。
        返回：解析或处理后的结果对象。
        """
        import pandas as pd

        file_like_object = BytesIO(fnm) if not isinstance(fnm, str) else fnm
        try:
            file_like_object.seek(0)
            df = pd.read_excel(file_like_object)
        except Exception as e:
            logging.warning(f"Parse spreadsheet error: {e}, trying to interpret as CSV file")
            file_like_object.seek(0)
            df = pd.read_csv(file_like_object, on_bad_lines="skip")
        df = df.replace(r"^\s*$", "", regex=True)
        return df.to_markdown(index=False)

    def __call__(self, fnm):
        """
        做什么：把工作表逐行展开为适合检索的文本行列表。
        关键参数：重点关注 `fnm`。
        返回：解析或处理后的结果对象。
        """
        file_like_object = BytesIO(fnm) if not isinstance(fnm, str) else fnm
        wb = RAGFlowExcelParser._load_excel_to_workbook(file_like_object)

        res = []
        for sheetname in wb.sheetnames:
            ws = wb[sheetname]
            try:
                rows = RAGFlowExcelParser._get_rows_limited(ws)
            except Exception as e:
                logging.warning(f"Skip sheet '{sheetname}' due to rows access error: {e}")
                continue
            if not rows:
                continue
            ti = list(rows[0])
            for r in list(rows[1:]):
                fields = []
                for i, c in enumerate(r):
                    if c.value is None or str(c.value).strip() == "":
                        continue
                    t = str(ti[i].value) if i < len(ti) else ""
                    t += ("：" if t else "") + str(c.value)
                    fields.append(t)
                if not fields:
                    continue
                line = "; ".join(fields)
                if sheetname.lower().find("sheet") < 0:
                    line += " ——" + sheetname
                res.append(line)
        return res

    @staticmethod
    def row_number(fnm, binary):
        """
        做什么：统计 Excel、CSV 或 TXT 的行数。
        关键参数：重点关注 `fnm`、`binary`。
        返回：数量或计数结果。
        """
        if fnm.split(".")[-1].lower().find("xls") >= 0:
            wb = RAGFlowExcelParser._load_excel_to_workbook(BytesIO(binary))
            total = 0

            for sheetname in wb.sheetnames:
                try:
                    ws = wb[sheetname]
                    total += RAGFlowExcelParser._get_actual_row_count(ws)
                except Exception as e:
                    logging.warning(f"Skip sheet '{sheetname}' due to rows access error: {e}")
                    continue
            return total

        if fnm.split(".")[-1].lower() in ["csv", "txt"]:
            encoding = find_codec(binary)
            txt = binary.decode(encoding, errors="ignore")
            return len(txt.split("\n"))


if __name__ == "__main__":
    psr = RAGFlowExcelParser()
    psr(sys.argv[1])
