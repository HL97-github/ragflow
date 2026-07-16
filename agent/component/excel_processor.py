#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

"""
================================================================================
ExcelProcessor 组件（读取、合并、整理并导出 Excel/CSV 数据）
================================================================================

【这个文件是干什么的？】
  定义 ExcelProcessor 节点，负责读取上传的 Excel/CSV 文件，把表格解析成结构化数据，
  支持多文件合并、数据展示、简单转换，以及再导出为 Excel 或 CSV。

【在项目中的角色】
  - 它是 Agent 工作流里专门处理表格文件的组件，承担“文件内容 <-> 结构化数据”之间的
    转换职责。
  - 对上游来说，它把文件引用转成可读的数据；对下游来说，它也能把整理后的数据重新输出
    成附件文件。

【几个初学者需要知道的概念】
  - `DataFrame`：Pandas 的表格对象，类似内存中的电子表格。
  - `sheet`：Excel 工作表。一个 `.xlsx` 文件里可以有多个 sheet。
  - `merge_strategy`：多表合并策略，`concat` 是上下拼接，`join` 是按某列关联。
  - 这里的 `transform` 更像“把输入数据整理成 DataFrame/Markdown 形式”，并没有执行
    真正的 LLM 推理改写。

【谁调用它？】
  - 由 Agent 画布运行时调用 `_invoke()`。
  - 上游常见来源是用户上传文件、文件节点或其他产出附件引用的节点；下游读取它的 `data`、
    `summary`、`markdown` 或附件输出。
================================================================================
"""

import logging
import os
from abc import ABC
from io import BytesIO

import pandas as pd

from agent.component.base import ComponentBase, ComponentParamBase
from api.db.services.file_service import FileService
from api.utils.api_utils import timeout
from common import settings
from common.misc_utils import get_uuid


class ExcelProcessorParam(ComponentParamBase):
    """
    ExcelProcessor 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        # 输入配置
        self.input_files = []  # 指向已上传文件的变量引用
        self.operation = "read"  # 可选：read、merge、transform、output

        # 处理选项
        self.sheet_selection = "all"  # all、first，或逗号分隔的工作表名称
        self.merge_strategy = "concat"  # concat 或 join
        self.join_on = ""  # join 操作使用的列名

        # 转换选项（当前主要用于指定待处理数据）
        self.transform_instructions = ""
        self.transform_data = ""  # 指向待转换数据的变量引用

        # 输出选项
        self.output_format = "xlsx"  # xlsx 或 csv
        self.output_filename = "output"

        # 组件输出
        self.outputs = {"data": {"type": "object", "value": {}}, "summary": {"type": "str", "value": ""}, "markdown": {"type": "str", "value": ""}}

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.operation, "[ExcelProcessor] Operation", ["read", "merge", "transform", "output"])
        self.check_valid_value(self.output_format, "[ExcelProcessor] Output format", ["xlsx", "csv"])
        return True


class ExcelProcessor(ComponentBase, ABC):
    """
    RAGFlow Agent 使用的 Excel 处理组件。

    支持的操作：
    - read：把 Excel 文件解析成结构化数据
    - merge：合并多个 Excel 文件/工作表
    - transform：整理并展示输入数据
    - output：生成 Excel 文件输出
    """

    component_name = "ExcelProcessor"

    def get_input_form(self) -> dict[str, dict]:
        """定义组件的输入表单。"""
        res = {}
        for ref in self._param.input_files or []:
            for k, o in self.get_input_elements_from_text(ref).items():
                res[k] = {"name": o.get("name", ""), "type": "file"}
        if self._param.transform_data:
            for k, o in self.get_input_elements_from_text(self._param.transform_data).items():
                res[k] = {"name": o.get("name", ""), "type": "object"}
        return res

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("ExcelProcessor processing"):
            return

        operation = self._param.operation.lower()

        if operation == "read":
            self._read_excels()
        elif operation == "merge":
            self._merge_excels()
        elif operation == "transform":
            self._transform_data()
        elif operation == "output":
            self._output_excel()
        else:
            self.set_output("summary", f"Unknown operation: {operation}")

    def _get_file_content(self, file_ref: str) -> tuple[bytes, str]:
        """
        根据变量引用获取文件内容。
        返回 `(文件字节, 文件名)`。
        """
        value = self._canvas.get_variable_value(file_ref)
        if value is None:
            return None, None

        # 兼容不同的变量值格式
        if isinstance(value, dict):
            # 来自 Begin/UserFillUp 等组件的文件引用
            file_id = value.get("id") or value.get("file_id")
            created_by = value.get("created_by") or self._canvas.get_tenant_id()
            filename = value.get("name") or value.get("filename", "unknown.xlsx")
            if file_id:
                content = FileService.get_blob(created_by, file_id)
                return content, filename
        elif isinstance(value, list) and len(value) > 0:
            # 文件引用列表：当前只取第一个
            return self._get_file_content_from_list(value[0])
        elif isinstance(value, str):
            # 可能是 base64 数据，也可能是路径字符串
            if value.startswith("data:"):
                import base64

                # 提取 base64 正文
                _, encoded = value.split(",", 1)
                return base64.b64decode(encoded), "uploaded.xlsx"

        return None, None

    def _get_file_content_from_list(self, item) -> tuple[bytes, str]:
        """从列表项里提取文件内容。"""
        if isinstance(item, dict):
            return self._get_file_content(item)
        return None, None

    def _parse_excel_to_dataframes(self, content: bytes, filename: str) -> dict[str, pd.DataFrame]:
        """把 Excel 内容解析成 DataFrame 字典（每个 sheet 对应一个）。"""
        try:
            excel_file = BytesIO(content)

            if filename.lower().endswith(".csv"):
                df = pd.read_csv(excel_file)
                return {"Sheet1": df}
            else:
                # 读取全部工作表
                xlsx = pd.ExcelFile(excel_file, engine="openpyxl")
                sheet_selection = self._param.sheet_selection

                if sheet_selection == "all":
                    sheets_to_read = xlsx.sheet_names
                elif sheet_selection == "first":
                    sheets_to_read = [xlsx.sheet_names[0]] if xlsx.sheet_names else []
                else:
                    # 逗号分隔的工作表名称
                    requested = [s.strip() for s in sheet_selection.split(",")]
                    sheets_to_read = [s for s in requested if s in xlsx.sheet_names]

                dfs = {}
                for sheet in sheets_to_read:
                    dfs[sheet] = pd.read_excel(xlsx, sheet_name=sheet)
                return dfs

        except Exception as e:
            logging.error(f"Error parsing Excel file {filename}: {e}")
            return {}

    def _read_excels(self):
        """读取并解析 Excel 文件，输出结构化数据。"""
        all_data = {}
        summaries = []
        markdown_parts = []

        for file_ref in self._param.input_files or []:
            if self.check_if_canceled("ExcelProcessor reading"):
                return

            # 读取变量值
            value = self._canvas.get_variable_value(file_ref)
            self.set_input_value(file_ref, str(value)[:200] if value else "")

            if value is None:
                continue

            # 读取文件内容
            content, filename = self._get_file_content(file_ref)
            if content is None:
                continue

            # 解析 Excel
            dfs = self._parse_excel_to_dataframes(content, filename)

            for sheet_name, df in dfs.items():
                key = f"{filename}_{sheet_name}" if len(dfs) > 1 else filename
                all_data[key] = df.to_dict(orient="records")

                # 生成摘要
                summaries.append(f"**{key}**: {len(df)} rows, {len(df.columns)} columns ({', '.join(df.columns.tolist()[:5])}{'...' if len(df.columns) > 5 else ''})")

                # 生成 Markdown 表格预览
                markdown_parts.append(f"### {key}\n\n{df.head(10).to_markdown(index=False)}\n")

        # 写入输出
        self.set_output("data", all_data)
        self.set_output("summary", "\n".join(summaries) if summaries else "No Excel files found")
        self.set_output("markdown", "\n\n".join(markdown_parts) if markdown_parts else "No data")

    def _merge_excels(self):
        """把多个 Excel 文件/工作表合并成一个结果。"""
        all_dfs = []

        for file_ref in self._param.input_files or []:
            if self.check_if_canceled("ExcelProcessor merging"):
                return

            value = self._canvas.get_variable_value(file_ref)
            self.set_input_value(file_ref, str(value)[:200] if value else "")

            if value is None:
                continue

            content, filename = self._get_file_content(file_ref)
            if content is None:
                continue

            dfs = self._parse_excel_to_dataframes(content, filename)
            all_dfs.extend(dfs.values())

        if not all_dfs:
            self.set_output("data", {})
            self.set_output("summary", "No data to merge")
            return

        # 按配置的合并策略执行
        if self._param.merge_strategy == "concat":
            merged_df = pd.concat(all_dfs, ignore_index=True)
        elif self._param.merge_strategy == "join" and self._param.join_on:
            # 按指定列做关联
            merged_df = all_dfs[0]
            for df in all_dfs[1:]:
                merged_df = merged_df.merge(df, on=self._param.join_on, how="outer")
        else:
            merged_df = pd.concat(all_dfs, ignore_index=True)

        self.set_output("data", {"merged": merged_df.to_dict(orient="records")})
        self.set_output("summary", f"Merged {len(all_dfs)} sources into {len(merged_df)} rows, {len(merged_df.columns)} columns")
        self.set_output("markdown", merged_df.head(20).to_markdown(index=False))

    def _transform_data(self):
        """根据输入数据整理出结构化结果和可展示内容。"""
        # 读取待处理的数据引用
        transform_ref = self._param.transform_data
        if not transform_ref:
            self.set_output("summary", "No transform data reference provided")
            return

        data = self._canvas.get_variable_value(transform_ref)
        self.set_input_value(transform_ref, str(data)[:300] if data else "")

        if data is None:
            self.set_output("summary", "Transform data is empty")
            return

        # 转成 DataFrame 或其他统一结构
        if isinstance(data, dict):
            # 可能是 {"sheet": [rows]} 这样的多工作表格式
            if all(isinstance(v, list) for v in data.values()):
                # 多个工作表
                all_markdown = []
                for sheet_name, rows in data.items():
                    df = pd.DataFrame(rows)
                    all_markdown.append(f"### {sheet_name}\n\n{df.to_markdown(index=False)}")
                self.set_output("data", data)
                self.set_output("markdown", "\n\n".join(all_markdown))
            else:
                df = pd.DataFrame([data])
                self.set_output("data", df.to_dict(orient="records"))
                self.set_output("markdown", df.to_markdown(index=False))
        elif isinstance(data, list):
            df = pd.DataFrame(data)
            self.set_output("data", df.to_dict(orient="records"))
            self.set_output("markdown", df.to_markdown(index=False))
        else:
            self.set_output("data", {"raw": str(data)})
            self.set_output("markdown", str(data))

        self.set_output("summary", "Transformed data ready for processing")

    def _output_excel(self):
        """把数据重新生成 Excel/CSV 文件。"""
        # 从 transform_data 指向的变量里读取数据
        transform_ref = self._param.transform_data
        if not transform_ref:
            self.set_output("summary", "No data reference for output")
            return

        data = self._canvas.get_variable_value(transform_ref)
        self.set_input_value(transform_ref, str(data)[:300] if data else "")

        if data is None:
            self.set_output("summary", "No data to output")
            return

        try:
            # 先准备 DataFrame
            if isinstance(data, dict):
                if all(isinstance(v, list) for v in data.values()):
                    # 多工作表格式
                    dfs = {k: pd.DataFrame(v) for k, v in data.items()}
                else:
                    dfs = {"Sheet1": pd.DataFrame([data])}
            elif isinstance(data, list):
                dfs = {"Sheet1": pd.DataFrame(data)}
            else:
                self.set_output("summary", "Invalid data format for Excel output")
                return

            # 生成输出文件内容
            doc_id = get_uuid()

            if self._param.output_format == "csv":
                # CSV 只输出第一个工作表
                first_df = list(dfs.values())[0]
                binary_content = first_df.to_csv(index=False).encode("utf-8")
                filename = f"{self._param.output_filename}.csv"
            else:
                # 生成 Excel 输出
                excel_io = BytesIO()
                with pd.ExcelWriter(excel_io, engine="openpyxl") as writer:
                    for sheet_name, df in dfs.items():
                        # 清洗工作表名（最长 31 个字符，避免非法字符）
                        safe_name = sheet_name[:31].replace("/", "_").replace("\\", "_")
                        df.to_excel(writer, sheet_name=safe_name, index=False)
                excel_io.seek(0)
                binary_content = excel_io.read()
                filename = f"{self._param.output_filename}.xlsx"

            # 存入对象存储
            settings.STORAGE_IMPL.put(self._canvas._tenant_id, doc_id, binary_content)

            # 写入附件输出
            self.set_output("attachment", {"doc_id": doc_id, "format": self._param.output_format, "file_name": filename})

            total_rows = sum(len(df) for df in dfs.values())
            self.set_output("summary", f"Generated {filename} with {len(dfs)} sheet(s), {total_rows} total rows")
            self.set_output("data", {k: v.to_dict(orient="records") for k, v in dfs.items()})

            logging.info(f"ExcelProcessor: Generated {filename} as {doc_id}")

        except Exception as e:
            logging.error(f"ExcelProcessor output error: {e}")
            self.set_output("summary", f"Error generating output: {str(e)}")

    def thoughts(self) -> str:
        """返回展示在 UI 上的组件状态说明。"""
        op = self._param.operation
        if op == "read":
            return "Reading Excel files..."
        elif op == "merge":
            return "Merging Excel data..."
        elif op == "transform":
            return "Transforming data..."
        elif op == "output":
            return "Generating Excel output..."
        return "Processing Excel..."
