#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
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
Message 消息输出与文档导出组件
================================================================================

【这个文件是干什么的？】
  定义 `Message` 节点。它负责把上游变量渲染成最终文本，支持流式输出、Jinja2 模板、
  下载附件信息提取、内容导出为 Markdown/HTML/PDF/DOCX/XLSX，以及把最终回答写入记忆。

【在项目中的角色】
  - 它通常是用户最终看到的回答出口。
  - 也是工作流里把“结构化中间结果”转换成“可展示内容”的最后一层。

【几个初学者需要知道的概念】
  - 如果上游输出是生成器，`Message` 可以边消费边把 token 向前端流式发送。
  - 下载信息会单独提取到 `downloads`，避免和正文内容混在一起。
  - 导出文档时会先清理 `<think>` 推理痕迹，避免泄露模型思维链。

【谁调用它？】
  - `agent.canvas.Canvas` 在节点调度过程中执行。
================================================================================
"""
import asyncio

try:
    import nest_asyncio

    nest_asyncio.apply()
except Exception:
    pass
import inspect
import json
import os
import random
import re
import logging
import tempfile
from functools import partial
from typing import Any

from agent.component.base import ComponentBase, ComponentParamBase
from jinja2.sandbox import SandboxedEnvironment

_jinja2_sandbox = SandboxedEnvironment()

from common.connection_utils import timeout
from common.misc_utils import get_uuid
from common import settings

from api.db.joint_services.memory_message_service import queue_save_to_memory_task


class MessageParam(ComponentParamBase):
    """
    Message 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.content = []
        self.stream = True
        self.output_format = None  # 默认导出格式。
        self.auto_play = False
        self.outputs = {"content": {"type": "str"}, "downloads": {"type": "list"}}

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_empty(self.content, "[Message] Content")
        self.check_boolean(self.stream, "[Message] stream")
        return True


class Message(ComponentBase):
    """实现 `Message` 相关功能。"""
    component_name = "Message"

    @staticmethod
    def _is_download_info(value: Any) -> bool:
        """判断`download info`。"""
        return isinstance(value, dict) and all(key in value for key in ("doc_id", "filename", "mime_type"))

    @staticmethod
    def _download_info_includes_content(value: Any) -> bool:
        """处理 `_download_info_includes_content` 相关逻辑。"""
        return isinstance(value, dict) and bool(value.get("include_download_info_in_content"))

    @staticmethod
    def _normalize_download_info(value: Any) -> Any:
        """归一化内部输入数据。"""
        if isinstance(value, list):
            return [Message._normalize_download_info(item) for item in value]

        if not isinstance(value, dict):
            return value

        normalized = value.copy()
        normalized.pop("include_download_info_in_content", None)
        return normalized

    def _extract_downloads(self, value: Any) -> list[dict[str, Any]]:
        """处理 `_extract_downloads` 相关逻辑。"""
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except Exception:
                return []

        if self._is_download_info(value):
            return [value]

        if isinstance(value, list) and all(self._is_download_info(item) for item in value):
            return value

        return []

    def _stringify_message_value(
        self,
        value: Any,
        delimiter: str = None,
        downloads: list[dict[str, Any]] | None = None,
        fallback_to_str: bool = False,
    ) -> str:
        """处理 `_stringify_message_value` 相关逻辑。"""
        extracted_downloads = self._extract_downloads(value)
        if extracted_downloads:
            if downloads is not None:
                downloads.extend(self._normalize_download_info(item) for item in extracted_downloads)
            if any(self._download_info_includes_content(item) for item in extracted_downloads):
                if isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except Exception:
                        return value
                try:
                    return json.dumps(self._normalize_download_info(value), ensure_ascii=False)
                except Exception:
                    if fallback_to_str:
                        return str(value)
                    return ""
            return ""

        if value is None:
            return ""

        if isinstance(value, list) and delimiter:
            return delimiter.join([str(vv) for vv in value])

        if isinstance(value, str):
            return value

        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            if fallback_to_str:
                return str(value)
            return ""

    def get_input_elements(self) -> dict[str, Any]:
        """获取`input elements`。"""
        return self.get_input_elements_from_text("".join(self._param.content))

    def get_kwargs(
        self,
        script: str,
        kwargs: dict = {},
        delimiter: str = None,
        downloads: list[dict[str, Any]] | None = None,
    ) -> tuple[str, dict[str, str | list | Any]]:
        """获取`kwargs`。"""
        for k, v in self.get_input_elements_from_text(script).items():
            if k in kwargs:
                continue
            v = v["value"]
            if v is None:
                v = ""
            ans = ""
            if isinstance(v, partial):
                iter_obj = v()
                if inspect.isasyncgen(iter_obj):
                    ans = asyncio.run(self._consume_async_gen(iter_obj))
                else:
                    for t in iter_obj:
                        ans += t
            else:
                ans = self._stringify_message_value(v, delimiter, downloads)
            if not ans:
                ans = ""
            kwargs[k] = ans
            self.set_input_value(k, ans)

        _kwargs = {}
        for n, v in kwargs.items():
            _n = re.sub("[@:.]", "_", n)
            script = re.sub(r"\{%s\}" % re.escape(n), _n, script)
            _kwargs[_n] = v
        return script, _kwargs

    async def _consume_async_gen(self, agen):
        """处理 `_consume_async_gen` 相关逻辑。"""
        buf = ""
        async for t in agen:
            buf += t
        return buf

    async def _stream(self, rand_cnt: str):
        """处理 `_stream` 相关逻辑。"""
        s = 0
        all_content = ""
        cache = {}
        downloads = []
        for r in re.finditer(self.variable_ref_patt, rand_cnt, flags=re.DOTALL):
            if self.check_if_canceled("Message streaming"):
                return

            all_content += rand_cnt[s : r.start()]
            yield rand_cnt[s : r.start()]
            s = r.end()
            exp = r.group(1)
            if exp in cache:
                yield cache[exp]
                all_content += cache[exp]
                continue

            v = self._canvas.get_variable_value(exp)
            if v is None:
                v = ""
            if isinstance(v, partial):
                cnt = ""
                iter_obj = v()
                if inspect.isasyncgen(iter_obj):
                    async for t in iter_obj:
                        if self.check_if_canceled("Message streaming"):
                            return

                        all_content += t
                        cnt += t
                        yield t
                else:
                    for t in iter_obj:
                        if self.check_if_canceled("Message streaming"):
                            return

                        all_content += t
                        cnt += t
                        yield t
                self.set_input_value(exp, cnt)
                continue
            elif inspect.isawaitable(v):
                v = await v
            v = self._stringify_message_value(v, downloads=downloads, fallback_to_str=True)
            yield v
            self.set_input_value(exp, v)
            all_content += v
            cache[exp] = v

        if s < len(rand_cnt):
            if self.check_if_canceled("Message streaming"):
                return

            all_content += rand_cnt[s:]
            yield rand_cnt[s:]

        self.set_output("downloads", downloads)
        self.set_output("content", all_content)
        self._convert_content(all_content)
        await self._save_to_memory(all_content)

    def _is_jinjia2(self, content: str) -> bool:
        """判断`jinjia2`。"""
        patt = [r"\{%.*%\}", "{{", "}}"]
        return any([re.search(p, content) for p in patt])

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Message processing"):
            return

        rand_cnt = random.choice(self._param.content)
        if self._param.stream and not self._is_jinjia2(rand_cnt):
            self.set_output("content", partial(self._stream, rand_cnt))
            return

        downloads = []
        rand_cnt, kwargs = self.get_kwargs(rand_cnt, kwargs, downloads=downloads)
        template = _jinja2_sandbox.from_string(rand_cnt)
        try:
            content = template.render(kwargs)
        except Exception as e:
            logging.warning(f"Jinja2 template rendering failed: {e}")
            content = rand_cnt  # fallback to unrendered content

        if self.check_if_canceled("Message processing"):
            return

        for n, v in kwargs.items():
            if v is not None:
                content = re.sub(n, str(v), content)

        self.set_output("downloads", downloads)
        self.set_output("content", content)
        self._convert_content(content)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._save_to_memory(content))
        else:
            asyncio.run_coroutine_threadsafe(self._save_to_memory(content), loop)

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return ""

    def _parse_markdown_table_lines(self, table_lines: list):
        """
        把 Markdown 表格文本解析成 `pandas.DataFrame`。

        参数：
            table_lines: Markdown 表格的各行文本，不包含 `|---|---|` 这类分隔线。

        返回：
            解析成功时返回 `DataFrame`，失败时返回 `None`。
        """
        import pandas as pd

        if not table_lines:
            return None

        rows = []
        headers = None

        def _coerce_excel_cell_type(cell: str):
            # 在安全前提下把 Markdown 单元格转成原生数字类型，这样导出的 Excel
            # 会得到真正的数值单元格，而不是纯文本。
            """处理 `_coerce_excel_cell_type` 相关逻辑。"""
            if not isinstance(cell, str):
                return cell

            value = cell.strip()
            if value == "":
                return ""

            # 类似 "00123" 的值必须保留成文本，避免前导零丢失。
            if re.match(r"^[+-]?0\d+$", value):
                return cell

            # 支持 `1,234` / `1,234.56` 这类带千分位分隔符的写法。
            numeric_candidate = value
            if re.match(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$", value):
                numeric_candidate = value.replace(",", "")

            if re.match(r"^[+-]?\d+$", numeric_candidate):
                try:
                    return int(numeric_candidate)
                except ValueError:
                    return cell

            if re.match(r"^[+-]?(\d+\.\d+|\d+\.|\.\d+)([eE][+-]?\d+)?$", numeric_candidate) or re.match(r"^[+-]?\d+[eE][+-]?\d+$", numeric_candidate):
                try:
                    return float(numeric_candidate)
                except ValueError:
                    return cell

            return cell

        for line in table_lines:
            # 按 `|` 分列，并清理单元格首尾空白。
            cells = [cell.strip() for cell in line.split("|")]
            # 去掉因首尾 `|` 拆分出来的空元素。
            cells = [c for c in cells if c]

            if headers is None:
                headers = cells
            else:
                cells = [_coerce_excel_cell_type(c) for c in cells]
                rows.append(cells)

        if headers and rows:
            # 确保每一行的列数与表头一致。
            normalized_rows = []
            for row in rows:
                while len(row) < len(headers):
                    row.append("")
                normalized_rows.append(row[: len(headers)])

            return pd.DataFrame(normalized_rows, columns=headers)

        return None

    @staticmethod
    def _strip_thinking(content: str) -> str:
        """在文档导出前移除 `<think>...</think>` 推理片段。

        推理模型（例如 DeepSeek-R1、OpenAI o1）可能把思维链包在 `<think>` 标签里，
        这些内容不应泄露到导出的 Word/PDF/Excel 文档中。
        """
        if not isinstance(content, str) or not content:
            return content
        # 先去掉完整的 think 块（DOTALL 让正则也能跨行匹配）。
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
        # 再处理未闭合的 `<think>` 起始标签及其后续内容。
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL)
        # 最后清理残留的独立标签。
        cleaned = re.sub(r"</?think>", "", cleaned)
        # 折叠清理后可能留下的过多空行。
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _convert_content(self, content):
        """转换`content`。"""
        if not self._param.output_format:
            return

        content = self._strip_thinking(content)
        import pypandoc

        doc_id = get_uuid()

        if self._param.output_format.lower() not in {"markdown", "html", "pdf", "docx", "xlsx"}:
            self._param.output_format = "markdown"

        try:
            if self._param.output_format in {"markdown", "html"}:
                if isinstance(content, str):
                    converted = pypandoc.convert_text(
                        content,
                        to=self._param.output_format,
                        format="markdown",
                    )
                else:
                    converted = pypandoc.convert_file(
                        content,
                        to=self._param.output_format,
                        format="markdown",
                    )

                binary_content = converted.encode("utf-8")

            elif self._param.output_format == "xlsx":
                import pandas as pd
                from io import BytesIO

                # 调试日志：记录正在解析的内容概况。
                logging.info(f"XLSX Parser: Content length={len(content) if content else 0}, first 500 chars: {content[:500] if content else 'None'}")

                # 尽量解析内容中的全部 Markdown 表格，每张表写入一个独立工作表。
                tables = []  # 形如 `(sheet_name, dataframe)` 的列表。

                if isinstance(content, str):
                    lines = content.strip().split("\n")
                    logging.info(f"XLSX Parser: Total lines={len(lines)}, lines starting with '|': {sum(1 for line in lines if line.strip().startswith('|'))}")
                    current_table_lines = []
                    current_table_title = None
                    pending_title = None
                    in_table = False
                    table_count = 0

                    for i, line in enumerate(lines):
                        stripped = line.strip()

                        # 识别潜在的表格标题，例如 "Table 1:"、"## Table" 或标题行。
                        if not in_table and stripped and not stripped.startswith("|"):
                            lower_stripped = stripped.lower()
                            if lower_stripped.startswith("table") or stripped.startswith("#") or ":" in stripped:
                                pending_title = stripped.lstrip("#").strip()

                        if stripped.startswith("|") and "|" in stripped[1:]:
                            # 跳过 `|---|---|` 这类分隔线。
                            cleaned = stripped.replace(" ", "").replace("|", "").replace("-", "").replace(":", "")
                            if cleaned == "":
                                continue

                            if not in_table:
                                # 开始记录一张新表。
                                in_table = True
                                current_table_lines = []
                                current_table_title = pending_title
                                pending_title = None

                            current_table_lines.append(stripped)

                        elif in_table and not stripped.startswith("|"):
                            # 当前表结束，尝试落成 DataFrame。
                            if current_table_lines:
                                df = self._parse_markdown_table_lines(current_table_lines)
                                if df is not None and not df.empty:
                                    table_count += 1
                                    if current_table_title:
                                        # 工作表名称既要清理非法字符，也要满足长度限制。
                                        sheet_name = current_table_title[:31]
                                        sheet_name = sheet_name.replace("/", "_").replace("\\", "_").replace("*", "").replace("?", "").replace("[", "").replace("]", "").replace(":", "")
                                    else:
                                        sheet_name = f"Table_{table_count}"
                                    tables.append((sheet_name, df))

                            # 为下一张表重置状态。
                            in_table = False
                            current_table_lines = []
                            current_table_title = None

                            # 当前非表格行也可能是下一张表的标题。
                            if stripped:
                                lower_stripped = stripped.lower()
                                if lower_stripped.startswith("table") or stripped.startswith("#") or ":" in stripped:
                                    pending_title = stripped.lstrip("#").strip()

                    # 如果内容恰好以表格结尾，循环结束后还要补一次保存。
                    if in_table and current_table_lines:
                        df = self._parse_markdown_table_lines(current_table_lines)
                        if df is not None and not df.empty:
                            table_count += 1
                            if current_table_title:
                                sheet_name = current_table_title[:31]
                                sheet_name = sheet_name.replace("/", "_").replace("\\", "_").replace("*", "").replace("?", "").replace("[", "").replace("]", "").replace(":", "")
                            else:
                                sheet_name = f"Table_{table_count}"
                            tables.append((sheet_name, df))

                # 如果没有识别到表格，就把原始内容写入单个工作表作为兜底。
                if not tables:
                    df = pd.DataFrame({"Content": [content if content else ""]})
                    tables = [("Data", df)]

                # 把所有表格分别写入 Excel 的不同工作表。
                excel_io = BytesIO()
                with pd.ExcelWriter(excel_io, engine="openpyxl") as writer:
                    used_names = set()
                    for sheet_name, df in tables:
                        # Excel 工作表名必须唯一，这里自动补后缀。
                        original_name = sheet_name
                        counter = 1
                        while sheet_name in used_names:
                            suffix = f"_{counter}"
                            sheet_name = original_name[: 31 - len(suffix)] + suffix
                            counter += 1
                        used_names.add(sheet_name)
                        df.to_excel(writer, sheet_name=sheet_name, index=False)

                excel_io.seek(0)
                binary_content = excel_io.read()

                logging.info(f"Generated Excel with {len(tables)} sheet(s): {[t[0] for t in tables]}")

            else:  # pdf、docx 走 Pandoc 文件导出分支。
                with tempfile.NamedTemporaryFile(suffix=f".{self._param.output_format}", delete=False) as tmp:
                    tmp_name = tmp.name

                try:
                    if isinstance(content, str):
                        pypandoc.convert_text(
                            content,
                            to=self._param.output_format,
                            format="markdown",
                            outputfile=tmp_name,
                        )
                    else:
                        pypandoc.convert_file(
                            content,
                            to=self._param.output_format,
                            format="markdown",
                            outputfile=tmp_name,
                        )

                    with open(tmp_name, "rb") as f:
                        binary_content = f.read()

                finally:
                    if os.path.exists(tmp_name):
                        os.remove(tmp_name)

            settings.STORAGE_IMPL.put(self._canvas._tenant_id, doc_id, binary_content)
            self.set_output("attachment", {"doc_id": doc_id, "format": self._param.output_format, "file_name": f"{doc_id[:8]}.{self._param.output_format}"})

            logging.info(f"Converted content uploaded as {doc_id} (format={self._param.output_format})")

        except Exception as e:
            logging.error(f"Error converting content to {self._param.output_format}: {e}")

    async def _save_to_memory(self, content):
        """保存`to memory`。"""
        if not hasattr(self._param, "memory_ids") or not self._param.memory_ids:
            return True, "No memory selected."

        user_id = self._param.user_id if hasattr(self._param, "user_id") else ""
        if user_id:
            import re

            # 如果是变量表达式，则先从 Canvas 中解析真实用户 ID。
            if re.match(r"^{.*}$", user_id):
                user_id = self._canvas.get_variable_value(user_id)

        message_dict = {"user_id": user_id, "agent_id": self._canvas._id, "session_id": self._canvas.task_id, "user_input": self._canvas.get_sys_query(), "agent_response": content}
        return await queue_save_to_memory_task(self._param.memory_ids, message_dict)
