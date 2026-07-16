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
Google Scholar 学术搜索工具
================================================================================

【这个文件是干什么的？】
这个文件封装 Google Scholar 的论文检索能力，用于按主题查找学术文献。
【在项目中的角色】
它是科研场景下的学术搜索工具，适合快速搜集论文标题、作者和摘要。
【几个初学者需要知道的概念】
- `scholarly.search_pubs()` 返回惰性生成器。
- 工具会把结果一次性截断到 `top_n`，避免重复消费生成器。
- 可按相关性或日期排序。
【谁调用它？】
通常由学术研究 Agent、文献调研工作流，或 LLM 在需要查学术资料时调用。
================================================================================
"""

import itertools
import logging
import os
import time
from abc import ABC
from scholarly import scholarly
from agent.tools.base import ToolMeta, ToolParamBase, ToolBase
from common.connection_utils import timeout


class GoogleScholarParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "google_scholar_search",
            "description": """Google Scholar provides a simple way to broadly search for scholarly literature. From one place, you can search across many disciplines and sources: articles, theses, books, abstracts and court opinions, from academic publishers, professional societies, online repositories, universities and other web sites. Google Scholar helps you find relevant work across the world of scholarly research.""",
            "parameters": {
                "query": {
                    "type": "string",
                    "description": "The search keyword to execute with Google Scholar. The keywords should be the most important words/terms(includes synonyms) from the original request.",
                    "default": "{sys.query}",
                    "required": True,
                }
            },
        }
        super().__init__()
        self.top_n = 12
        self.sort_by = "relevance"
        self.year_low = None
        self.year_high = None
        self.patents = True

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_positive_integer(self.top_n, "Top N")
        self.check_valid_value(self.sort_by, "GoogleScholar Sort_by", ["date", "relevance"])
        self.check_boolean(self.patents, "Whether or not to include patents, defaults to True")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"query": {"name": "Query", "type": "line"}}


class GoogleScholar(ToolBase, ABC):
    """实现 `GoogleScholar` 相关功能。"""
    component_name = "GoogleScholar"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 12)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("GoogleScholar processing"):
            return

        if not kwargs.get("query"):
            self.set_output("formalized_content", "")
            # 同时重置 json 输出，否则复用同一实例时会残留上一次成功调用的旧结果。
            self.set_output("json", [])
            return ""

        last_e = ""
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("GoogleScholar processing"):
                return

            try:
                scholar_client = scholarly.search_pubs(kwargs["query"], patents=self._param.patents, year_low=self._param.year_low, year_high=self._param.year_high, sort_by=self._param.sort_by)

                if self.check_if_canceled("GoogleScholar processing"):
                    return

                # `search_pubs` 返回的是惰性生成器，这里一次性最多取出 `top_n` 条，
                # 这样既能保证数量上限，也能让 `_retrieve_chunks` 和 `json` 输出复用
                # 同一批结果；否则迭代两次后，第二次通常就拿不到内容了。
                results = list(itertools.islice(scholar_client, self._param.top_n))

                self._retrieve_chunks(
                    results,
                    get_title=lambda r: r["bib"]["title"],
                    get_url=lambda r: r["pub_url"],
                    get_content=lambda r: "\n author: " + ",".join(r["bib"]["author"]) + "\n Abstract: " + r["bib"].get("abstract", "no abstract"),
                )
                self.set_output("json", results)
                return self.output("formalized_content")
            except Exception as e:
                if self.check_if_canceled("GoogleScholar processing"):
                    return

                last_e = e
                logging.exception(f"GoogleScholar error: {e}")
                time.sleep(self._param.delay_after_error)

        if last_e:
            self.set_output("_ERROR", str(last_e))
            return f"GoogleScholar error: {last_e}"

        assert False, self.output()

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Looking for scholarly papers on `{}`,” prioritising reputable sources.".format(self.get_input().get("query", "-_-!"))
