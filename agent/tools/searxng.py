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
SearXNG 元搜索工具
================================================================================

【这个文件是干什么的？】
这个文件封装对 SearXNG 实例的调用，为 Agent 提供可自托管的聚合搜索能力。
【在项目中的角色】
它适合私有化部署场景下的联网搜索，能从多个搜索源聚合结果。
【几个初学者需要知道的概念】
- SearXNG 是隐私友好的元搜索引擎。
- 这里要求传入用户自己的实例地址。
- 调用前会做 URL 安全校验并固定 DNS，防止 SSRF 与 DNS rebinding。
【谁调用它？】
通常由私有部署环境中的搜索 Agent、企业工作流，或 LLM 在可用时作为联网搜索后端调用。
================================================================================
"""

import logging
import os
import time
from abc import ABC
import requests
from agent.tools.base import ToolMeta, ToolParamBase, ToolBase
from common.connection_utils import timeout
from common.ssrf_guard import assert_url_is_safe, pin_dns


class SearXNGParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "searxng_search",
            "description": "SearXNG is a privacy-focused metasearch engine that aggregates results from multiple search engines without tracking users. It provides comprehensive web search capabilities.",
            "parameters": {
                "query": {
                    "type": "string",
                    "description": "The search keywords to execute with SearXNG. The keywords should be the most important words/terms(includes synonyms) from the original request.",
                    "default": "{sys.query}",
                    "required": True,
                },
                "searxng_url": {
                    "type": "string",
                    "description": "The base URL of your SearXNG instance (e.g., http://localhost:4000). This is required to connect to your SearXNG server.",
                    "required": False,
                    "default": "",
                },
            },
        }
        super().__init__()
        self.top_n = 10
        self.searxng_url = ""

    def check(self):
        # 这里故意放宽校验，这样在未填写 URL 时打开试运行面板也不会直接失败。
        # 如果 `top_n` 从 UI 传来的是字符串，就先把它转成整数。
        """处理 `check` 相关逻辑。"""
        try:
            if isinstance(self.top_n, str):
                self.top_n = int(self.top_n.strip())
        except Exception:
            pass
        self.check_positive_integer(self.top_n, "Top N")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"query": {"name": "Query", "type": "line"}, "searxng_url": {"name": "SearXNG URL", "type": "line", "placeholder": "http://localhost:4000"}}


class SearXNG(ToolBase, ABC):
    """实现 `SearXNG` 相关功能。"""
    component_name = "SearXNG"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 12)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("SearXNG processing"):
            return

        # 试运行没有输入时，温和地返回空结果
        query = kwargs.get("query")
        if not query or not isinstance(query, str) or not query.strip():
            self.set_output("formalized_content", "")
            return ""

        searxng_url = (getattr(self._param, "searxng_url", "") or kwargs.get("searxng_url") or "").strip()
        # 试运行阶段如果没配 URL，直接返回空结果，不抛异常
        if not searxng_url:
            self.set_output("formalized_content", "")
            return ""

        try:
            _ssrf_hostname, _ssrf_ip = assert_url_is_safe(searxng_url)
        except ValueError as e:
            self.set_output("_ERROR", str(e))
            return f"SearXNG error: SSRF guard blocked {searxng_url!r}: {e}"

        last_e = ""
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("SearXNG processing"):
                return

            try:
                search_params = {"q": query, "format": "json", "categories": "general", "language": "auto", "safesearch": 1, "pageno": 1}

                with pin_dns(_ssrf_hostname, _ssrf_ip):
                    response = requests.get(f"{searxng_url}/search", params=search_params, timeout=10)
                response.raise_for_status()

                if self.check_if_canceled("SearXNG processing"):
                    return

                data = response.json()

                if not data or not isinstance(data, dict):
                    raise ValueError("Invalid response from SearXNG")

                results = data.get("results", [])
                if not isinstance(results, list):
                    raise ValueError("Invalid results format from SearXNG")

                results = results[: self._param.top_n]

                if self.check_if_canceled("SearXNG processing"):
                    return

                self._retrieve_chunks(results, get_title=lambda r: r.get("title", ""), get_url=lambda r: r.get("url", ""), get_content=lambda r: r.get("content", ""))

                self.set_output("json", results)
                return self.output("formalized_content")

            except requests.RequestException as e:
                if self.check_if_canceled("SearXNG processing"):
                    return

                last_e = f"Network error: {e}"
                logging.exception(f"SearXNG network error: {e}")
                time.sleep(self._param.delay_after_error)
            except Exception as e:
                if self.check_if_canceled("SearXNG processing"):
                    return

                last_e = str(e)
                logging.exception(f"SearXNG error: {e}")
                time.sleep(self._param.delay_after_error)

        if last_e:
            self.set_output("_ERROR", last_e)
            return f"SearXNG error: {last_e}"

        assert False, self.output()

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return """
Keywords: {}
Searching with SearXNG for relevant results...
                """.format(self.get_input().get("query", "-_-!"))
