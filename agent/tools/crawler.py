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
网页爬取工具
================================================================================

【这个文件是干什么的？】
这个文件封装网页抓取能力，可以读取指定 URL 的 HTML、Markdown 或正文内容，并返回给 Agent 使用。
【在项目中的角色】
它是通用网页内容获取工具，常与搜索工具配合使用：先找链接，再抓正文。
【几个初学者需要知道的概念】
- `crawl4ai` 负责实际抓取网页。
- SSRF 防护会限制只能访问安全的外部地址。
- `extract_type` 决定返回网页源码、Markdown 还是正文抽取结果。
【谁调用它？】
通常由搜索增强型 Agent、网页阅读工作流，或 LLM tool calling 在需要展开网页内容时调用。
================================================================================
"""

import logging
import os
from abc import ABC
import asyncio
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from agent.tools.base import ToolMeta, ToolParamBase, ToolBase
from common.connection_utils import timeout


class CrawlerParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "web_crawler",
            "description": "This tool can be used to crawl a web page and return its content as HTML, Markdown, or the extracted main text.",
            "parameters": {
                "query": {
                    "type": "string",
                    "description": "The absolute URL (including the http:// or https:// scheme) of the web page to crawl.",
                    "default": "{sys.query}",
                    "required": True,
                }
            },
        }
        super().__init__()
        self.proxy = None
        self.extract_type = "markdown"

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.extract_type, "Type of content from the crawler", ["html", "markdown", "content"])

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {"query": {"name": "URL", "type": "line"}}


class Crawler(ToolBase, ABC):
    """实现 `Crawler` 相关功能。"""
    component_name = "Crawler"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        from common.ssrf_guard import assert_url_is_safe, pin_dns_global

        if self.check_if_canceled("Crawler processing"):
            return

        url = kwargs.get("query")
        if not url:
            self.set_output("formalized_content", "")
            return ""

        try:
            _ssrf_hostname, _ssrf_ip = assert_url_is_safe(url)
        except ValueError:
            msg = "URL not valid"
            self.set_output("_ERROR", msg)
            return msg

        try:
            # 这里使用 `pin_dns_global`（而不是线程局部版本），因为 crawl4ai 会在
            # asyncio 的执行器线程里解析 DNS，而这些线程不会共享线程局部状态。
            with pin_dns_global(_ssrf_hostname, _ssrf_ip):
                result = asyncio.run(self.get_web(url))

            if self.check_if_canceled("Crawler processing"):
                return

            result = result or ""
            self.set_output("formalized_content", result)
            return result
        except Exception as e:
            if self.check_if_canceled("Crawler processing"):
                return

            logging.exception(f"Crawler error: {e}")
            msg = f"An unexpected error occurred: {str(e)}"
            self.set_output("_ERROR", msg)
            return msg

    async def get_web(self, url):
        """获取`web`。"""
        if self.check_if_canceled("Crawler async operation"):
            return

        proxy = self._param.proxy if self._param.proxy else None

        browser_config = BrowserConfig(
            verbose=True,
            proxy_config=proxy,
        )

        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
        )

        async with AsyncWebCrawler(config=browser_config) as crawler:
            result = await crawler.arun(url=url, config=run_config)

            if self.check_if_canceled("Crawler async operation"):
                return

            if self._param.extract_type == "html":
                return result.cleaned_html
            elif self._param.extract_type == "markdown":
                return result.markdown
            elif self._param.extract_type == "content":
                return result.extracted_content
            return result.markdown
