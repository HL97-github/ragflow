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
Keenable 搜索工具
================================================================================

【这个文件是干什么的？】
这个文件封装 Keenable 搜索 API，为 Agent 提供适合 AI 场景的网页检索能力。
【在项目中的角色】
它是联网搜索工具的一种，可按域名限制结果，也支持不同搜索模式。
【几个初学者需要知道的概念】
- 支持无 key 的公共端点，也支持带 key 的增强模式。
- `mode` 可以在更深检索和低延迟检索之间选择。
- 基础 URL 会经过校验，默认强制使用 HTTPS。
【谁调用它？】
通常由需要联网检索的 Agent、搜索增强工作流，或 LLM tool calling 自动挑选后调用。
================================================================================
"""

import logging
import os
import time
from abc import ABC
from urllib.parse import urlsplit

import requests

from agent.tools.base import ToolBase, ToolMeta, ToolParamBase
from common.connection_utils import timeout


def _base_url() -> str:
    """从 `KEENABLE_API_URL` 解析 Keenable API 的基础地址，并强制要求使用 HTTPS。"""
    base = (os.environ.get("KEENABLE_API_URL") or "https://api.keenable.ai").rstrip("/")
    parsed = urlsplit(base)
    if parsed.hostname:
        if parsed.scheme == "https":
            return base
        # 只允许在回环地址（本地开发场景）上使用明文 http。
        if parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
            return base
    raise ValueError(f"KEENABLE_API_URL must be an https:// URL with a host, got {base!r}")


def _request(method: str, public_path: str, keyed_path: str, api_key: str, *, params=None, json=None, timeout_s: int = 30):
    """当配置了 API Key 时调用带鉴权的端点，否则调用免 Key 的公共端点。"""
    api_key = (api_key or "").strip()
    headers = {
        "User-Agent": "keenable-ragflow",
        # Keenable 后端会用这个归因请求头区分流量来源。
        "X-Keenable-Title": "RAGFlow",
    }
    if api_key:
        path = keyed_path
        headers["X-API-Key"] = api_key
    else:
        path = public_path
    resp = requests.request(method, f"{_base_url()}{path}", headers=headers, params=params, json=json, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()


class KeenableSearchParam(ToolParamBase):
    """定义当前工具的参数结构。"""

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.meta: ToolMeta = {
            "name": "keenable_search",
            "description": """
Keenable is a web search API built for AI agents. It returns fresh, relevant web
results for a query and works without an API key by default (keyless free tier).
When searching:
   - Use a focused query of the most important terms (and synonyms).
   - Optionally restrict to a single site/domain.
             """,
            "parameters": {
                "query": {
                    "type": "string",
                    "description": "The search keywords to execute with Keenable. The keywords should be the most important words/terms(includes synonyms) from the original request.",
                    "default": "{sys.query}",
                    "required": True,
                },
                "site": {
                    "type": "string",
                    "description": "default:''. Restrict results to a single domain, e.g. 'techcrunch.com'.",
                    "default": "",
                    "required": False,
                },
            },
        }
        super().__init__()
        # API Key 是可选的：留空时走免 Key 的公共端点（免费层）；
        # 设置后可以提升限额，并启用 `realtime` 模式。
        self.api_key = ""
        # `pro`（默认，检索更深）或 `realtime`（延迟更低，但需要 API Key）。
        self.mode = "pro"
        self.top_n = 10

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.mode, "Keenable search mode should be in 'pro/realtime'", ["pro", "realtime"])
        self.check_positive_integer(self.top_n, "Top N")
        # `realtime` 不能用于免 Key 的公共端点，因此要在配置阶段直接拦下，
        # 不要等到运行时再失败。
        if self.mode == "realtime" and not (self.api_key or "").strip():
            raise ValueError("Keenable 'realtime' mode requires an API key")

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return {
            "query": {
                "name": "Query",
                "type": "line",
            },
            "site": {
                "name": "Site",
                "type": "line",
            },
        }


class KeenableSearch(ToolBase, ABC):
    """实现 `KeenableSearch` 相关功能。"""
    component_name = "KeenableSearch"

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 12)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("KeenableSearch processing"):
            return

        if not kwargs.get("query"):
            self.set_output("formalized_content", "")
            return ""

        payload = {"query": kwargs["query"], "mode": self._param.mode}
        if kwargs.get("site"):
            payload["site"] = kwargs["site"]

        logging.info(f"KeenableSearch: starting search (mode={self._param.mode}, keyed={bool((self._param.api_key or '').strip())})")
        last_e = None
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("KeenableSearch processing"):
                logging.info("KeenableSearch: cancelled before request")
                return

            try:
                data = _request("POST", "/v1/search/public", "/v1/search", self._param.api_key, json=payload)
                if self.check_if_canceled("KeenableSearch processing"):
                    logging.info("KeenableSearch: cancelled after request")
                    return

                results = (data.get("results") or [])[: self._param.top_n]
                self._retrieve_chunks(
                    results,
                    get_title=lambda r: r.get("title"),
                    get_url=lambda r: r.get("url"),
                    get_content=lambda r: r.get("description"),
                )
                self.set_output("json", results)
                logging.info(f"KeenableSearch: returned {len(results)} results")
                return self.output("formalized_content")
            except ValueError as e:
                # 配置类或本地环境类错误（例如非法的 `KEENABLE_API_URL`）
                # 不会因为重试而恢复，所以这里直接快速失败。
                if self.check_if_canceled("KeenableSearch processing"):
                    return
                last_e = e
                logging.exception(f"Keenable config error: {e}")
                break
            except Exception as e:
                if self.check_if_canceled("KeenableSearch processing"):
                    return

                last_e = e
                logging.exception(f"Keenable error: {e}")
                time.sleep(self._param.delay_after_error)

        if last_e:
            self.set_output("_ERROR", str(last_e))
            return f"Keenable error: {last_e}"

        assert False, self.output()

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return """
Keywords: {}
Looking for the most relevant articles.
                """.format(self.get_input().get("query", "-_-!"))
