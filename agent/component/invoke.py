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
Invoke HTTP 调用组件
================================================================================

【这个文件是干什么的？】
  定义 `Invoke` 节点。它会把画布变量组装成 HTTP 请求，支持 URL/Headers/Body 模板、
  JSON 或表单提交、代理配置，以及对返回 HTML 的纯文本清洗。

【在项目中的角色】
  - 它让 Canvas 可以访问外部 HTTP 服务，是工作流连接外部系统的基础组件之一。
  - 同时承担 SSRF 安全校验，避免用户配置把服务请求打到危险地址。

【几个初学者需要知道的概念】
  - 变量既可以出现在 URL 里，也可以出现在 Header 或请求体中。
  - `datatype=json` 时会尽量把字符串解析成 JSON 原生类型后再发送。
  - 发送请求前会做主机名/IP 固定（pin DNS），减少 DNS 重绑定类风险。

【谁调用它？】
  - `agent.canvas.Canvas` 在运行到 Invoke 节点时调用。
================================================================================
"""
import json
import logging
import os
import re
import time
from abc import ABC
from functools import partial
from urllib.parse import urlparse

import requests

from agent.component.base import ComponentBase, ComponentParamBase
from common.connection_utils import timeout
from common.ssrf_guard import assert_url_is_safe, pin_dns
from deepdoc.parser import HtmlParser


class InvokeParam(ComponentParamBase):
    """
    Invoke 组件的参数定义。
    """

    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        super().__init__()
        self.proxy = None
        self.headers = ""
        self.method = "get"
        self.variables = []
        self.url = ""
        self.timeout = 60
        self.clean_html = False
        self.datatype = "json"

    def check(self):
        """处理 `check` 相关逻辑。"""
        self.check_valid_value(self.method.lower(), "Type of content from the crawler", ["get", "post", "put"])
        self.check_empty(self.url, "End point URL")
        self.check_positive_integer(self.timeout, "Timeout time in second")
        self.check_boolean(self.clean_html, "Clean HTML")
        self.check_valid_value(self.datatype.lower(), "Data post type", ["json", "formdata"])  # 校验请求体数据类型。


class Invoke(ComponentBase, ABC):
    """根据组件配置发起 HTTP 请求，并把响应写回画布变量。"""
    component_name = "Invoke"
    header_variable_ref_patt = r"\{([a-zA-Z_][a-zA-Z0-9_.@-]*)\}"

    def __init__(self, *args, **kwargs):
        """初始化实例并准备运行所需状态。"""
        super().__init__(*args, **kwargs)
        self._pinned_hostname: str | None = None
        self._pinned_ip: str | None = None

    @staticmethod
    def _coerce_json_arg_if_possible(key, value):
        """处理 `_coerce_json_arg_if_possible` 相关逻辑。"""
        raw_value = value
        if isinstance(value, str):
            try:
                value = json.loads(value)
                logging.debug(
                    "Invoke JSON arg coercion succeeded. key=%s parsed_type=%s",
                    key,
                    type(value).__name__,
                )
            except json.JSONDecodeError as exc:
                logging.info(
                    "Invoke JSON arg coercion skipped; value is not valid JSON. key=%s raw=%r error=%s",
                    key,
                    raw_value,
                    exc,
                )
                return raw_value

        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            logging.warning(
                "Invoke JSON arg is not JSON-serializable. key=%s value_type=%s value=%r error=%s",
                key,
                type(value).__name__,
                value,
                exc,
            )
            raise ValueError(f"Invoke JSON argument '{key}' is not JSON-serializable.") from exc

        return value

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        res = {}
        for item in self._param.variables or []:
            if not isinstance(item, dict):
                continue
            ref = (item.get("ref") or "").strip()
            if not ref or ref in res:
                continue

            elements = self.get_input_elements_from_text("{" + ref + "}")
            element = elements.get(ref, {})
            res[ref] = {
                "type": "line",
                "name": element.get("name") or item.get("key") or ref,
            }
        return res

    def _resolve_variable_value(self, variable_name: str, kwargs: dict | None = None):
        """解析内部依赖或引用关系。"""
        kwargs = kwargs or {}
        value = kwargs.get(variable_name, self._canvas.get_variable_value(variable_name))
        if isinstance(value, partial):
            value = "".join(value())
            self.set_input_value(variable_name, value)
        return "" if value is None else value

    def _render_template(self, content: str, pattern: str, kwargs: dict | None = None, *, flags: int = 0) -> str:
        """处理 `_render_template` 相关逻辑。"""
        content = content or ""
        if not content:
            return content

        def replace_variable(match_obj):
            """处理 `replace_variable` 相关逻辑。"""
            return str(self._resolve_variable_value(match_obj.group(1), kwargs))

        return re.sub(pattern, replace_variable, content, flags=flags)

    def _resolve_template_text(self, content: str, kwargs: dict | None = None) -> str:
        """解析内部依赖或引用关系。"""
        return self._render_template(content, self.variable_ref_patt, kwargs, flags=re.DOTALL)

    def _resolve_header_text(self, content: str, kwargs: dict | None = None) -> str:
        # Header 支持普通 `{token}` 占位符，不能直接复用 Canvas 变量引用正则。
        """解析内部依赖或引用关系。"""
        return self._render_template(content, self.header_variable_ref_patt, kwargs)

    def _resolve_arg_value(self, para: dict, kwargs: dict) -> object:
        """解析内部依赖或引用关系。"""
        ref = (para.get("ref") or "").strip()
        if ref and (ref in kwargs or self._canvas.get_variable_value(ref) is not None):
            return self._resolve_variable_value(ref, kwargs)

        if para.get("value") is not None:
            value = para["value"]
            if isinstance(value, str):
                return self._resolve_template_text(value, kwargs)
            return value

        if ref:
            return self._resolve_variable_value(ref, kwargs)

        return ""

    def _is_json_mode(self) -> bool:
        """判断`json mode`。"""
        return self._param.datatype.lower() == "json"

    def _build_request_args(self, kwargs: dict) -> dict:
        """构建内部结果结构。"""
        args = {}
        for para in self._param.variables:
            key = para["key"]
            value = self._resolve_arg_value(para, kwargs)
            if self._is_json_mode():
                # JSON 模式允许“字符串化 JSON”透传进来，方便复杂对象从变量注入。
                value = self._coerce_json_arg_if_possible(key, value)
            args[key] = value

            if para.get("ref"):
                self.set_input_value(para["ref"], value)
        return args

    def _build_url(self, kwargs: dict) -> str:
        """构建内部结果结构。"""
        url = self._resolve_template_text(self._param.url.strip(), kwargs)
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        hostname, ip = assert_url_is_safe(url)
        self._pinned_hostname = hostname
        self._pinned_ip = ip
        return url

    def _build_headers(self, kwargs: dict) -> dict:
        """构建内部结果结构。"""
        if not self._param.headers:
            return {}

        headers = json.loads(self._param.headers)
        if not isinstance(headers, dict):
            raise ValueError("Invoke headers must be a JSON object.")

        return {key: self._resolve_header_text(value, kwargs) if isinstance(value, str) else value for key, value in headers.items()}

    @staticmethod
    def _ssrf_log_target(url: str) -> str:
        """处理 `_ssrf_log_target` 相关逻辑。"""
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.hostname:
            return "invalid-url"
        return f"{parsed.scheme}://{parsed.hostname}"

    def _normalize_proxy_url(self) -> str | None:
        """归一化内部输入数据。"""
        proxy = (self._param.proxy or "").strip()
        if not re.sub(r"https?:?/?/?", "", proxy):
            return None
        if not proxy.startswith(("http://", "https://")):
            proxy = "http://" + proxy
        return proxy

    def _build_proxies(self) -> dict | None:
        """构建内部结果结构。"""
        proxy_url = self._normalize_proxy_url()
        if not proxy_url:
            return None
        return {"http": self._param.proxy, "https": self._param.proxy}

    def _send_request(self, url: str, args: dict, headers: dict, proxies: dict | None):
        """处理 `_send_request` 相关逻辑。"""
        method = self._param.method.lower()
        request = getattr(requests, method)
        request_kwargs = {
            "url": url,
            "headers": headers,
            "proxies": proxies,
            "timeout": self._param.timeout,
            "allow_redirects": False,
        }

        # GET 走 query params；POST/PUT 根据 datatype 走 JSON 或 form data。
        if method == "get":
            request_kwargs["params"] = args
            return request(**request_kwargs)

        body_key = "json" if self._is_json_mode() else "data"
        request_kwargs[body_key] = args
        return request(**request_kwargs)

    def _format_response(self, response) -> str:
        """格式化`response`。"""
        if not self._param.clean_html:
            return response.text

        # 返回 HTML 时，用 HtmlParser 提取更适合后续节点消费的纯文本内容。
        sections = HtmlParser()(None, response.content)
        return "\n".join(sections)

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 3)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        if self.check_if_canceled("Invoke processing"):
            return

        args = self._build_request_args(kwargs)
        headers = self._build_headers(kwargs)
        proxies = self._build_proxies()
        proxy_hostname = proxy_ip = None

        if proxies:
            proxy_url = self._normalize_proxy_url()
            try:
                proxy_hostname, proxy_ip = assert_url_is_safe(proxy_url)
            except ValueError as exc:
                logging.warning(
                    "Invoke SSRF guard blocked proxy=%s: %s",
                    self._ssrf_log_target(proxy_url),
                    exc,
                )
                self.set_output("_ERROR", "URL not valid")
                return "Http request error: URL not valid"

        last_error = None
        for _ in range(self._param.max_retries + 1):
            if self.check_if_canceled("Invoke processing"):
                return

            try:
                url = self._build_url(kwargs)
                if not self._pinned_hostname or not self._pinned_ip:
                    raise ValueError("Invoke URL was not validated before request.")
                with pin_dns(self._pinned_hostname, self._pinned_ip):
                    if proxy_hostname and proxy_ip:
                        with pin_dns(proxy_hostname, proxy_ip):
                            response = self._send_request(url, args, headers, proxies)
                    else:
                        response = self._send_request(url, args, headers, proxies)
                result = self._format_response(response)
                self.set_output("result", result)
                return result
            except ValueError as e:
                logging.warning(
                    "Invoke SSRF guard blocked url=%s: %s",
                    self._ssrf_log_target(locals().get("url", self._param.url)),
                    e,
                )
                self.set_output("_ERROR", "URL not valid")
                return "Http request error: URL not valid"
            except Exception as e:
                if self.check_if_canceled("Invoke processing"):
                    return

                last_error = e
                logging.exception(f"Http request error: {e}")
                time.sleep(self._param.delay_after_error)

        if last_error:
            self.set_output("_ERROR", str(last_error))
            return f"Http request error: {last_error}"

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        return "Waiting for the server respond..."
