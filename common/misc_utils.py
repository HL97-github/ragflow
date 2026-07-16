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
杂项工具函数（图片下载、哈希、线程池执行等）
================================================================================

【这个文件是干什么的？】
  汇集一组不易归到单一类别的通用工具，包括 UUID 生成、头像下载、字节格式化、
  “只执行一次”装饰器、线程池执行封装，以及按需安装 torch。

【在项目中的角色】
  - 给 OAuth 登录、依赖预热、异步调用封装、文本 / 文件辅助处理提供基础能力。
  - 其中 `download_img()` 还集成了 SSRF 防护和重定向限制，属于安全敏感路径。

【几个初学者需要知道的概念】
  - `ContextVar` 在线程池里默认不会自动传播，这里显式复制上下文。
  - `once` 装饰器可保证某个初始化逻辑只执行一次。
  - Data URI 是把二进制图片直接编码成 `data:image/...;base64,...` 形式的字符串。

【谁调用它？】
  - OAuth 用户头像下载、运行期依赖安装、异步桥接到线程池的各种服务逻辑。
================================================================================
"""

import asyncio
import base64
import contextvars
import functools
import hashlib
import logging
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

logger = logging.getLogger(__name__)


def get_uuid():
    """生成一个基于时间的 UUID 十六进制字符串。"""
    return uuid.uuid1().hex


# OAuth 头像下载的保护阈值：限制响应体大小，每次跳转都会再次做 SSRF 校验并固定 DNS。
_OAUTH_AVATAR_MAX_BYTES = int(os.environ.get("RAGFLOW_OAUTH_AVATAR_MAX_BYTES", str(5 * 1024 * 1024)))
_OAUTH_AVATAR_MAX_REDIRECTS = int(os.environ.get("RAGFLOW_OAUTH_AVATAR_MAX_REDIRECTS", "5"))
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})


async def download_img(url):
    """
    下载图片 URL，并返回 Data URI；失败或被 SSRF 防护拦截时返回空字符串。

    只允许访问公网地址，并限制最大重定向次数和响应大小。
    """
    if not url:
        return ""
    if not isinstance(url, str):
        url = str(url)
    url = url.strip()
    if not url:
        return ""

    current_url = url
    redirect_hops = 0

    # 与 common/http_client.py 的默认值保持一致，但不直接 import，避免轻量环境被 settings 依赖拖重。
    request_timeout = float(os.environ.get("HTTP_CLIENT_TIMEOUT", "15"))
    proxy = os.environ.get("HTTP_CLIENT_PROXY")
    user_agent = os.environ.get("HTTP_CLIENT_USER_AGENT", "ragflow-http-client")

    from common.ssrf_guard import assert_url_is_safe, pin_dns_global

    while redirect_hops <= _OAUTH_AVATAR_MAX_REDIRECTS:
        try:
            hostname, pin_ip = assert_url_is_safe(current_url)
        except ValueError as exc:
            logger.warning("download_img rejected URL (SSRF guard): %s", exc)
            return ""

        import httpx

        timeout = httpx.Timeout(request_timeout)
        headers = {}
        if user_agent:
            headers["User-Agent"] = user_agent

        async def _stream_one_get() -> tuple[str, str | None]:
            """返回 `('redirect', new_url)`、`('data', data_uri)` 或 `('fail', None)`。"""
            with pin_dns_global(hostname, pin_ip):
                async with httpx.AsyncClient(
                    timeout=timeout,
                    follow_redirects=False,
                    proxy=proxy,
                ) as client:
                    async with client.stream("GET", current_url, headers=headers or None) as response:
                        if response.status_code in _REDIRECT_STATUS:
                            await response.aclose()
                            location = response.headers.get("location")
                            if not location:
                                logger.warning(
                                    "download_img redirect missing Location header: status=%s redirect_hops=%s",
                                    response.status_code,
                                    redirect_hops,
                                )
                                return ("fail", None)
                            return ("redirect", urljoin(current_url, location))
                        if response.status_code != 200:
                            logger.warning(
                                "download_img non-200 response: status=%s redirect_hops=%s",
                                response.status_code,
                                redirect_hops,
                            )
                            return ("fail", None)
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            if len(body) + len(chunk) > _OAUTH_AVATAR_MAX_BYTES:
                                logger.warning(
                                    # codeql[py/clear-text-logging-sensitive-data]
                                    # 误报：这里故意不打印原始 URL，避免 OAuth token 进入日志。
                                    "download_img response exceeded max size: max_bytes=%s",
                                    _OAUTH_AVATAR_MAX_BYTES,
                                )
                                await response.aclose()
                                return ("fail", None)
                            body.extend(chunk)
                        content_type = response.headers.get("Content-Type", "image/jpeg")
                        data_uri = "data:" + content_type + ";base64," + base64.b64encode(bytes(body)).decode("utf-8")
                        return ("data", data_uri)

        try:
            kind, payload = await asyncio.wait_for(_stream_one_get(), timeout=request_timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "download_img total wall-clock timeout: redirect_hops=%s timeout=%s",
                redirect_hops,
                request_timeout,
            )
            return ""
        except Exception as exc:
            logger.warning(
                "download_img request failed: redirect_hops=%s err=%s",
                redirect_hops,
                exc,
            )
            return ""

        if kind == "redirect":
            current_url = str(payload)
            redirect_hops += 1
            continue
        if kind == "fail":
            return ""
        return str(payload)

    # codeql[py/clear-text-logging-sensitive-data]
    # 误报：这里同样故意不打印带 token 的原始 URL。
    logger.warning(
        "download_img redirect hop limit exceeded: redirect_hops=%s max_redirects=%s",
        redirect_hops,
        _OAUTH_AVATAR_MAX_REDIRECTS,
    )
    return ""


def hash_str2int(line: str, mod: int = 10**8) -> int:
    """把字符串稳定地映射成一个整数哈希值。"""
    return int(hashlib.sha1(line.encode("utf-8")).hexdigest(), 16) % mod


def convert_bytes(size_in_bytes: int) -> str:
    """把字节数格式化成更易读的 `KB / MB / GB` 字符串。"""
    if size_in_bytes == 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    size = float(size_in_bytes)

    while size >= 1024 and i < len(units) - 1:
        size /= 1024
        i += 1

    if i == 0 or size >= 100:
        return f"{size:.0f} {units[i]}"
    elif size >= 10:
        return f"{size:.1f} {units[i]}"
    else:
        return f"{size:.2f} {units[i]}"


def once(func):
    """
    线程安全地保证被装饰函数只执行一次，并缓存其结果。

    适合昂贵初始化、依赖安装等只需要跑一次的逻辑。
    """
    executed = False
    result = None
    lock = threading.Lock()

    def wrapper(*args, **kwargs):
        nonlocal executed, result
        with lock:
            if not executed:
                executed = True
                result = func(*args, **kwargs)
        return result

    return wrapper


@once
def pip_install_torch():
    """按设备类型按需安装 torch；CPU 模式下直接跳过。"""
    device = os.getenv("DEVICE", "cpu")
    if device == "cpu":
        return
    logging.info("Installing pytorch")
    pkg_names = ["torch>=2.5.0,<3.0.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkg_names])


async def thread_pool_exec(func, *args, **kwargs):
    """
    在线程池中执行同步函数，并显式传播当前 `ContextVar` 上下文。

    这里不用共享全局 executor，而是每次创建短生命周期线程池，以规避当前环境下
    Python 3.13 反复复用 executor 可能出现的死锁问题。
    """
    # `loop.run_in_executor()` 默认不会传播调用方的 contextvars，
    # 所以这里复制一份上下文，确保 tracing / request state 等信息在线程里可见。
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as executor:
        if kwargs:
            inner = functools.partial(func, *args, **kwargs)
            return await loop.run_in_executor(executor, ctx.run, inner)
        return await loop.run_in_executor(executor, ctx.run, func, *args)
