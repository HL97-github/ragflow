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
SSRF 防护工具（URL / Host 校验与 DNS 固定）
================================================================================

【这个文件是干什么的？】
  提供一组通用 SSRF 防护工具，用于校验 URL/Host 是否安全可访问，并通过 DNS pinning
  降低 DNS rebinding / TOCTOU 一类攻击风险。

【在项目中的角色】
  - 任何要访问外部 URL、下载头像、请求第三方 API 的逻辑，都可以先经过这里做安全校验。
  - 统一封装“只允许公网地址”“禁止私网 / 回环地址”“请求期间固定解析结果”等规则。

【几个初学者需要知道的概念】
  - SSRF（Server-Side Request Forgery）指攻击者诱导服务端去访问不该访问的地址。
  - DNS rebinding 是指校验和真正连接之间，域名解析结果被替换成另一个地址。
  - TOCTOU 是 “Time Of Check To Time Of Use”，即检查时和使用时不是同一个目标。

【谁调用它？】
  - 需要访问外部 URL、数据库 host、对象存储 host 的下载器、连接器或客户端模块。
================================================================================
"""

import ipaddress
import logging
import os
import socket
import threading
from contextlib import contextmanager
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DNS 固定（pinning）：用于关闭 SSRF 校验与真正建连之间的 TOCTOU / rebinding 窗口。
# monkey-patch 只会对已固定的主机生效，不会影响其他普通 DNS 查询。
# ---------------------------------------------------------------------------

_tl = threading.local()
_global_dns_pins: dict[str, str] = {}
_global_pin_lock = threading.Lock()
_orig_getaddrinfo = socket.getaddrinfo


def _getaddrinfo_with_pins(host, port, *args, **kwargs):
    """优先返回被固定的 DNS 结果，否则回退到原始 `getaddrinfo`。"""
    # 线程局部固定：适合同线程同步调用场景，例如 requests.get。
    local_pins: dict = getattr(_tl, "dns_pins", {})
    if host in local_pins:
        ip = local_pins[host]
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 0))]
    # 进程级固定：适合异步调用，DNS 解析可能在 executor 线程里发生。
    with _global_pin_lock:
        ip = _global_dns_pins.get(host)
    if ip is not None:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 0))]
    return _orig_getaddrinfo(host, port, *args, **kwargs)


socket.getaddrinfo = _getaddrinfo_with_pins


@contextmanager
def pin_dns(hostname: str, ip: str):
    """
    在当前线程内把 `hostname -> ip` 临时固定住。

    适合同线程同步请求，防止 SSRF 校验之后到真正 TCP 建连之前发生 DNS rebinding。
    """
    pins = _tl.__dict__.setdefault("dns_pins", {})
    pins[hostname] = ip
    try:
        yield
    finally:
        pins.pop(hostname, None)


@contextmanager
def pin_dns_global(hostname: str, ip: str):
    """
    在所有线程范围内临时固定 `hostname -> ip`。

    适合异步调用，因为底层 DNS 解析可能不发生在发起请求的那个线程里。
    """
    with _global_pin_lock:
        _global_dns_pins[hostname] = ip
    try:
        yield
    finally:
        with _global_pin_lock:
            _global_dns_pins.pop(hostname, None)


_DEFAULT_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_ALLOW_ANY_HOST_ENV = "ALLOW_ANY_HOST"


def _allow_any_host() -> bool:
    """判断是否通过环境变量显式绕过 host 安全校验。"""
    return os.environ.get(_ALLOW_ANY_HOST_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _effective_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """
    把 IPv4-mapped IPv6 地址折叠成真正的 IPv4；其他情况保持不变。

    否则像 `::ffff:127.0.0.1` 这样的地址，在某些 Python 版本里可能绕过 loopback 检查。
    """
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped
        if mapped is not None:
            return mapped
    return ip


def assert_url_is_safe(
    url: str,
    *,
    allowed_schemes: frozenset[str] = _DEFAULT_ALLOWED_SCHEMES,
) -> tuple[str, str]:
    """
    若 URL 不安全，则抛出 `ValueError`；安全时返回 `(hostname, resolved_ip)`。

    校验顺序：
    1. scheme 必须在允许列表中
    2. 必须存在 hostname
    3. `getaddrinfo` 返回的每一个地址都必须是公网可路由地址

    返回的 `resolved_ip` 可供调用方继续做 DNS pinning，确保“检查到的地址”与“真正连接的地址”一致。
    """
    parsed = urlparse(url)
    scheme = parsed.scheme
    if scheme not in allowed_schemes:
        logger.warning(
            "SSRF guard blocked URL with disallowed scheme: scheme=%r url=%r",
            scheme,
            url,
        )
        raise ValueError(f"Disallowed URL scheme: {scheme!r}. Only {sorted(allowed_schemes)} are allowed.")

    hostname = parsed.hostname
    if not hostname:
        logger.warning("SSRF guard blocked URL with missing host: url=%r", url)
        raise ValueError("URL is missing a host.")

    allow_any_host = _allow_any_host()
    if allow_any_host:
        logger.warning(
            "SSRF guard bypass enabled via %s; allowing URL host without validation: hostname=%r url=%r",
            _ALLOW_ANY_HOST_ENV,
            hostname,
            url,
        )

    try:
        addr_infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        logger.warning("SSRF guard could not resolve hostname=%r reason=%s", hostname, exc)
        raise ValueError(f"Could not resolve hostname {hostname!r}: {exc}") from exc

    resolved_ip: str | None = None
    for _family, _type, _proto, _canonname, sockaddr in addr_infos:
        raw_ip = ipaddress.ip_address(sockaddr[0])
        eff_ip = _effective_ip(raw_ip)
        if not allow_any_host and not eff_ip.is_global:
            logger.warning(
                "SSRF guard blocked URL: hostname=%r resolved to non-public address=%s",
                hostname,
                raw_ip,
            )
            raise ValueError(f"URL resolves to a non-public address ({raw_ip}), which is not allowed.")
        if resolved_ip is None:
            resolved_ip = str(raw_ip)

    if resolved_ip is None:
        logger.warning("SSRF guard blocked URL: hostname=%r resolved to no addresses", hostname)
        raise ValueError(f"Hostname {hostname!r} resolved to no addresses.")

    return hostname, resolved_ip


def assert_host_is_safe(host: str) -> str:
    """
    若 host 解析到非公网地址，则抛出 `ValueError`。

    这是 `assert_url_is_safe()` 的 host 级版本，适合数据库驱动或非 HTTP 协议这类“只有 host/port，没有完整 URL”的场景。
    """
    host = host.strip()
    if not host:
        raise ValueError("Host must not be empty.")
    if _allow_any_host():
        logger.warning(
            "SSRF guard bypass enabled via %s; allowing host without validation: host=%r",
            _ALLOW_ANY_HOST_ENV,
            host,
        )
        return host

    try:
        addr_infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        logger.warning("SSRF guard could not resolve host=%r reason=%s", host, exc)
        raise ValueError(f"Could not resolve host {host!r}: {exc}") from exc

    resolved_ip: str | None = None
    for _family, _type, _proto, _canonname, sockaddr in addr_infos:
        raw_ip = ipaddress.ip_address(sockaddr[0])
        eff_ip = _effective_ip(raw_ip)
        if not eff_ip.is_global:
            logger.warning(
                "SSRF guard blocked host: host=%r resolved to non-public address=%s",
                host,
                raw_ip,
            )
            raise ValueError(f"Host resolves to a non-public address ({raw_ip}), which is not allowed.")
        if resolved_ip is None:
            resolved_ip = str(raw_ip)

    if resolved_ip is None:
        logger.warning("SSRF guard blocked host: host=%r resolved to no addresses", host)
        raise ValueError(f"Host {host!r} resolved to no addresses.")

    return resolved_ip
