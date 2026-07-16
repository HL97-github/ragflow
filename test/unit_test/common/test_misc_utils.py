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
模块概述：
本模块收集 `test/unit_test/common/test_misc_utils.py` 的单元测试，围绕 `misc utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import asyncio
import contextvars
import hashlib
import sys
import types
import uuid
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from common import ssrf_guard
from common.misc_utils import convert_bytes, download_img, get_uuid, hash_str2int, thread_pool_exec


class _Hdr:
    """定义 `Hdr` 相关的测试辅助类型，服务当前单元测试。"""
    def __init__(self, mapping: dict[str, str]):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._m = {k.lower(): v for k, v in mapping.items()}

    def get(self, key: str, default=None):
        """执行 `get` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return self._m.get(key.lower(), default)


class _MockStreamResp:
    """提供 `MockStreamResp` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, status_code: int, *, location: str | None = None, body: bytes = b""):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.status_code = status_code
        hdrs: dict[str, str] = {}
        if location is not None:
            hdrs["Location"] = location
        if body:
            hdrs.setdefault("Content-Type", "image/jpeg")
        self.headers = _Hdr(hdrs)
        self._body = body

    async def aclose(self):
        """异步执行 `aclose` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return None

    async def aiter_bytes(self):
        """异步执行 `aiter bytes` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if self._body:
            yield self._body


class _FakeStreamCtx:
    """提供 `FakeStreamCtx` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, resp: _MockStreamResp):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._resp = resp

    async def __aenter__(self):
        """异步实现 `__aenter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self._resp

    async def __aexit__(self, exc_type, exc, tb):
        """异步实现 `__aexit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return None


class _FakeAsyncClient:
    """提供 `FakeAsyncClient` 的测试替身，帮助隔离外部依赖或稳定输入输出。"""
    def __init__(self, responses: list[_MockStreamResp]):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self._responses = responses

    async def __aenter__(self):
        """异步实现 `__aenter__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return self

    async def __aexit__(self, exc_type, exc, tb):
        """异步实现 `__aexit__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        return None

    def stream(self, method, url, headers=None):
        """执行 `stream` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if not self._responses:
            return _FakeStreamCtx(_MockStreamResp(404))
        return _FakeStreamCtx(self._responses.pop(0))


@contextmanager
def _fake_httpx_sys_modules(client):
    """提供 `伪造 httpx sys modules` 的测试替身逻辑，减少外部依赖干扰。"""
    saved = sys.modules.get("httpx")
    fake = types.ModuleType("httpx")

    class _Timeout:
        """定义 `Timeout` 相关的测试辅助类型，服务当前单元测试。"""
        def __init__(self, *_a, **_kw):
            """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
            pass

    fake.Timeout = _Timeout

    def _AsyncClient(*_a, **_kw):
        """执行 `AsyncClient` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        return client

    fake.AsyncClient = _AsyncClient
    sys.modules["httpx"] = fake
    try:
        yield
    finally:
        if saved is not None:
            sys.modules["httpx"] = saved
        else:
            sys.modules.pop("httpx", None)


@pytest.mark.p1
class TestThreadPoolExec:
    """归类 `TestThreadPoolExec` 相关的测试场景，便于集中阅读断言意图。"""

    def test_contextvar_propagated_to_thread(self):
        """验证 `测试 contextvar propagated 到 thread` 场景的行为与断言结果保持一致。"""
        _var: contextvars.ContextVar[str] = contextvars.ContextVar("_var")

        def read_var():
            """执行 `read var` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return _var.get(None)

        async def run():
            """异步执行 `运行` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            _var.set("hello")
            return await thread_pool_exec(read_var)

        result = asyncio.run(run())
        assert result == "hello"

    def test_contextvar_propagated_with_kwargs(self):
        """验证 `测试 contextvar propagated with kwargs` 场景的行为与断言结果保持一致。"""
        _var: contextvars.ContextVar[int] = contextvars.ContextVar("_var_kw")

        def read_var_and_add(increment):
            """执行 `read var 并且 add` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return (_var.get(0)) + increment

        async def run():
            """异步执行 `运行` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            _var.set(10)
            return await thread_pool_exec(read_var_and_add, increment=5)

        result = asyncio.run(run())
        assert result == 15

    def test_contextvar_isolation_between_calls(self):
        """验证 `测试 contextvar isolation between 调用次数` 场景的行为与断言结果保持一致。"""
        _var: contextvars.ContextVar[str] = contextvars.ContextVar("_var_iso")

        def read_var():
            """执行 `read var` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return _var.get(None)

        async def run():
            """异步执行 `运行` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            _var.set("first")
            r1 = await thread_pool_exec(read_var)
            _var.set("second")
            r2 = await thread_pool_exec(read_var)
            return r1, r2

        r1, r2 = asyncio.run(run())
        assert r1 == "first"
        assert r2 == "second"

    def test_unset_contextvar_returns_default(self):
        """验证 `测试 unset contextvar 返回 默认` 场景的行为与断言结果保持一致。"""
        _var: contextvars.ContextVar[str] = contextvars.ContextVar("_var_unset", default="default")

        def read_var():
            """执行 `read var` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            return _var.get()

        result = asyncio.run(thread_pool_exec(read_var))
        assert result == "default"


class TestGetUuid:
    """归类 `TestGetUuid` 相关的测试场景，便于集中阅读断言意图。"""

    def test_returns_string(self):
        """验证 `测试 返回 字符串` 场景的行为与断言结果保持一致。"""
        result = get_uuid()
        assert isinstance(result, str)

    def test_hex_format(self):
        """验证 `测试 hex format` 场景的行为与断言结果保持一致。"""
        result = get_uuid()
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert len(result) == 32
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert all(c in "0123456789abcdef" for c in result)

    def test_no_dashes_in_result(self):
        """验证 `测试 没有 dashes 在 result` 场景的行为与断言结果保持一致。"""
        result = get_uuid()
        assert "-" not in result

    def test_unique_results(self):
        """验证 `测试 unique results` 场景的行为与断言结果保持一致。"""
        results = [get_uuid() for _ in range(10)]

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert len(results) == len(set(results))

        # 全部 的
        for result in results:
            assert len(result) == 32
            assert all(c in "0123456789abcdef" for c in result)

    def test_valid_uuid_structure(self):
        """验证 `测试 valid uuid structure` 场景的行为与断言结果保持一致。"""
        result = get_uuid()

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        reconstructed_uuid = uuid.UUID(hex=result)
        assert isinstance(reconstructed_uuid, uuid.UUID)

        # 原始
        assert reconstructed_uuid.hex == result

    def test_uuid1_specific_characteristics(self):
        """验证 `测试 uuid1 specific characteristics` 场景的行为与断言结果保持一致。"""
        result = get_uuid()
        uuid_obj = uuid.UUID(hex=result)

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert uuid_obj.version == 1

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert uuid_obj.variant == "specified in RFC 4122"

    def test_result_length_consistency(self):
        """验证 `测试 result length consistency` 场景的行为与断言结果保持一致。"""
        for _ in range(100):
            result = get_uuid()
            assert len(result) == 32

    def test_hex_characters_only(self):
        """验证 `测试 hex 字符 仅` 场景的行为与断言结果保持一致。"""
        for _ in range(100):
            result = get_uuid()
            # 中文学习注释：说明当前测试场景或辅助步骤的目的。
            assert result.islower()
            assert all(c in "0123456789abcdef" for c in result)


class TestDownloadImg:
    """归类 `TestDownloadImg` 相关的测试场景，便于集中阅读断言意图。"""

    def test_empty_url_returns_empty_string(self):
        """验证 `测试 empty url 返回 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = asyncio.run(download_img(""))
        assert result == ""

    def test_none_url_returns_empty_string(self):
        """验证 `测试 none url 返回 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = asyncio.run(download_img(None))
        assert result == ""

    def test_loopback_url_blocked(self):
        """验证 `测试 loopback url blocked` 场景的行为与断言结果保持一致。"""
        result = asyncio.run(download_img("http://127.0.0.1/avatar.png"))
        assert result == ""

    def test_metadata_ip_blocked(self):
        """验证 `测试 metadata ip blocked` 场景的行为与断言结果保持一致。"""
        result = asyncio.run(download_img("http://169.254.169.254/latest/meta-data/"))
        assert result == ""

    def test_disallowed_scheme_blocked(self):
        """验证 `测试 disallowed scheme blocked` 场景的行为与断言结果保持一致。"""
        result = asyncio.run(download_img("file:///etc/passwd"))
        assert result == ""

    def test_redirect_to_loopback_blocked(self):
        """验证 `测试 redirect 到 loopback blocked` 场景的行为与断言结果保持一致。"""
        from urllib.parse import urlparse

        real_assert = ssrf_guard.assert_url_is_safe

        def selective_assert(url: str, **kwargs):
            """执行 `selective assert` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
            host = urlparse(url).hostname or ""
            if host in ("127.0.0.1", "localhost", "169.254.169.254"):
                return real_assert(url, **kwargs)
            return ("public-avatar.test", "8.8.8.8")

        client = _FakeAsyncClient([_MockStreamResp(302, location="http://127.0.0.1/next")])

        with (
            patch.object(ssrf_guard, "assert_url_is_safe", side_effect=selective_assert),
            _fake_httpx_sys_modules(client),
        ):
            result = asyncio.run(download_img("http://public-avatar.test/start.png"))
        assert result == ""

    def test_redirect_too_many_hops_blocked(self):
        """验证 `测试 redirect too many hops blocked` 场景的行为与断言结果保持一致。"""
        import common.misc_utils as misc_utils

        hops = [
            _MockStreamResp(302, location="http://h.example/1"),
            _MockStreamResp(302, location="http://h.example/2"),
            _MockStreamResp(302, location="http://h.example/3"),
        ]
        client = _FakeAsyncClient(hops)

        with (
            patch.object(misc_utils, "_OAUTH_AVATAR_MAX_REDIRECTS", 2),
            patch.object(ssrf_guard, "assert_url_is_safe", return_value=("h.example", "8.8.8.8")),
            _fake_httpx_sys_modules(client),
        ):
            result = asyncio.run(misc_utils.download_img("http://h.example/start"))
        assert result == ""


class TestHashStr2Int:
    """归类 `TestHashStr2Int` 相关的测试场景，便于集中阅读断言意图。"""

    def test_basic_hashing(self):
        """验证 `测试 basic hashing` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("hello")
        assert isinstance(result, int)
        assert 0 <= result < 10**8

    def test_default_mod_value(self):
        """验证 `测试 默认 mod 值` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("test")
        assert 0 <= result < 10**8

    def test_custom_mod_value(self):
        """验证 `测试 custom mod 值` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("test", mod=1000)
        assert isinstance(result, int)
        assert 0 <= result < 1000

    def test_same_input_same_output(self):
        """验证 `测试 相同 输入 相同 output` 场景的行为与断言结果保持一致。"""
        result1 = hash_str2int("consistent")
        result2 = hash_str2int("consistent")
        result3 = hash_str2int("consistent")

        assert result1 == result2 == result3

    def test_different_input_different_output(self):
        """验证 `测试 different 输入 different output` 场景的行为与断言结果保持一致。"""
        result1 = hash_str2int("hello")
        result2 = hash_str2int("world")
        result3 = hash_str2int("hello world")

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        results = [result1, result2, result3]
        assert len(set(results)) == len(results)

    def test_empty_string(self):
        """验证 `测试 empty 字符串` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("")
        assert isinstance(result, int)
        assert 0 <= result < 10**8

    def test_unicode_string(self):
        """验证 `测试 unicode 字符串` 场景的行为与断言结果保持一致。"""
        test_strings = ["中文", "🚀火箭", "café", "🎉", "Hello 世界"]

        for test_str in test_strings:
            result = hash_str2int(test_str)
            assert isinstance(result, int)
            assert 0 <= result < 10**8

    def test_special_characters(self):
        """验证 `测试 special 字符` 场景的行为与断言结果保持一致。"""
        test_strings = ["hello@world.com", "test#123", "line\nwith\nnewlines", "tab\tcharacter", "space in string"]

        for test_str in test_strings:
            result = hash_str2int(test_str)
            assert isinstance(result, int)
            assert 0 <= result < 10**8

    def test_large_string(self):
        """验证 `测试 large 字符串` 场景的行为与断言结果保持一致。"""
        large_string = "x" * 10000
        result = hash_str2int(large_string)
        assert isinstance(result, int)
        assert 0 <= result < 10**8

    def test_mod_value_1(self):
        """验证 `测试 mod 值 1` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("any string", mod=1)
        assert result == 0

    def test_mod_value_2(self):
        """验证 `测试 mod 值 2` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("test", mod=2)
        assert result in [0, 1]

    def test_very_large_mod(self):
        """验证 `测试 very large mod` 场景的行为与断言结果保持一致。"""
        result = hash_str2int("test", mod=10**12)
        assert isinstance(result, int)
        assert 0 <= result < 10**12

    def test_hash_algorithm_sha1(self):
        """验证 `测试 hash algorithm sha1` 场景的行为与断言结果保持一致。"""
        test_string = "hello"
        expected_hash = hashlib.sha1(test_string.encode("utf-8")).hexdigest()
        expected_int = int(expected_hash, 16) % (10**8)

        result = hash_str2int(test_string)
        assert result == expected_int

    def test_utf8_encoding(self):
        """验证 `测试 utf8 encoding` 场景的行为与断言结果保持一致。"""
        # 这里 工作 不依赖 错误
        result = hash_str2int("café 🎉")
        assert isinstance(result, int)

    def test_range_with_different_mods(self):
        """验证 `测试 range with different mods` 场景的行为与断言结果保持一致。"""
        test_cases = [
            ("test1", 100),
            ("test2", 1000),
            ("test3", 10000),
            ("test4", 999999),
        ]

        for test_str, mod_val in test_cases:
            result = hash_str2int(test_str, mod=mod_val)
            assert 0 <= result < mod_val

    def test_hexdigest_conversion(self):
        """验证 `测试 hexdigest conversion` 场景的行为与断言结果保持一致。"""
        test_string = "hello"
        hash_obj = hashlib.sha1(test_string.encode("utf-8"))
        hex_digest = hash_obj.hexdigest()
        expected_int = int(hex_digest, 16) % (10**8)

        result = hash_str2int(test_string)
        assert result == expected_int

    def test_consistent_with_direct_calculation(self):
        """验证 `测试 consistent with direct calculation` 场景的行为与断言结果保持一致。"""
        test_strings = ["a", "b", "abc", "hello world", "12345"]

        for test_str in test_strings:
            direct_result = int(hashlib.sha1(test_str.encode("utf-8")).hexdigest(), 16) % (10**8)
            function_result = hash_str2int(test_str)
            assert function_result == direct_result

    def test_numeric_strings(self):
        """验证 `测试 numeric strings` 场景的行为与断言结果保持一致。"""
        test_strings = ["123", "0", "999999", "3.14159", "-42"]

        for test_str in test_strings:
            result = hash_str2int(test_str)
            assert isinstance(result, int)
            assert 0 <= result < 10**8

    def test_whitespace_strings(self):
        """验证 `测试 whitespace strings` 场景的行为与断言结果保持一致。"""
        test_strings = ["  leading", "trailing  ", "  both  ", "\ttab", "new\nline", "\r\nwindows"]

        for test_str in test_strings:
            result = hash_str2int(test_str)
            assert isinstance(result, int)
            assert 0 <= result < 10**8


class TestConvertBytes:
    """归类 `TestConvertBytes` 相关的测试场景，便于集中阅读断言意图。"""

    def test_zero_bytes(self):
        """验证 `测试 zero bytes` 场景的行为与断言结果保持一致。"""
        assert convert_bytes(0) == "0 B"

    def test_single_byte(self):
        """验证 `测试 单个 byte` 场景的行为与断言结果保持一致。"""
        assert convert_bytes(1) == "1 B"
        assert convert_bytes(999) == "999 B"

    def test_kilobyte_range(self):
        """验证 `测试 kilobyte range` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(1024) == "1.00 KB"

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(15360) == "15.0 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(10752) == "10.5 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(2048) == "2.00 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(3072) == "3.00 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(5120) == "5.00 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_megabyte_range(self):
        """验证 `测试 megabyte range` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(1048576) == "1.00 MB"

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(15728640) == "15.0 MB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(11010048) == "10.5 MB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_gigabyte_range(self):
        """验证 `测试 gigabyte range` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(1073741824) == "1.00 GB"

        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        assert convert_bytes(3221225472) == "3.00 GB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_terabyte_range(self):
        """验证 `测试 terabyte range` 场景的行为与断言结果保持一致。"""
        assert convert_bytes(1099511627776) == "1.00 TB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_petabyte_range(self):
        """验证 `测试 petabyte range` 场景的行为与断言结果保持一致。"""
        assert convert_bytes(1125899906842624) == "1.00 PB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_boundary_values(self):
        """验证 `测试 边界 values` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(1023) == "1023 B"

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(1025) == "1.00 KB"

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(102400) == "100 KB"
        assert convert_bytes(102300) == "99.9 KB"

    def test_precision_transitions(self):
        """验证 `测试 precision transitions` 场景的行为与断言结果保持一致。"""
        # 测试 从 2 到 1
        assert convert_bytes(9216) == "9.00 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert convert_bytes(10240) == "10.0 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

        # 测试 从 1 到 0
        assert convert_bytes(102400) == "100 KB"  # 中文学习注释：说明当前测试场景或辅助步骤的目的。

    def test_large_values_no_overflow(self):
        """验证 `测试 large values 没有 overflow` 场景的行为与断言结果保持一致。"""
        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
        large_value = 10 * 1125899906842624  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert "PB" in convert_bytes(large_value)

        # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        huge_value = 100 * 1125899906842624  # 中文学习注释：说明当前测试场景或辅助步骤的目的。
        assert "PB" in convert_bytes(huge_value)
