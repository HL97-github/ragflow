#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License on an "AS IS" BASIS, WITHOUT WARRANTIES
#  OR CONDITIONS OF ANY KIND, either express or implied. See the License
#  for the specific language governing permissions and limitations under
#  the License.
#

"""
模块概述：
本模块收集 `test/unit_test/rag/app/test_markdown_image_ssrf.py` 的单元测试，围绕 `markdown image ssrf` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from __future__ import annotations

import io
import sys
from importlib import import_module, reload
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from common import ssrf_guard


@pytest.fixture(scope="module")
def naive_module():
    """执行 `naive 模块` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    stub_names = [
        "deepdoc.vision.ocr",
        "deepdoc.parser.figure_parser",
        "deepdoc.parser.docling_parser",
        "deepdoc.parser.tcadp_parser",
        "rag.app.picture",
    ]
    original_modules = {name: sys.modules.get(name) for name in stub_names}

    try:
        for name in stub_names:
            sys.modules[name] = MagicMock()
        module = import_module("rag.app.naive")
        module = reload(module)
        yield module
    finally:
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture(scope="module")
def max_image_redirects(naive_module):
    """执行 `max image redirects` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return naive_module.MAX_IMAGE_REDIRECTS


def _png_bytes() -> bytes:
    """执行 `png bytes` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    buf = io.BytesIO()
    Image.new("RGB", (1, 1), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class _Resp:
    """定义 `Resp` 相关的测试辅助类型，服务当前单元测试。"""

    def __init__(self, status_code, headers=None, content=b""):
        """实现 `__init__` 生命周期钩子，服务当前测试替身的上下文管理。"""
        self.status_code = status_code
        self.headers = headers or {}
        self.content = content

    def close(self):
        """执行 `关闭` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        pass


@pytest.fixture
def parser(naive_module):
    """执行 `parser` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
    return naive_module.Markdown(128)


@pytest.mark.p1
def test_blocks_internal_url_without_fetching(parser):
    """验证 `测试 blocks internal url 不依赖 fetching` 场景的行为与断言结果保持一致。"""
    with (
        patch.object(ssrf_guard, "assert_url_is_safe", side_effect=ValueError("non-public")) as guard,
        patch("requests.get") as get,
    ):
        images, cache = parser.load_images_from_urls(["http://169.254.169.254/latest/meta-data/"])

    guard.assert_called_once()
    get.assert_not_called()  # SSRF 之前 任意 是 导致
    assert images == []
    assert cache["http://169.254.169.254/latest/meta-data/"] is None


@pytest.mark.p1
def test_blocks_redirect_to_internal_target(parser):
    """验证 `测试 blocks redirect 到 internal target` 场景的行为与断言结果保持一致。"""

    def selective_assert(url, **kwargs):
        """执行 `selective assert` 辅助逻辑，支撑当前测试文件中的场景搭建与断言。"""
        if "127.0.0.1" in url or "localhost" in url:
            raise ValueError("redirect resolves to non-public address")
        return ("public.example", "8.8.8.8")

    redirect = _Resp(302, headers={"Location": "http://127.0.0.1/secret"})
    with (
        patch.object(ssrf_guard, "assert_url_is_safe", side_effect=selective_assert),
        patch("requests.get", return_value=redirect) as get,
    ):
        images, _ = parser.load_images_from_urls(["http://public.example/logo.png"])

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    # 之前 一个 请求 是 导致
    assert get.call_count == 1
    assert images == []


@pytest.mark.p1
def test_fetches_legitimate_public_image(parser):
    """验证 `测试 拉取 legitimate public image` 场景的行为与断言结果保持一致。"""
    png = _png_bytes()
    ok = _Resp(200, headers={"Content-Type": "image/png"}, content=png)
    with (
        patch.object(ssrf_guard, "assert_url_is_safe", return_value=("public.example", "8.8.8.8")),
        patch("requests.get", return_value=ok) as get,
    ):
        images, cache = parser.load_images_from_urls(["http://public.example/logo.png"])

    get.assert_called_once()
    # 必须 从而 会 按
    assert get.call_args.kwargs.get("allow_redirects") is False
    assert len(images) == 1
    assert isinstance(images[0], Image.Image)


@pytest.mark.p1
def test_redirect_chain_is_bounded(parser, max_image_redirects):
    """验证 `测试 redirect chain 是 bounded` 场景的行为与断言结果保持一致。"""
    loop = _Resp(302, headers={"Location": "http://public.example/next"})
    with (
        patch.object(ssrf_guard, "assert_url_is_safe", return_value=("public.example", "8.8.8.8")),
        patch("requests.get", return_value=loop) as get,
    ):
        images, _ = parser.load_images_from_urls(["http://public.example/start"])

    assert get.call_count == max_image_redirects + 1
    assert images == []
