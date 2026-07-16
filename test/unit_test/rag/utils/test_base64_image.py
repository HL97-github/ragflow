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
本模块收集 `test/unit_test/rag/utils/test_base64_image.py` 的单元测试，围绕 `base64 image` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from functools import partial

import pytest
from PIL import Image

from rag.utils import base64_image


@pytest.mark.p2
class TestParseStorageCompositeId:
    """归类 `TestParseStorageCompositeId` 相关的测试场景，便于集中阅读断言意图。"""

    def test_hyphenated_object_key(self):
        """验证 `测试 hyphenated 对象 key` 场景的行为与断言结果保持一致。"""
        result = base64_image.parse_storage_composite_id("kb12345678901234567890123456789012-page-1.png")
        assert result == ("kb12345678901234567890123456789012", "page-1.png")

    def test_single_hyphen(self):
        """验证 `测试 单个 hyphen` 场景的行为与断言结果保持一致。"""
        assert base64_image.parse_storage_composite_id("bucket-file.jpg") == (
            "bucket",
            "file.jpg",
        )

    def test_invalid_ids(self):
        """验证 `测试 invalid ids` 场景的行为与断言结果保持一致。"""
        assert base64_image.parse_storage_composite_id("nohyphen") is None
        assert base64_image.parse_storage_composite_id("-only-key") is None
        assert base64_image.parse_storage_composite_id("only-bucket-") is None
        assert base64_image.parse_storage_composite_id("") is None


@pytest.mark.p2
class TestId2Image:
    """归类 `TestId2Image` 相关的测试场景，便于集中阅读断言意图。"""

    def test_loads_image_when_object_key_contains_hyphens(self):
        """验证 `测试 loads image when 对象 key contains hyphens` 场景的行为与断言结果保持一致。"""
        storage_calls = []

        def fake_get(*, bucket, fnm):
            """提供 `伪造 get` 的测试替身逻辑，减少外部依赖干扰。"""
            storage_calls.append((bucket, fnm))
            return base64_image.test_image

        image_id = "imagetemps-page-1.jpg"
        img = base64_image.id2image(image_id, partial(fake_get))
        assert storage_calls == [("imagetemps", "page-1.jpg")]
        assert isinstance(img, Image.Image)

    def test_returns_none_for_invalid_composite_id(self):
        """验证 `测试 返回 none 用于 invalid composite id` 场景的行为与断言结果保持一致。"""
        called = []

        def fake_get(*, bucket, fnm):
            """提供 `伪造 get` 的测试替身逻辑，减少外部依赖干扰。"""
            called.append((bucket, fnm))
            return base64_image.test_image

        assert base64_image.id2image("invalid", partial(fake_get)) is None
        assert called == []
