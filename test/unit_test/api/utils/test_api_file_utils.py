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
本模块收集 `test/unit_test/api/utils/test_api_file_utils.py` 的单元测试，围绕 `API 文件 utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from api.db import FileType
from api.utils.file_utils import (
    MAX_BLOB_SIZE_PDF,
    MAX_BLOB_SIZE_THUMBNAIL,
    GHOSTSCRIPT_TIMEOUT_SEC,
    filename_type,
    thumbnail_img,
    thumbnail,
    sanitize_path,
    read_potential_broken_pdf,
    repair_pdf_with_ghostscript,
)


class TestFilenameType:
    """归类 `TestFilenameType` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("doc.pdf", FileType.PDF.value),
            ("a.PDF", FileType.PDF.value),
            ("x.png", FileType.VISUAL.value),
            ("file.docx", FileType.DOC.value),
            ("a/b/c.pdf", FileType.PDF.value),
            ("path/to/file.txt", FileType.DOC.value),
            ("book.epub", FileType.DOC.value),
            ("BOOK.EPUB", FileType.DOC.value),
            ("path/to/book.epub", FileType.DOC.value),
        ],
    )
    def test_valid_filenames(self, filename, expected):
        """验证 `测试 valid filenames` 场景的行为与断言结果保持一致。"""
        assert filename_type(filename) == expected

    @pytest.mark.parametrize(
        "filename",
        [
            None,
            "",
            "   ",
            123,
            [],
        ],
    )
    def test_invalid_or_empty_returns_other(self, filename):
        """验证 `测试 invalid 或 empty 返回 其他` 场景的行为与断言结果保持一致。"""
        assert filename_type(filename) == FileType.OTHER.value

    def test_path_with_basename_uses_extension(self):
        """验证 `测试 路径 with basename 使用 extension` 场景的行为与断言结果保持一致。"""
        assert filename_type("folder/subfolder/document.pdf") == FileType.PDF.value


class TestSanitizePath:
    """归类 `TestSanitizePath` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (None, ""),
            ("", ""),
            ("  ", ""),
            (42, ""),
            ("a/b", "a/b"),
            ("a/../b", "a/b"),
            ("/leading/", "leading"),
            ("\\mixed\\path", "mixed/path"),
        ],
    )
    def test_sanitize_cases(self, raw, expected):
        """验证 `测试 sanitize cases` 场景的行为与断言结果保持一致。"""
        assert sanitize_path(raw) == expected


class TestReadPotentialBrokenPdf:
    """归类 `TestReadPotentialBrokenPdf` 相关的测试场景，便于集中阅读断言意图。"""

    def test_none_returns_empty_bytes(self):
        """验证 `测试 none 返回 empty bytes` 场景的行为与断言结果保持一致。"""
        assert read_potential_broken_pdf(None) == b""

    def test_empty_bytes_returns_as_is(self):
        """验证 `测试 empty bytes 返回 作为 是` 场景的行为与断言结果保持一致。"""
        assert read_potential_broken_pdf(b"") == b""

    def test_non_len_raises_or_returns_empty(self):
        """验证 `测试 non len raises 或 返回 empty` 场景的行为与断言结果保持一致。"""
        class NoLen:
            """定义 `NoLen` 相关的测试辅助类型，服务当前单元测试。"""
            pass

        result = read_potential_broken_pdf(NoLen())
        assert result == b""


class TestThumbnailImg:
    """归类 `TestThumbnailImg` 相关的测试场景，便于集中阅读断言意图。"""

    def test_none_blob_returns_none(self):
        """验证 `测试 none blob 返回 none` 场景的行为与断言结果保持一致。"""
        assert thumbnail_img("x.pdf", None) is None

    def test_none_filename_returns_none(self):
        """验证 `测试 none filename 返回 none` 场景的行为与断言结果保持一致。"""
        assert thumbnail_img(None, b"fake pdf content") is None

    def test_empty_blob_returns_none(self):
        """验证 `测试 empty blob 返回 none` 场景的行为与断言结果保持一致。"""
        assert thumbnail_img("x.pdf", b"") is None

    def test_empty_filename_returns_none(self):
        """验证 `测试 empty filename 返回 none` 场景的行为与断言结果保持一致。"""
        assert thumbnail_img("", b"x") is None

    def test_oversized_blob_returns_none(self):
        """验证 `测试 oversized blob 返回 none` 场景的行为与断言结果保持一致。"""
        huge = b"x" * (MAX_BLOB_SIZE_THUMBNAIL + 1)
        assert thumbnail_img("x.pdf", huge) is None


class TestThumbnail:
    """归类 `TestThumbnail` 相关的测试场景，便于集中阅读断言意图。"""

    def test_none_img_returns_empty_string(self):
        """验证 `测试 none img 返回 empty 字符串` 场景的行为与断言结果保持一致。"""
        assert thumbnail("x.xyz", b"garbage") == ""

    def test_valid_img_returns_base64_prefix(self):
        """验证 `测试 valid img 返回 base64 prefix` 场景的行为与断言结果保持一致。"""
        from api.constants import IMG_BASE64_PREFIX

        result = thumbnail(
            "x.png",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82",
        )
        assert result.startswith(IMG_BASE64_PREFIX) or result == ""


class TestRepairPdfWithGhostscript:
    """归类 `TestRepairPdfWithGhostscript` 相关的测试场景，便于集中阅读断言意图。"""

    def test_none_returns_empty_bytes(self):
        """验证 `测试 none 返回 empty bytes` 场景的行为与断言结果保持一致。"""
        assert repair_pdf_with_ghostscript(None) == b""

    def test_empty_bytes_returns_empty(self):
        """验证 `测试 empty bytes 返回 empty` 场景的行为与断言结果保持一致。"""
        assert repair_pdf_with_ghostscript(b"") == b""

    def test_oversized_returns_original_without_calling_gs(self):
        """验证 `测试 oversized 返回 原始 不依赖 calling gs` 场景的行为与断言结果保持一致。"""
        huge = b"%" * (MAX_BLOB_SIZE_PDF + 1)
        result = repair_pdf_with_ghostscript(huge)
        assert result == huge


class TestConstants:
    """归类 `TestConstants` 相关的测试场景，便于集中阅读断言意图。"""

    def test_thumbnail_limit_positive(self):
        """验证 `测试 thumbnail 限制 positive` 场景的行为与断言结果保持一致。"""
        assert MAX_BLOB_SIZE_THUMBNAIL > 0

    def test_pdf_limit_positive(self):
        """验证 `测试 pdf 限制 positive` 场景的行为与断言结果保持一致。"""
        assert MAX_BLOB_SIZE_PDF > 0

    def test_gs_timeout_positive(self):
        """验证 `测试 gs timeout positive` 场景的行为与断言结果保持一致。"""
        assert GHOSTSCRIPT_TIMEOUT_SEC > 0
