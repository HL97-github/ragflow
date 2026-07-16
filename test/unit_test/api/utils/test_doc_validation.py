#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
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
本模块收集 `test/unit_test/api/utils/test_doc_validation.py` 的单元测试，围绕 `doc validation` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from api.utils.pagination_utils import REST_API_MAX_PAGE_SIZE, validate_rest_api_page_size
from api.utils.validation_utils import (
    ListDatasetReq,
    ListFileReq,
    ParserConfig,
    UpdateDocumentReq,
    validate_chunk_method,
    validate_document_name,
    validate_immutable_fields,
)
from api.constants import FILE_NAME_LEN_LIMIT
from api.db import FileType
from common.constants import RetCode


def test_rest_api_page_size_rejects_values_above_100():
    """验证 `测试 rest API 页 size rejects values above 100` 场景的行为与断言结果保持一致。"""
    assert validate_rest_api_page_size(REST_API_MAX_PAGE_SIZE) == REST_API_MAX_PAGE_SIZE
    with pytest.raises(ValueError, match="page_size must be less than or equal to 100"):
        validate_rest_api_page_size(REST_API_MAX_PAGE_SIZE + 1)
    with pytest.raises(ValidationError, match="page_size must be less than or equal to 100"):
        ListDatasetReq(page_size=REST_API_MAX_PAGE_SIZE + 1)
    with pytest.raises(ValidationError, match="page_size must be less than or equal to 100"):
        ListFileReq(page_size=REST_API_MAX_PAGE_SIZE + 1)


def test_validate_immutable_fields_no_changes():
    """验证 `测试 validate immutable fields 没有 changes` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq()
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_immutable_fields_chunk_count_matches():
    """验证 `测试 validate immutable fields 分块 计数 matches` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=10)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_immutable_fields_token_count_matches():
    """验证 `测试 validate immutable fields token 计数 matches` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(token_count=100)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_immutable_fields_progress_matches():
    """验证 `测试 validate immutable fields progress matches` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(progress=0.5)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_immutable_fields_chunk_count_mismatch():
    """验证 `测试 validate immutable fields 分块 计数 mismatch` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=15)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `chunk_count`."
    assert error_code == RetCode.DATA_ERROR


def test_validate_immutable_fields_token_count_mismatch():
    """验证 `测试 validate immutable fields token 计数 mismatch` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(token_count=150)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `token_count`."
    assert error_code == RetCode.DATA_ERROR


def test_validate_immutable_fields_progress_mismatch():
    """验证 `测试 validate immutable fields progress mismatch` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(progress=0.75)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `progress`."
    assert error_code == RetCode.DATA_ERROR


def test_validate_immutable_fields_progress_boundary_values():
    """验证 `测试 validate immutable fields progress 边界 values` 场景的行为与断言结果保持一致。"""
    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    update_doc_req = UpdateDocumentReq(progress=0.0)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.0

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None

    # 中文学习注释：说明当前测试场景或辅助步骤的目的。
    update_doc_req = UpdateDocumentReq(progress=1.0)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 1.0

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_immutable_fields_none_values():
    """验证 `测试 validate immutable fields none values` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=None, token_count=None, progress=None)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


@pytest.mark.p2
def test_validate_immutable_fields_zero_values_must_match():
    """验证 `测试 validate immutable fields zero values 必须 match` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=0, token_count=0, progress=0.0)
    doc = Mock()
    doc.chunk_num = 10
    doc.token_num = 100
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `chunk_count`."
    assert error_code == RetCode.DATA_ERROR


@pytest.mark.p2
def test_validate_immutable_fields_zero_token_count_mismatch_when_chunk_count_matches():
    """验证 `测试 validate immutable fields zero token 计数 mismatch when 分块 计数 matches` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=0, token_count=0, progress=0.0)
    doc = Mock()
    doc.chunk_num = 0
    doc.token_num = 100
    doc.progress = 0.0

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `token_count`."
    assert error_code == RetCode.DATA_ERROR


@pytest.mark.p2
def test_validate_immutable_fields_zero_progress_mismatch_when_counts_match():
    """验证 `测试 validate immutable fields zero progress mismatch when 计数 match` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=0, token_count=0, progress=0.0)
    doc = Mock()
    doc.chunk_num = 0
    doc.token_num = 0
    doc.progress = 0.5

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg == "Can't change `progress`."
    assert error_code == RetCode.DATA_ERROR


@pytest.mark.p2
def test_validate_immutable_fields_zero_values_matching_doc():
    """验证 `测试 validate immutable fields zero values matching doc` 场景的行为与断言结果保持一致。"""
    update_doc_req = UpdateDocumentReq(chunk_count=0, token_count=0, progress=0.0)
    doc = Mock()
    doc.chunk_num = 0
    doc.token_num = 0
    doc.progress = 0.0

    error_msg, error_code = validate_immutable_fields(update_doc_req, doc)
    assert error_msg is None
    assert error_code is None


def test_validate_document_name_valid():
    """验证 `测试 validate document name valid` 场景的行为与断言结果保持一致。"""
    req_doc_name = "new_document.pdf"
    doc = Mock()
    doc.name = "old_document.pdf"

    docs_from_name = []

    error_msg, error_code = validate_document_name(req_doc_name, doc, docs_from_name)
    assert error_msg is None
    assert error_code is None


def test_validate_document_name_attr_error():
    """验证 `测试 validate document name attr 错误` 场景的行为与断言结果保持一致。"""
    req_doc_name = 0
    doc = Mock()
    doc.name = "old_document.pdf"

    docs_from_name = []

    error_msg, error_code = validate_document_name(req_doc_name, doc, docs_from_name)
    assert error_msg == f"AttributeError('{type(req_doc_name).__name__}' object has no attribute 'encode')"
    assert error_code == RetCode.EXCEPTION_ERROR


def test_validate_document_name_exceeds_byte_limit():
    """验证 `测试 validate document name exceeds byte 限制` 场景的行为与断言结果保持一致。"""
    long_name = "a" * (FILE_NAME_LEN_LIMIT + 1)
    doc = Mock()
    doc.name = "old_document.pdf"

    docs_from_name = []

    error_msg, error_code = validate_document_name(long_name, doc, docs_from_name)
    assert f"File name must be {FILE_NAME_LEN_LIMIT} bytes or less." in error_msg
    assert error_code == RetCode.ARGUMENT_ERROR


def test_validate_document_name_different_extension():
    """验证 `测试 validate document name different extension` 场景的行为与断言结果保持一致。"""
    req_doc_name = "new_document.docx"
    doc = Mock()
    doc.name = "old_document.pdf"

    docs_from_name = []

    error_msg, error_code = validate_document_name(req_doc_name, doc, docs_from_name)
    assert "The extension of file can't be changed" in error_msg
    assert error_code == RetCode.ARGUMENT_ERROR


def test_validate_document_name_duplicate():
    """验证 `测试 validate document name duplicate` 场景的行为与断言结果保持一致。"""
    req_doc_name = "duplicate.pdf"
    doc = Mock()
    doc.name = "original.pdf"

    duplicate_doc = Mock()
    duplicate_doc.name = "duplicate.pdf"
    docs_from_name = [duplicate_doc]

    error_msg, error_code = validate_document_name(req_doc_name, doc, docs_from_name)
    assert "Duplicated document name in the same dataset." in error_msg
    assert error_code == RetCode.DATA_ERROR


def test_validate_document_name_case_insensitive_extension():
    """验证 `测试 validate document name case insensitive extension` 场景的行为与断言结果保持一致。"""
    req_doc_name = "new_document.PDF"
    doc = Mock()
    doc.name = "old_document.pdf"

    docs_from_name = []

    error_msg, error_code = validate_document_name(req_doc_name, doc, docs_from_name)
    assert error_msg is None
    assert error_code is None


def test_validate_chunk_method_valid():
    """验证 `测试 validate 分块 method valid` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.PDF
    doc.name = "document.pdf"

    error_msg, error_code = validate_chunk_method(doc)
    assert error_msg is None
    assert error_code is None


def test_validate_chunk_method_visual_not_supported():
    """验证 `测试 validate 分块 method visual 不 supported` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.VISUAL
    doc.name = "image.jpg"

    error_msg, error_code = validate_chunk_method(doc)
    assert "Not supported yet!" in error_msg
    assert error_code == RetCode.DATA_ERROR


def test_validate_chunk_method_ppt_not_supported():
    """验证 `测试 validate 分块 method ppt 不 supported` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.PDF
    doc.name = "presentation.ppt"

    error_msg, error_code = validate_chunk_method(doc)
    assert "Not supported yet!" in error_msg
    assert error_code == RetCode.DATA_ERROR


def test_validate_chunk_method_pptx_not_supported():
    """验证 `测试 validate 分块 method pptx 不 supported` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.PDF
    doc.name = "presentation.pptx"

    error_msg, error_code = validate_chunk_method(doc)
    assert "Not supported yet!" in error_msg
    assert error_code == RetCode.DATA_ERROR


def test_validate_chunk_method_pages_not_supported():
    """验证 `测试 validate 分块 method 分页 不 supported` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.PDF
    doc.name = "document.pages"

    error_msg, error_code = validate_chunk_method(doc)
    assert "Not supported yet!" in error_msg
    assert error_code == RetCode.DATA_ERROR


def test_validate_chunk_method_other_extensions_still_valid():
    """验证 `测试 validate 分块 method 其他 extensions 仍然 valid` 场景的行为与断言结果保持一致。"""
    doc = Mock()
    doc.type = FileType.PDF
    doc.name = "document.docx"

    error_msg, error_code = validate_chunk_method(doc)
    assert error_msg is None
    assert error_code is None


def test_parser_config_normalizes_legacy_vectorize_table_column_role():
    """验证 `测试 parser config normalizes legacy vectorize table column role` 场景的行为与断言结果保持一致。"""
    p = ParserConfig(
        table_column_roles={"title": "vectorize", "country": "metadata", "x": "both"},
    )
    assert p.table_column_roles == {
        "title": "indexing",
        "country": "metadata",
        "x": "both",
    }
