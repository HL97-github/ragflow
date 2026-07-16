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

"""
模块概述：
本模块收集 `test/unit_test/rag/svr/task_executor_refactor/test_task_raptor_utils.py` 的单元测试，围绕 `task raptor utils` 相关行为组织断言。

测试重点：
覆盖正常路径、边界条件、回归场景与异常输入，帮助快速理解当前代码约束。

依赖与夹具：
按需结合 pytest 标记、夹具、mock、monkeypatch 或辅助构造隔离外部依赖。

阅读提示：
建议先看本文件的辅助函数与夹具，再按 `test_*` 名称理解每个断言要保护的行为。
"""

import pytest
from unittest.mock import MagicMock, patch
from rag.svr.task_executor_refactor.raptor_utils import (
    get_raptor_chunk_field_map,
    delete_raptor_chunks,
)


class TestGetRaptorChunkFieldMap:
    """归类 `TestGetRaptorChunkFieldMap` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    async def test_returns_primary_result_when_raptor_chunks_exist(self):
        """验证 `测试 返回 primary result when raptor 分块 exist` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        mock_doc_store.search.return_value = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}}
        mock_doc_store.get_fields.return_value = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}}
        settings.docStoreConn = mock_doc_store

        try:
            with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:

                async def mock_exec(*args, **kwargs):
                    """提供 `模拟 exec` 的测试替身逻辑，减少外部依赖干扰。"""
                    return {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}}

                mock_thread.side_effect = mock_exec

                with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                    mock_collect.return_value = {"chunk_1"}

                    result = await get_raptor_chunk_field_map("doc_1", "tenant_1", "kb_1")

                    assert "chunk_1" in result
        finally:
            settings.docStoreConn = original_retriever

    @pytest.mark.asyncio
    async def test_falls_back_to_secondary_search_when_no_raptor_chunks(self):
        """验证 `测试 falls back 到 secondary search when 没有 raptor 分块` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        settings.docStoreConn = mock_doc_store

        try:
            call_count = 0

            async def mock_exec(*args, **kwargs):
                """提供 `模拟 exec` 的测试替身逻辑，减少外部依赖干扰。"""
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return {}  # Primary 返回 empty
                else:
                    return {"chunk_1": {"raptor_kwd": "raptor"}}  # 回退

            with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:
                mock_thread.side_effect = mock_exec

                with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                    mock_collect.return_value = set()  # Primary has 没有 RAPTOR 分块

                    _ = await get_raptor_chunk_field_map("doc_1", "tenant_1", "kb_1")

                    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                    assert mock_thread.call_count == 2
        finally:
            settings.docStoreConn = original_retriever

    @pytest.mark.asyncio
    async def test_handles_fallback_search_exception(self):
        """验证 `测试 handles 回退 search exception` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        mock_doc_store.get_fields.return_value = {}
        settings.docStoreConn = mock_doc_store

        try:
            call_count = 0

            async def mock_exec(*args, **kwargs):
                """提供 `模拟 exec` 的测试替身逻辑，减少外部依赖干扰。"""
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return {}  # Primary 返回 empty
                else:
                    raise Exception("Fallback search failed")  # 回退

            with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:
                mock_thread.side_effect = mock_exec

                with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                    mock_collect.return_value = set()  # Primary has 没有 RAPTOR 分块

                    # 回退， 它
                    result = await get_raptor_chunk_field_map("doc_1", "tenant_1", "kb_1")

                    # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                    assert result == {}
        finally:
            settings.docStoreConn = original_retriever


class TestDeleteRaptorChunks:
    """归类 `TestDeleteRaptorChunks` 相关的测试场景，便于集中阅读断言意图。"""

    @pytest.mark.asyncio
    async def test_deletes_all_chunks_when_keep_method_is_none(self):
        """验证 `测试 deletes 全部 分块 when 保持 method 是 none` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        settings.docStoreConn = mock_doc_store

        try:
            with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:
                mock_thread.return_value = 0

                _ = await delete_raptor_chunks("doc_1", "tenant_1", "kb_1", keep_method=None)

                mock_thread.assert_called_once()
                # 验证
                call_args = mock_thread.call_args
                assert call_args[0][0] == settings.docStoreConn.delete
        finally:
            settings.docStoreConn = original_retriever

    @pytest.mark.asyncio
    async def test_returns_0_when_no_stale_chunks(self):
        """验证 `测试 返回 0 when 没有 stale 分块` 场景的行为与断言结果保持一致。"""
        with patch("rag.svr.task_executor_refactor.raptor_utils.get_raptor_chunk_field_map") as mock_get_map:
            mock_get_map.return_value = {}

            with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                mock_collect.return_value = set()  # No stale 分块

                result = await delete_raptor_chunks("doc_1", "tenant_1", "kb_1", keep_method="raptor")

                assert result == 0
                mock_collect.assert_called_once()

    @pytest.mark.asyncio
    async def test_deletes_stale_chunks_when_keep_method_specified(self):
        """验证 `测试 deletes stale 分块 when 保持 method specified` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        settings.docStoreConn = mock_doc_store

        try:
            with patch("rag.svr.task_executor_refactor.raptor_utils.get_raptor_chunk_field_map") as mock_get_map:
                mock_get_map.return_value = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "psi"}}, "chunk_2": {"raptor_kwd": "raptor", "extra": {"raptor_method": "raptor"}}}

                with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                    mock_collect.return_value = {"chunk_1"}  # 仅 chunk_1 是 (, 不)

                    with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:
                        mock_thread.return_value = 0

                        _ = await delete_raptor_chunks("doc_1", "tenant_1", "kb_1", keep_method="raptor")

                        # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                        mock_thread.assert_called_once()
        finally:
            settings.docStoreConn = original_retriever

    @pytest.mark.asyncio
    async def test_logs_info_when_removing_stale_chunks(self):
        """验证 `测试 logs info when removing stale 分块` 场景的行为与断言结果保持一致。"""
        from common import settings

        original_retriever = settings.docStoreConn

        mock_doc_store = MagicMock()
        settings.docStoreConn = mock_doc_store

        try:
            with patch("rag.svr.task_executor_refactor.raptor_utils.get_raptor_chunk_field_map") as mock_get_map:
                mock_get_map.return_value = {"chunk_1": {"raptor_kwd": "raptor", "extra": {"raptor_method": "psi"}}}

                with patch("rag.svr.task_executor_refactor.raptor_utils.collect_raptor_chunk_ids") as mock_collect:
                    mock_collect.return_value = {"chunk_1"}

                    with patch("rag.svr.task_executor_refactor.raptor_utils.thread_pool_exec") as mock_thread:
                        mock_thread.return_value = 0

                        with patch("rag.svr.task_executor_refactor.raptor_utils.logging.info") as mock_log:
                            await delete_raptor_chunks("doc_1", "tenant_1", "kb_1", keep_method="raptor")

                            # 中文学习注释：这里解释当前断言、辅助步骤或边界条件的测试意图。
                            mock_log.assert_called()
        finally:
            settings.docStoreConn = original_retriever
